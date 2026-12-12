"""Fast, single-rule rank fusion from cached strictly held-out predictions."""
from datetime import datetime
from pathlib import Path
import argparse,fcntl,json,logging,os,shutil,signal,subprocess,sys,time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from marco.config import load_config
from marco.experiments import _dump
from dreamq.pgk2_targeted import now,check,terminate,BudgetExpired,publish
from dreamq.pgk2_v2.inputs import load_data
from dreamq.pgk2_v2.engine import motif
from dreamq.pgk2_v2.submission import rank_submission
from dreamq.pgk2_kernel_rescue import diagnostics
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed,mark_complete
from dreamq.utils import digest,file_digest
from dreamq.pgk2_outside_rerank import rerank,RankFusionPipeline

SOURCE=Path('artifacts/pgk2_outside_single')
REFERENCE=Path('artifacts/pgk2_confirm_3h/candidates/c10_erg_30_15')
LOG=logging.getLogger(__name__)


def worker(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True);deadline=datetime.fromisoformat(args.deadline).timestamp();signal.signal(signal.SIGTERM,terminate)
    with (root/'.worker.lock').open('a') as lock,threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=load_config('configs/pgk2_v2.yaml');cfg['artifact_dir']=str(root);tables,_,manifest=load_data(cfg);query=tables['leaderboard']
        signature=digest(dict(source=file_digest(__file__),rule=file_digest(Path(__file__).with_name('pgk2_outside_rerank.py')),
            input_model=file_digest(SOURCE/'candidate/model.joblib'),reference=file_digest(REFERENCE/'model.joblib'),weight=.5))
        if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text())['signature']!=signature:raise ValueError('Frozen reranking plan changed')
        atomic_json(root/'plan.json',dict(signature=signature,weight=.5,rule='equal rank fusion within outside family; preserve reference family positions and inside identities',
            validation='reuse six strictly held-out predictions; no model refit, no parameter selection',deadline=args.deadline,created_at=now()))
        atomic_json(root/'data_manifest.json',manifest);count=0
        for source in sorted((SOURCE/'evaluation').glob('*')):
            check(deadline-40,root)
            if not completed(source):continue
            data=pd.read_csv(source/'predictions.csv.gz',dtype={'compound_id':str});ref=data[data.model=='reference'].set_index('compound_id').sort_index()
            expert=data[data.model=='outside_specialist'].set_index('compound_id').loc[ref.index];base=data[data.model=='baseline'].set_index('compound_id').loc[ref.index]
            outside=~ref.motif.to_numpy(bool);score=rerank(ref.score.to_numpy(),expert.score.to_numpy()[outside],outside,ref.index.to_numpy(),.5)
            directory=root/'evaluation'/source.name;directory.mkdir(parents=True,exist_ok=True);output=[]
            for name,values in [('baseline',base.score.to_numpy()),('reference',ref.score.to_numpy()),('outside_rerank',score)]:
                g=ref.reset_index().copy();g['model']=name;g['score']=values;output.append(g)
            atomic_csv(directory/'predictions.csv.gz',pd.concat(output,ignore_index=True),compression='gzip')
            atomic_json(directory/'audit.json',dict(source=str(source),source_checksum=file_digest(source/'predictions.csv.gz'),
                rule_weight=.5,validation_labels_used_to_select_rule=False,batch_rule='full validation cohort, no labels; reference global family slots unchanged'))
            mark_complete(directory,['predictions.csv.gz','audit.json']);count+=1
            atomic_json(root/'status.json',dict(state='cached_evaluation',completed_jobs=count,total_jobs=6,deadline=args.deadline,updated_at=now()))
        diagnostics(root);check(deadline-30,root)
        # Full cohort inference is required: rank fusion is intentionally batch dependent.
        prior=joblib.load(SOURCE/'candidate/model.joblib');model=RankFusionPipeline(prior,.5);destination=root/'candidate';destination.mkdir(exist_ok=True)
        _dump(destination/'model.joblib',model);loaded=joblib.load(destination/'model.joblib')
        score=loaded.score(query,cfg);noq=loaded.score(query,cfg,True)
        ref=pd.read_csv(REFERENCE/'ranked_all_300.csv').set_index('CatalogID').loc[query.compound_id]
        outside=~motif(query);expert=pd.read_csv(SOURCE/'candidate/ranked_all_300.csv').set_index('CatalogID').loc[query.compound_id]
        expected=rerank(ref.Score.to_numpy(),expert.Score.to_numpy()[outside],outside,query.compound_id.to_numpy(),.5)
        np.testing.assert_array_equal(score,expected)
        prediction,ranking,ids=rank_submission(query.compound_id,score,noq)
        prediction=prediction.drop(columns=['Binding_Prediction']).rename(columns={'Score':'RankScore','Score_without_quantum':'RankScore_without_quantum'})
        ranking=ranking.rename(columns={'Score':'RankScore','Score_without_quantum':'RankScore_without_quantum'})
        atomic_csv(destination/'leaderboard_all_300.csv',prediction);atomic_csv(destination/'ranked_all_300.csv',ranking)
        (destination/'submission_top30.txt').write_text('\n'.join(ids)+'\n')
        reference=(REFERENCE/'submission_top30.txt').read_text().splitlines();original=Path('artifacts/pgk2_v2/final/submission_top30.txt').read_text().splitlines()
        original_outside=int((query.compound_id.isin(reference)&outside).sum());new_outside=int((query.compound_id.isin(ids)&outside).sum())
        if original_outside!=new_outside:raise ValueError('Family-slot preservation failed')
        atomic_json(destination/'comparison.json',dict(reference_retained=len(set(reference)&set(ids)),original_retained=len(set(original)&set(ids)),
            reference_outside_count=original_outside,new_outside_count=new_outside,entered=[i for i in ids if i not in reference],removed=[i for i in reference if i not in ids]))
        atomic_json(destination/'method.json',dict(weight=.5,score_type='negative ordinal rank, not a probability',batch_contract='score the complete official 300 cohort jointly; split-batch scoring changes ranks',
            no_retraining=True,learned_specialist_source=str(SOURCE),source_reference=str(REFERENCE),
            limitations='Family allocation inherited from reference, so zero outside slots cannot be rescued; reused data exploratory; no guarantee of 10 hits; no remote submission',created_at=now()))
        mark_complete(destination,['model.joblib','leaderboard_all_300.csv','ranked_all_300.csv','submission_top30.txt','comparison.json','method.json'])
        atomic_json(root/'status.json',dict(state='complete',completed_jobs=count,total_jobs=6,candidate_ready=True,finished_at=now()))
        LOG.info('DONE six paired folds and verified 300-ID candidate')


def supervise(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=datetime.fromisoformat(args.deadline).timestamp()
        if deadline<=time.time():raise ValueError('Deadline already passed')
        fallback=root/'original_fallback'
        if not fallback.exists():shutil.copytree('artifacts/pgk2_v2/final',fallback)
        if not (root/'ready.json').exists():publish(root,fallback)
        atomic_json(root/'budget.json',dict(started_at=now(),absolute_deadline=args.deadline,max_minutes_from_request=10,hard_stop=True))
        process=subprocess.Popen([sys.executable,'-m','dreamq.pgk2_outside_rerank_run','worker','--output',str(root),'--deadline',args.deadline],start_new_session=True)
        atomic_json(root/'process.json',dict(supervisor_pid=os.getpid(),worker_pid=process.pid,deadline=args.deadline))
        try:code=process.wait(timeout=max(1,deadline-time.time()-25))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
            atomic_json(root/'status.json',dict(state='hard_deadline_reached',finished_at=now()));return
        if code:raise SystemExit(code)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['worker','supervise']);parser.add_argument('--output',default='artifacts/pgk2_outside_rerank')
    parser.add_argument('--deadline',default='2026-12-10T13:32:08+00:00');args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        if args.command=='worker':worker(args)
        else:supervise(args)
    except BudgetExpired as error:
        atomic_json(Path(args.output)/'status.json',dict(state='budget_exhausted',reason=str(error),finished_at=now()))
    except Exception as error:
        LOG.exception('Stopped; prior exports retained');root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now()));raise


if __name__=='__main__':main()
