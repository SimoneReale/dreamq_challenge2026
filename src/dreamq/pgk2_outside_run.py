"""Quick single-model specialist experiment; immutable baselines and no search."""
from datetime import datetime
from pathlib import Path
import argparse,fcntl,gc,json,logging,os,resource,shutil,signal,subprocess,sys,time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from marco.config import load_config
from marco.experiments import _dump
from dreamq.utils import digest,file_digest,versions
from dreamq.pgk2_targeted import now,check,terminate,BudgetExpired,validate_population,publish,restore_ready
from dreamq.pgk2_v2.inputs import load_data
from dreamq.pgk2_v2.engine import motif
from dreamq.pgk2_v2.reporting import metrics
from dreamq.pgk2_v2.submission import rank_submission
from dreamq.pgk2_retune import reports
from dreamq.pgk2_kernel_rescue import diagnostics
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed,mark_complete
from dreamq.pgk2_outside_model import SPEC,Specialist,OutsidePipeline,design,route

LOG=logging.getLogger(__name__)
REFERENCE=Path('artifacts/pgk2_confirm_3h/candidates/c10_erg_30_15')


def leave_positive_scaffold_out(y,groups,seed=5101):
    y=np.asarray(y);groups=np.asarray(groups);positive=sorted(set(groups[y==1]));n=len(positive)
    if n<3:raise ValueError('Need at least three positive scaffolds')
    assignment={g:i for i,g in enumerate(positive)};sizes=np.array([(groups==g).sum() for g in positive])
    rng=np.random.default_rng(seed);negative=np.array(sorted(set(groups)-set(positive)));rng.shuffle(negative)
    for g in sorted(negative,key=lambda g:-int((groups==g).sum())):
        j=int(np.argmin(sizes));assignment[g]=j;sizes[j]+=int((groups==g).sum())
    folds=np.array([assignment[g] for g in groups]);result=[]
    for i in range(n):
        train=np.flatnonzero(folds!=i);valid=np.flatnonzero(folds==i)
        assert set(groups[train]).isdisjoint(groups[valid]);result.append((train,valid))
    return result


def export_candidate(root,model,query,config):
    directory=root/'candidate';directory.mkdir(exist_ok=True);_dump(directory/'model.joblib',model)
    loaded=joblib.load(directory/'model.joblib');score=loaded.score(query,config);noq=loaded.score(query,config,True)
    np.testing.assert_allclose(score,model.score(query,config),rtol=0,atol=1e-12)
    prediction,ranking,ids=rank_submission(query.compound_id,score,noq)
    atomic_csv(directory/'leaderboard_all_300.csv',prediction);atomic_csv(directory/'ranked_all_300.csv',ranking)
    (directory/'submission_top30.txt').write_text('\n'.join(ids)+'\n')
    old=Path('artifacts/pgk2_v2/final/submission_top30.txt').read_text().splitlines();reference=(REFERENCE/'submission_top30.txt').read_text().splitlines()
    atomic_json(directory/'comparison.json',dict(original_retained=len(set(ids)&set(old)),reference_retained=len(set(ids)&set(reference)),
        entered_vs_reference=[i for i in ids if i not in reference],removed_vs_reference=[i for i in reference if i not in ids],
        outside_selected=int((query.compound_id.isin(ids)&~motif(query)).sum())))
    atomic_json(directory/'quantum_ablation.json',dict(maximum_score_change=float(np.max(np.abs(score-noq))),
        limitation='Quantum affects in-family reference only; expert is classical. Masking is not a retrained control or proof of quantum advantage.'))
    atomic_json(directory/'method.json',dict(specialist=SPEC,training_rows=len(model.specialist.row_ids),positive_count=model.specialist.positives,
        routing='replace reference probability for every outside-family molecule; no Tanimoto offset, no quota, no learned fusion',reference=str(REFERENCE),
        requirement='Actual leaderboard hits unknown until challenge evaluation; no guarantee of 10 hits',created_at=now()))
    mark_complete(directory,['model.joblib','leaderboard_all_300.csv','ranked_all_300.csv','submission_top30.txt','comparison.json','quantum_ablation.json','method.json'])


def worker(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True);deadline=datetime.fromisoformat(args.deadline).timestamp()
    signal.signal(signal.SIGTERM,terminate)
    with (root/'.worker.lock').open('a') as lock,threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=load_config('configs/pgk2_v2.yaml');cfg['artifact_dir']=str(root);tables,_,manifest=load_data(cfg)
        frame,query=tables['labeled'],tables['leaderboard'];validate_population(frame,cfg['v2']['baseline_source'])
        outside=~motif(frame);rows=np.flatnonzero(outside);y=frame.label.to_numpy();groups=frame.scaffold.to_numpy()
        sig=digest(dict(spec=SPEC,source=file_digest(__file__),models=file_digest(Path(__file__).with_name('pgk2_outside_model.py')),
            population=frame[['compound_id','structure_id','label']].values.tolist(),query=query[['compound_id','structure_id']].values.tolist(),versions=versions()))
        if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text())['signature']!=sig:raise ValueError('Frozen plan mismatch')
        atomic_json(root/'plan.json',dict(signature=sig,spec=SPEC,outside_rows=len(rows),outside_positive_count=int(y[rows].sum()),
            validation='one existing seed3101, three scaffold + three identity folds; additional one-positive-scaffold-out diagnostic; no hyperparameter search',
            positives='all active outside-family compounds; all outside-family inactives as negatives',deadline=args.deadline,created_at=now()))
        atomic_json(root/'data_manifest.json',manifest);atomic_json(root/'status.json',dict(state='initializing',updated_at=now(),deadline=args.deadline))
        check(deadline-60,root);X=design(frame,cfg)
        # Fast full fit first, so the complete single-model export survives any later evaluation timeout.
        expert=Specialist().fit(X[rows],y[rows],groups[rows],rows);reference=joblib.load(REFERENCE/'model.joblib')
        export_candidate(root,OutsidePipeline(reference,expert),query,cfg)
        atomic_json(root/'full_fit_audit.json',dict(train=rows,calibration=expert.audit,split_info=expert.split_info,retained_features=len(expert.readout.columns)))
        count=0
        for strategy in ['scaffold','stratified']:
            column='scaffold' if strategy=='scaffold' else 'structure_id';group_values=frame[column].to_numpy()
            for fold in range(3):
                check(deadline-40,root);source=Path(f'artifacts/pgk2_confirm_3h/evaluation/{strategy}_3101_{fold}')
                if not completed(source):raise ValueError('Missing fixed paired reference fold')
                audit=json.loads((source/'audit.json').read_text());train=np.asarray(audit['train'],int);valid=np.asarray(audit['valid'],int);special_train=train[outside[train]]
                assert set(group_values[train]).isdisjoint(group_values[valid])
                model=Specialist().fit(X[special_train],y[special_train],group_values[special_train],special_train)
                prior=pd.read_csv(source/'predictions.csv.gz',dtype={'compound_id':str});ref=prior[prior.model=='c10_erg_30_15'].set_index('compound_id').loc[frame.iloc[valid].compound_id]
                base=prior[prior.model=='baseline'].set_index('compound_id').loc[frame.iloc[valid].compound_id];new=route(ref.score.to_numpy(),model.score(X[valid[outside[valid]]]),outside[valid])
                directory=root/'evaluation'/f'{strategy}_3101_{fold}';directory.mkdir(parents=True,exist_ok=True)
                result=[]
                for name,score in [('baseline',base.score.to_numpy()),('reference',ref.score.to_numpy()),('outside_specialist',new)]:
                    result.append(frame.iloc[valid][['compound_id','structure_id','scaffold','label']].assign(score=score,motif=~outside[valid],model=name,strategy=strategy,seed=3101,fold=fold))
                atomic_csv(directory/'predictions.csv.gz',pd.concat(result,ignore_index=True),compression='gzip')
                atomic_json(directory/'audit.json',dict(train=special_train,valid=valid,calibration=model.audit,source=str(source),positive_count=int(y[special_train].sum())))
                mark_complete(directory,['predictions.csv.gz','audit.json']);count+=1
                atomic_json(root/'status.json',dict(state='paired_cv',completed_jobs=count,total_jobs=6,updated_at=now(),deadline=args.deadline))
                LOG.info('DONE paired %d/6 %s fold%d',count,strategy,fold)
        diagnostics(root)
        lopo=[];splits=leave_positive_scaffold_out(y[rows],groups[rows])
        for fold,(t,v) in enumerate(splits):
            check(deadline-20,root);model=Specialist().fit(X[rows[t]],y[rows[t]],groups[rows[t]],rows[t]);score=model.score(X[rows[v]])
            ranks=pd.Series(score).rank(ascending=False,method='average').to_numpy()
            lopo.append(frame.iloc[rows[v]][['compound_id','scaffold','label']].assign(score=score,rank=ranks,fold=fold,train_positive_count=int(y[rows[t]].sum())))
            atomic_json(root/'status.json',dict(state='leave_positive_scaffold_out',completed_jobs=count,lopo_done=fold+1,lopo_total=len(splits),updated_at=now(),deadline=args.deadline))
        data=pd.concat(lopo,ignore_index=True);atomic_csv(root/'outside_lopo_predictions.csv',data);atomic_csv(root/'outside_lopo_positive_ranks.csv',data[data.label==1])
        atomic_json(root/'status.json',dict(state='complete',completed_jobs=count,total_jobs=6,lopo_folds=len(splits),candidate_ready=True,
            full_training_positive_count=int(y[rows].sum()),finished_at=now(),maximum_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))


def supervise(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=datetime.fromisoformat(args.deadline).timestamp()
        if deadline<=time.time():raise ValueError('Deadline already passed')
        fallback=root/'original_fallback'
        if not fallback.exists():shutil.copytree('artifacts/pgk2_v2/final',fallback)
        if not (root/'ready.json').exists():publish(root,fallback)
        atomic_json(root/'budget.json',dict(started_at=now(),absolute_deadline=args.deadline,max_minutes_from_request=20,hard_stop=True))
        process=subprocess.Popen([sys.executable,'-m','dreamq.pgk2_outside_run','worker','--output',str(root),'--deadline',args.deadline],start_new_session=True)
        atomic_json(root/'process.json',dict(supervisor_pid=os.getpid(),worker_pid=process.pid,deadline=args.deadline))
        try:code=process.wait(timeout=max(1,deadline-time.time()-25))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
            atomic_json(root/'status.json',dict(state='hard_deadline_reached',finished_at=now(),candidate_ready=completed(root/'candidate') is not None));return
        if code:
            atomic_json(root/'failure.json',dict(worker_exit=code,at=now()));raise SystemExit(code)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['worker','supervise']);parser.add_argument('--output',default='artifacts/pgk2_outside_single')
    parser.add_argument('--deadline',default='2026-12-10T13:33:47+00:00');args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        if args.command=='worker':worker(args)
        else:supervise(args)
    except BudgetExpired as error:
        LOG.warning('Budget reached: %s',error);atomic_json(Path(args.output)/'status.json',dict(state='budget_exhausted',reason=str(error),finished_at=now()))
    except Exception as error:
        LOG.exception('Stopped; prior exports retained');root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now()));raise


if __name__=='__main__':main()
