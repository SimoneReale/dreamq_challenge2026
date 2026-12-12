"""Paired CheMeleon-only teacher and QFE follow-up on existing 3x2 folds."""
from datetime import datetime
from pathlib import Path
import argparse,fcntl,json,logging,os,pickle,resource,signal,subprocess,sys,time
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from marco.config import load_config
from marco.experiments import _dump
from dreamq.data import canonicalize
from dreamq.pgk2_targeted import now,check,terminate,BudgetExpired,validate_population
from dreamq.pgk2_v2.inputs import load_data
from dreamq.pgk2_v2.engine import motif
from dreamq.pgk2_v2.submission import rank_submission
from dreamq.pgk2_kernel_rescue import diagnostics
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed,mark_complete
from dreamq.utils import digest,file_digest,versions
from dreamq.pgk2_chemeleon_models import SPEC,Teacher,fit_quantum

LOG=logging.getLogger(__name__)
TRAIN=Path('embeddings/embeddings_updated_10092026.pkl');QUERY=Path('embeddings_complete.pkl')


def load_embeddings(path,frame,labels):
    with path.open('rb') as stream:records=pickle.load(stream)
    if not isinstance(records,list) or not all(isinstance(r,dict) for r in records):raise ValueError('Expected list of records')
    ids=[r.get('compoundID') for r in records]
    if any(not isinstance(i,str) or not i or i!=i.strip() for i in ids) or len(set(ids))!=len(ids):raise ValueError('Duplicate/invalid embedding IDs')
    lookup=dict(zip(ids,records));required=set(frame.compound_id);missing=sorted(required-set(ids));extra=sorted(set(ids)-required)
    if missing or extra:raise ValueError(f'Exact ID coverage required: missing={len(missing)}, extra={len(extra)}')
    X=np.full((len(frame),2048),np.nan,dtype=np.float32);conflicts=[]
    for i,(_,row) in enumerate(frame.iterrows()):
        record=lookup[row.compound_id]
        if labels and record.get('y')!=row.label:raise ValueError('Conflicting label for '+row.compound_id)
        embedding=np.asarray(record.get('CHEMELEON'),dtype=np.float32)
        if embedding.shape!=(2048,) or not np.isfinite(embedding).all():raise ValueError('Invalid CHEMELEON for '+row.compound_id)
        if canonicalize(record['RDKit_SMILES'])['structure_id']!=row.structure_id:
            if not labels:raise ValueError('Leaderboard structure mismatch: '+row.compound_id)
            conflicts.append(dict(compound_id=row.compound_id,label=int(row.label),action='entire embedding withheld; row remains with mean-imputed prediction'))
            continue
        X[i]=embedding
    return X,dict(path=str(path),sha256=file_digest(path),records=len(records),dimensions=2048,nonfinite_source_rows=0,
        missing_ids=missing,extra_ids=extra,structure_conflicts=conflicts,representation='CHEMELEON',provenance='generator/checkpoint and upstream fitting not documented in file')


def worker(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True);deadline=datetime.fromisoformat(args.deadline).timestamp();signal.signal(signal.SIGTERM,terminate)
    with (root/'.worker.lock').open('a') as lock,threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cfg=load_config('configs/pgk2_v2.yaml');cfg['artifact_dir']=str(root)
        tables,_,manifest=load_data(cfg);frame,query=tables['labeled'],tables['leaderboard'];validate_population(frame,cfg['v2']['baseline_source'])
        train,train_audit=load_embeddings(TRAIN,frame,True);test,test_audit=load_embeddings(QUERY,query,False)
        inputs=dict(train=train_audit,leaderboard=test_audit);atomic_json(root/'embedding_audit.json',inputs)
        signature=digest(dict(spec=SPEC,source=file_digest(__file__),models=file_digest(Path(__file__).with_name('pgk2_chemeleon_models.py')),
            train=train_audit['sha256'],query=test_audit['sha256'],config=cfg,labels=frame[['compound_id','label']].values.tolist(),versions=versions()))
        if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text())['signature']!=signature:raise ValueError('Frozen plan mismatch')
        atomic_json(root/'plan.json',dict(signature=signature,spec=SPEC,created_at=now(),deadline=args.deadline,outer_folds=6,
            selection='fixed models; no hyperparameter search; cached seed3101 scaffold and identity splits',
            leakage='all learned scaling, calibration, SVD, PLS, quantum mapping and residual head fit inside outer training; upstream embeddings provenance unknown',
            comparison='CheMeleon teacher, CheMeleon+QFE12, paired Morgan/Tanimoto baseline and prior C10+ErG model; QFE12 here is new and not Marco original'))
        atomic_json(root/'data_manifest.json',manifest);atomic_json(root/'status.json',dict(state='cross_validation',completed_jobs=0,total_jobs=6,deadline=args.deadline,updated_at=now()))
        y=frame.label.to_numpy();inside=motif(frame);count=0
        for strategy in ['scaffold','stratified']:
            groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy()
            for fold in range(3):
                check(deadline-600,root);source=Path(f'artifacts/pgk2_confirm_3h/evaluation/{strategy}_3101_{fold}')
                if not completed(source):raise ValueError('Missing paired reference')
                scope=json.loads((source/'audit.json').read_text());tr=np.asarray(scope['train'],int);va=np.asarray(scope['valid'],int)
                if set(groups[tr])&set(groups[va]):raise ValueError('Group leakage')
                seed=SPEC['seed']+97*fold;start=time.monotonic()
                model,audit=fit_quantum(train[tr],y[tr],groups[tr],tr,seed)
                prior=pd.read_csv(source/'predictions.csv.gz',dtype={'compound_id':str});idx=frame.iloc[va].compound_id
                base=prior[prior.model=='baseline'].set_index('compound_id').loc[idx];reference=prior[prior.model=='c10_erg_30_15'].set_index('compound_id').loc[idx]
                outputs={'baseline':base.score.to_numpy(),'reference':reference.score.to_numpy(),'chemeleon_teacher':model.teacher.score(train[va]),
                         'chemeleon_qfe12':model.score(train[va]),'chemeleon_qfe12_masked':model.score(train[va],True)}
                directory=root/'evaluation'/f'{strategy}_3101_{fold}';directory.mkdir(parents=True,exist_ok=True);frames=[]
                for name,score in outputs.items():frames.append(frame.iloc[va][['compound_id','structure_id','scaffold','label']].assign(score=score,motif=inside[va],model=name,strategy=strategy,seed=3101,fold=fold))
                atomic_csv(directory/'predictions.csv.gz',pd.concat(frames,ignore_index=True),compression='gzip')
                atomic_json(directory/'audit.json',dict(train=tr,valid=va,**audit));_dump(directory/'model.joblib',model)
                mark_complete(directory,['predictions.csv.gz','audit.json','model.joblib']);count+=1
                atomic_json(root/'status.json',dict(state='cross_validation',completed_jobs=count,total_jobs=6,strategy=strategy,fold=fold,updated_at=now(),deadline=args.deadline))
                LOG.info('DONE paired %d/6 %s fold=%d %.1fs',count,strategy,fold,time.monotonic()-start)
        diagnostics(root);check(deadline-60,root)
        atomic_json(root/'status.json',dict(state='full_refit',completed_jobs=count,total_jobs=6,updated_at=now(),deadline=args.deadline))
        model,audit=fit_quantum(train,y,frame.scaffold.to_numpy(),np.arange(len(frame)),SPEC['seed']);directory=root/'candidate';directory.mkdir(exist_ok=True)
        _dump(directory/'model.joblib',model);loaded=joblib.load(directory/'model.joblib');score=loaded.score(test);noq=loaded.score(test,True)
        np.testing.assert_allclose(score,model.score(test),rtol=0,atol=1e-10)
        pred,ranking,ids=rank_submission(query.compound_id,score,noq);atomic_csv(directory/'leaderboard_all_300.csv',pred);atomic_csv(directory/'ranked_all_300.csv',ranking)
        (directory/'submission_top30.txt').write_text('\n'.join(ids)+'\n')
        original=Path('artifacts/pgk2_v2/final/submission_top30.txt').read_text().splitlines();reference=Path('artifacts/pgk2_confirm_3h/candidates/c10_erg_30_15/submission_top30.txt').read_text().splitlines()
        atomic_json(directory/'comparison.json',dict(original_overlap=len(set(ids)&set(original)),reference_overlap=len(set(ids)&set(reference)),
            outside_selected=int((query.compound_id.isin(ids)&~motif(query)).sum()),entered_vs_reference=[i for i in ids if i not in reference],removed_vs_reference=[i for i in reference if i not in ids]))
        atomic_json(directory/'quantum_ablation.json',dict(maximum_score_change=float(np.max(np.abs(score-noq))),top30_changed=len(set(ids)-set(pred.sort_values(['Score_without_quantum','CatalogID'],ascending=[False,True]).CatalogID.head(30))),
            limitation='feature masking, not a separately trained classical control; no proof of quantum advantage'))
        atomic_json(directory/'method.json',dict(spec=SPEC,training_audit=audit,train_file_sha256=train_audit['sha256'],query_file_sha256=test_audit['sha256'],
            provenance_limit='Embedding generation checkpoint, upstream preprocessing and pretraining provenance not established.',score_input='2048-dimensional CHEMELEON vectors; IDs validated externally',created_at=now()))
        mark_complete(directory,['model.joblib','leaderboard_all_300.csv','ranked_all_300.csv','submission_top30.txt','comparison.json','quantum_ablation.json','method.json'])
        atomic_json(root/'status.json',dict(state='complete',completed_jobs=count,total_jobs=6,candidate_ready=True,finished_at=now(),
            max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2))
        LOG.info('COMPLETE six folds and candidate')


def supervise(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=datetime.fromisoformat(args.deadline).timestamp()
        if deadline<=time.time():raise ValueError('Deadline already passed')
        atomic_json(root/'budget.json',dict(started_at=now(),deadline=args.deadline,max_minutes_from_request=60,hard_stop=True))
        process=subprocess.Popen([sys.executable,'-m','dreamq.pgk2_chemeleon_run','worker','--output',str(root),'--deadline',args.deadline],start_new_session=True)
        atomic_json(root/'process.json',dict(supervisor_pid=os.getpid(),worker_pid=process.pid,deadline=args.deadline))
        try:code=process.wait(timeout=max(1,deadline-time.time()-25))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
            atomic_json(root/'status.json',dict(state='hard_deadline_reached',finished_at=now(),candidate_ready=completed(root/'candidate') is not None));return
        if code:atomic_json(root/'failure.json',dict(worker_exit=code,at=now()));raise SystemExit(code)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['worker','supervise']);parser.add_argument('--output',default='artifacts/pgk2_chemeleon')
    parser.add_argument('--deadline',default='2026-12-10T15:07:07+00:00');args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        if args.command=='worker':worker(args)
        else:supervise(args)
    except BudgetExpired as error:
        atomic_json(Path(args.output)/'status.json',dict(state='budget_exhausted',reason=str(error),finished_at=now()))
    except Exception as error:
        LOG.exception('Stopped; no partial candidate promoted');root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now()));raise


if __name__=='__main__':main()
