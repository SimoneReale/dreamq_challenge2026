"""Bounded fresh-split verification and paired 300-molecule retrieval diagnostics."""
from datetime import datetime
from pathlib import Path
import argparse,fcntl,json,logging,os,resource,shutil,signal,subprocess,sys,time
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from marco.config import load_config
from dreamq.cross_validation import make_splits
from dreamq.pgk2_targeted import validate_population,check,BudgetExpired,now,terminate,publish,restore_ready
from dreamq.pgk2_kernel_rescue import Study,link_tree,diagnostics
from dreamq.pgk2_confirm import run_fold
from dreamq.pgk2_confirm_models import MIXES
from dreamq.pgk2_v2.inputs import load_data
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed
from dreamq.utils import digest,file_digest,versions

LOG=logging.getLogger(__name__)
SEEDS=[4101,4102,4103,4104,4105]
PREVIOUS=Path('artifacts/pgk2_confirm_3h/evaluation')


def sample_retrieval(data,fold_seed,draws=100,size=300,top=30):
    """Shared, uniform random 300-molecule draws from one outer validation fold."""
    pivot=data.pivot(index='compound_id',columns='model',values='score')
    meta=data.drop_duplicates('compound_id').set_index('compound_id').loc[pivot.index]
    if len(meta)<size or pivot.isna().any().any():raise ValueError('Incomplete paired prediction table or too few molecules')
    names=list(pivot.columns);scores=pivot.to_numpy();labels=meta.label.to_numpy(int);outside=~meta.motif.to_numpy(bool)
    rng=np.random.default_rng(fold_seed);records=[]
    # Independent draws without replacement within each draw. CatalogID resolves exact ties deterministically.
    for draw in range(draws):
        idx=rng.choice(len(meta),size,replace=False);values=scores[idx];hit={};outside_hit={}
        for i,name in enumerate(names):
            order=np.lexsort((idx,-values[:,i]))[:top];hit[name]=int(labels[idx[order]].sum())
            outside_hit[name]=int((labels[idx[order]]*outside[idx[order]]).sum())
        for name in names:
            records.append(dict(draw=draw,model=name,n=size,positives=int(labels[idx].sum()),outside_positives=int((labels[idx]*outside[idx]).sum()),
                hits30=hit[name],outside_hits30=outside_hit[name],delta_hits30=hit[name]-hit['baseline'],
                delta_outside_hits30=outside_hit[name]-outside_hit['baseline']))
    return pd.DataFrame(records)


def retrieval_reports(root):
    root=Path(root);paths=[]
    for cohort,base in [('previous_confirmation',PREVIOUS),('fresh_followup',root/'evaluation')]:
        if not base.exists():continue
        for path in sorted(base.glob('*/predictions.csv.gz')):
            if completed(path.parent):paths.append((cohort,path))
    destination=root/'retrieval';destination.mkdir(parents=True,exist_ok=True);summary=[];sample_count=0
    for cohort,path in paths:
        pieces=path.parent.name.split('_');strategy=pieces[0];seed=int(pieces[1]);fold=int(pieces[2]);target=destination/f'{cohort}_{strategy}_{seed}_{fold}.csv.gz'
        if target.exists():data=pd.read_csv(target)
        else:
            prediction=pd.read_csv(path,dtype={'compound_id':str});data=sample_retrieval(prediction,fold_seed=seed*1000+fold+(100 if strategy=='scaffold' else 200))
            atomic_csv(target,data,compression='gzip')
        sample_count+=len(data)
        for model,g in data.groupby('model'):
            summary.append(dict(cohort=cohort,strategy=strategy,seed=seed,fold=fold,model=model,draws=len(g),mean_hits30=g.hits30.mean(),
                mean_delta_hits30=g.delta_hits30.mean(),mean_outside_hits30=g.outside_hits30.mean(),mean_delta_outside_hits30=g.delta_outside_hits30.mean(),
                fraction_draws_win=(g.delta_hits30>0).mean(),fraction_draws_tie=(g.delta_hits30==0).mean(),fraction_draws_loss=(g.delta_hits30<0).mean(),
                mean_positives_in_300=g.positives.mean(),mean_outside_positives_in_300=g.outside_positives.mean()))
    if not summary:return
    table=pd.DataFrame(summary);atomic_csv(root/'retrieval_300_fold_metrics.csv',table)
    columns=['mean_hits30','mean_delta_hits30','mean_outside_hits30','mean_delta_outside_hits30','fraction_draws_win','fraction_draws_tie','fraction_draws_loss','mean_positives_in_300','mean_outside_positives_in_300']
    agg=table.groupby(['cohort','strategy','model'])[columns].mean().reset_index();agg['outer_folds']=table.groupby(['cohort','strategy','model']).size().to_numpy()
    atomic_csv(root/'retrieval_300_summary.csv',agg)
    per_seed=table.groupby(['cohort','strategy','seed','model'])[columns].mean().reset_index();atomic_csv(root/'retrieval_300_seed_summary.csv',per_seed)
    atomic_json(root/'retrieval_protocol.json',dict(sample_size=300,top_k=30,draws_per_fold=100,folds=len(paths),sample_model_rows=sample_count,
        sampling='uniform without replacement, shared across models within draw; deterministic seeds; ties resolved by CatalogID',
        limitations='diagnostic repeated resamples of the same small labeled set; prevalence and chemical composition of actual leaderboard may differ; correlated folds and draws, no independent test or extrapolated guarantee'))


def candidate_comparison(root):
    directories=Path('artifacts/pgk2_confirm_3h/candidates');results=[];by_model={}
    for directory in sorted(directories.iterdir()):
        if not directory.is_dir() or not completed(directory):continue
        data=pd.read_csv(directory/'ranked_all_300.csv');data['rank']=np.arange(1,len(data)+1);by_model[directory.name]=data.set_index('CatalogID')
        ablation=json.loads((directory/'quantum_ablation.json').read_text());comparison=json.loads((directory/'comparison_with_first_submission.json').read_text())
        results.append(dict(model=directory.name,retained=len(set(data.CatalogID.head(30))&set(Path('artifacts/pgk2_v2/final/submission_top30.txt').read_text().splitlines())),
            entered=';'.join(comparison['entered']),removed=';'.join(comparison['removed']),quantum_ablation_max_score_change=ablation['maximum_score_change'],
            quantum_ablation_top30_changed=ablation['top30_changed']))
    atomic_csv(root/'candidate_comparison.csv',pd.DataFrame(results))
    original=Path('artifacts/pgk2_v2/final/submission_top30.txt').read_text().splitlines();ids=sorted(set(original)|set().union(*(set(d.head(30).index) for d in by_model.values())))
    rows=[]
    for cid in ids:
        record=dict(CatalogID=cid,original_top30=cid in original)
        for name,data in by_model.items():
            record[name+'_rank']=int(data.loc[cid,'rank']);record[name+'_top30']=int(data.loc[cid,'rank']<=30)
        rows.append(record)
    atomic_csv(root/'candidate_molecule_ranks.csv',pd.DataFrame(rows))


def worker(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True);deadline=datetime.fromisoformat(args.deadline).timestamp();cv_end=deadline-15*60
    signal.signal(signal.SIGTERM,terminate)
    with (root/'.worker.lock').open('a') as lock,threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=load_config('configs/pgk2_v2.yaml');cfg['artifact_dir']=str(root);tables,_,manifest=load_data(cfg)
        frame=tables['labeled'];validate_population(frame,cfg['v2']['baseline_source'])
        files=[Path(__file__),Path(__file__).with_name('pgk2_confirm.py'),Path(__file__).with_name('pgk2_confirm_models.py'),
               Path(__file__).with_name('pgk2_kernel_rescue.py'),Path(__file__).with_name('pgk2_kernel_rescue_models.py'),Path(__file__).with_name('cross_validation.py')]
        signature=digest(dict(code={str(p):file_digest(p) for p in files},population=frame[['compound_id','structure_id','label']].values.tolist(),
                              mixes=MIXES,seeds=SEEDS,config=cfg,versions=versions()))
        if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text())['signature']!=signature:raise ValueError('Frozen plan mismatch')
        atomic_json(root/'plan.json',dict(signature=signature,created_at=now(),deadline=args.deadline,mixes=MIXES,seeds=SEEDS,
            outer_folds=3,strategies=['scaffold','stratified'],retrieval=dict(size=300,top=30,draws_per_fold=100,uniform=True),
            limitation='new grouped splits reuse same labeled molecules; prior model development on same labels; retrieval resamples are correlated and only approximate leaderboard composition'))
        atomic_json(root/'data_manifest.json',manifest);atomic_json(root/'status.json',dict(state='initial_diagnostics',completed_jobs=0,total_jobs=30,deadline=args.deadline,updated_at=now()))
        candidate_comparison(root);retrieval_reports(root);LOG.info('Prior-fold paired retrieval and candidate comparison ready')
        link_tree('artifacts/pgk2_confirm_3h/kernel_cache',root/'kernel_cache');study=Study(frame,cfg,root,cv_end)
        count=0;timed=False
        try:
            for seed in SEEDS:
                splits={}
                for strategy in ['scaffold','stratified']:
                    groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy();splits[strategy]=make_splits(study.y,groups,3,seed)[0]
                for fold in range(3):
                    for strategy in ['scaffold','stratified']:
                        check(cv_end,root);train,valid=splits[strategy][fold]
                        atomic_json(root/'status.json',dict(state='fresh_cv',completed_jobs=count,total_jobs=30,seed=seed,fold=fold,strategy=strategy,updated_at=now(),deadline=args.deadline))
                        start=time.monotonic();run_fold(study,root,seed,fold,strategy,train,valid,cv_end);count+=1
                        diagnostics(root);retrieval_reports(root);LOG.info('DONE fresh %d/30 %s seed=%d fold=%d %.1fs',count,strategy,seed,fold,time.monotonic()-start)
                        if args.max_jobs and count>=args.max_jobs:return
        except BudgetExpired as error:timed=True;LOG.warning('Fresh CV stopped: %s',error)
        diagnostics(root);retrieval_reports(root);atomic_json(root/'experiment_status.json',dict(completed_jobs=count,planned_jobs=30,timed_out=timed))
        atomic_json(root/'status.json',dict(state='partial_cv_complete' if timed else 'complete',completed_jobs=count,total_jobs=30,
            original_submission_ready=completed(root/'final') is not None,finished_at=now(),maximum_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2))


def supervise(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=datetime.fromisoformat(args.deadline).timestamp()
        if deadline<=time.time():raise ValueError('Deadline already passed')
        fallback=root/'fallback/original'
        if not fallback.exists():shutil.copytree('artifacts/pgk2_v2/final',fallback)
        if not (root/'ready.json').exists():publish(root,fallback)
        atomic_json(root/'budget.json',dict(started_at=now(),absolute_deadline=args.deadline,hard_stop=True,max_hours=3,disk_reserve_gib=2.5,ram_reserve_gib=3,
            final_submission='original 8-hit fallback; candidate files retained separately'))
        process=subprocess.Popen([sys.executable,'-m','dreamq.pgk2_top30_followup','worker','--output',str(root),'--deadline',args.deadline],start_new_session=True)
        atomic_json(root/'process.json',dict(supervisor_pid=os.getpid(),worker_pid=process.pid,deadline=args.deadline))
        try:code=process.wait(timeout=max(1,deadline-time.time()-25))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
            restore_ready(root);atomic_json(root/'status.json',dict(state='hard_deadline_reached',finished_at=now(),submission_ready=completed(root/'final') is not None));return
        restore_ready(root)
        if code:
            atomic_json(root/'failure.json',dict(worker_exit=code,at=now(),fallback_ready=completed(root/'final') is not None));raise SystemExit(code)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['worker','supervise','report']);parser.add_argument('--output',default='artifacts/pgk2_top30_followup')
    parser.add_argument('--deadline',default='2026-12-10T00:06:01+00:00');parser.add_argument('--max-jobs',type=int,default=0);args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        if args.command=='worker':worker(args)
        elif args.command=='supervise':supervise(args)
        else:diagnostics(Path(args.output));retrieval_reports(Path(args.output));candidate_comparison(Path(args.output))
    except BudgetExpired as error:
        LOG.warning('Stopped at budget: %s',error);atomic_json(Path(args.output)/'status.json',dict(state='budget_exhausted',reason=str(error),finished_at=now()))
    except Exception as error:
        LOG.exception('Stopped; prior exports retained');root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now()));raise


if __name__=='__main__':main()
