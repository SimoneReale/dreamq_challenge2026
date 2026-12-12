"""Fresh-split confirmation and full refit for prespecified C10/ErG mixtures."""
from datetime import datetime
from pathlib import Path
import argparse,fcntl,gc,json,logging,os,resource,shutil,signal,subprocess,sys,time
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits
from marco.config import load_config
from marco.experiments import _dump
from dreamq.branch_models import BranchStudy,SparseOffsetLogistic
from dreamq.cross_validation import make_splits
from dreamq.pgk2_targeted import validate_population,check,BudgetExpired,now,terminate,publish,restore_ready,export
from dreamq.pgk2_kernel_rescue import Study,link_tree,diagnostics,C10
from dreamq.pgk2_confirm_models import MIXES,mix,Member,Ensemble
from dreamq.pgk2_v2.inputs import load_data
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed,mark_complete
from dreamq.utils import digest,file_digest,versions

LOG=logging.getLogger(__name__)
NEW_SEEDS=[3101,3102,3103,3104,3105]
REFIT_SEEDS=[2055,2056,2057,2058,2059]


def export_candidates(study,query,cfg,root,deadline):
    train=np.arange(len(study.frame));groups=study.frame.scaffold.to_numpy();members={name:[] for name in MIXES if name!='baseline'}
    for seed in REFIT_SEEDS:
        check(deadline-120,root)
        old=joblib.load(f'artifacts/pgk2_targeted_3h/refit/seed_{seed}/member.joblib')
        teacher=study.teacher.attach_references(study.teacher.get(train,groups,C10,seed))
        erg=study.kernels.attach(study.kernels.get(train,groups,'erg',seed),'erg')
        for name in members:members[name].append(Member(old.base,teacher if MIXES[name][1] else None,erg if MIXES[name][2] else None,seed,MIXES[name]))
        atomic_json(root/'status.json',dict(state='initial_refit',seed=seed,completed_seed_members=len(members['c10_p30']),deadline=datetime.fromtimestamp(deadline).astimezone().isoformat(),updated_at=now()))
    for name in members:
        check(deadline-90,root);destination=root/'candidates'/name
        export(destination,query,Ensemble(members[name],name),cfg,dict(recipe=name,weights=MIXES[name],exploratory=True,created_at=now()))
        (destination/'METHOD.md').write_text('Locally prepared fixed C10/ErG mixture: original Tanimoto + Pharma2D/PLS12/QFE12 + AtomPair baseline and group-calibrated C10 teacher and/or ErG Nystrom ridge branch. '
            'Mixture probabilities use fixed weights stated in selection.json. Five full-data seed members are averaged in logit space. '
            'Ablation masks quantum coordinates without retraining; it is not proof of quantum advantage. CV folds reuse the same labeled dataset and are exploratory. No remote submission.\n')
        marker=json.loads((destination/'complete.json').read_text());mark_complete(destination,list(marker['files']))
        LOG.info('CANDIDATE ready %s',name)
    atomic_json(root/'candidates_ready.json',dict(names=list(members),seed_members=5,created_at=now()))


def run_fold(study,root,seed,fold,strategy,train,valid,deadline):
    directory=root/'evaluation'/f'{strategy}_{seed}_{fold}';directory.mkdir(parents=True,exist_ok=True)
    if completed(directory):return
    groups=study.frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy();assert set(groups[train]).isdisjoint(groups[valid])
    work=root/'scratch'/f'{strategy}_{seed}_{fold}';work.mkdir(parents=True,exist_ok=True)
    config=dict(study.config);config['focused']=dict(config['focused'],minimum_free_gib=2.5)
    bs=BranchStudy(study.frame,study.base.fp,study.base.banks['pharm2d'],dict(family='pharm2d',budget=2048,name='pharm2d_2048'),groups,config)
    node_seed=seed+97*fold;node=bs.node(train,valid,node_seed,work)
    check(deadline,root);legacy=node.base_model();oof=node.base_oof()
    head=SparseOffsetLogistic(.1).fit(study.base.ap[train],study.y[train],clipped_logit(oof))
    from dreamq.pgk2_targeted_models import BaseBundle
    base=BaseBundle(legacy,head).score(study.base.fp[valid],study.base.banks['pharm2d'][valid],study.base.ap[valid])
    check(deadline,root);teacher=study.teacher.get(train,groups,C10,node_seed);c10=expit(study.teacher.predict(teacher,valid))
    erg_model=study.kernels.get(train,groups,'erg',node_seed);erg=study.kernels.predict(erg_model,valid,'erg')
    rows=[]
    for name,weights in MIXES.items():
        score=mix(base,c10,erg,weights)
        rows.append(study.frame.iloc[valid][['compound_id','structure_id','scaffold','label']].assign(score=score,motif=study.inside[valid],model=name,strategy=strategy,seed=seed,fold=fold))
    atomic_csv(directory/'predictions.csv.gz',pd.concat(rows,ignore_index=True),compression='gzip')
    _dump(directory/'baseline.joblib',BaseBundle(legacy,head))
    atomic_json(directory/'audit.json',dict(train=train,valid=valid,seed=node_seed,strategy=strategy,teacher_C10_calibration=teacher.audit,
        erg_calibration=erg_model.audit,erg_landmarks=erg_model.model.landmarks,baseline_selection=json.loads((work/'base_model/selection.json').read_text()),
        baseline_oof=json.loads((work/'base_oof/audit.json').read_text()),fixed_mixtures=MIXES,baseline_source='freshly fitted within outer training'))
    mark_complete(directory,['predictions.csv.gz','baseline.joblib','audit.json'])
    # Only this job's disposable raw intermediate caches; the trained baseline, lineage and predictions are checkpointed above.
    shutil.rmtree(work)
    study.kernels.memo.clear();study.teacher.memo.clear();gc.collect()


def worker(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True);deadline=datetime.fromisoformat(args.deadline).timestamp();cv_end=deadline-10*60
    signal.signal(signal.SIGTERM,terminate)
    with (root/'.worker.lock').open('a') as lock,threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=load_config('configs/pgk2_v2.yaml');cfg['artifact_dir']=str(root);tables,_,manifest=load_data(cfg)
        frame,query=tables['labeled'],tables['leaderboard'];validate_population(frame,cfg['v2']['baseline_source'])
        files=[Path(__file__),Path(__file__).with_name('pgk2_confirm_models.py'),Path(__file__).with_name('pgk2_kernel_rescue.py'),Path(__file__).with_name('pgk2_kernel_rescue_models.py'),Path(__file__).with_name('cross_validation.py')]
        signature=digest(dict(code={str(p):file_digest(p) for p in files},population=frame[['compound_id','structure_id','label']].values.tolist(),mixes=MIXES,seeds=NEW_SEEDS,config=cfg,versions=versions()))
        if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text())['signature']!=signature:raise ValueError('Frozen plan mismatch')
        atomic_json(root/'plan.json',dict(signature=signature,created_at=now(),deadline=args.deadline,mixes=MIXES,new_seeds=NEW_SEEDS,strategies=['scaffold','stratified'],outer_folds=3,
            preprocessing='fresh baseline fit and group-safe C10/ErG calibration within each outer training set',selection='fixed recipes; no model chosen using fresh folds',
            limitation='same 39 actives and repeated training-set reuse; new splits not an independent dataset; prospective leaderboard 8-hit result aggregate only'))
        atomic_json(root/'data_manifest.json',manifest)
        atomic_json(root/'status.json',dict(state='initializing',completed_jobs=0,total_jobs=30,deadline=args.deadline,updated_at=now()))
        # Hard links share existing immutable checksummed Gram matrices and learned caches without copying them.
        link_tree('artifacts/pgk2_kernel_rescue_3h/kernel_cache',root/'kernel_cache')
        study=Study(frame,cfg,root,deadline-120)
        export_candidates(study,query,cfg,root,deadline)
        study.set_deadline(cv_end);count=0;timed=False
        try:
            for seed in NEW_SEEDS:
                per_strategy={}
                for strategy in ['scaffold','stratified']:
                    groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy()
                    per_strategy[strategy]=make_splits(study.y,groups,3,seed)[0]
                for fold in range(3):
                    for strategy in ['scaffold','stratified']:
                        check(cv_end,root);train,valid=per_strategy[strategy][fold]
                        directory=root/'evaluation'/f'{strategy}_{seed}_{fold}'
                        atomic_json(root/'status.json',dict(state='fresh_cv',completed_jobs=count,total_jobs=30,seed=seed,fold=fold,strategy=strategy,updated_at=now(),deadline=args.deadline))
                        began=time.monotonic();run_fold(study,root,seed,fold,strategy,train,valid,cv_end);count+=1
                        diagnostics(root);LOG.info('DONE fresh %d/30 %s seed=%d fold=%d %.1fs',count,strategy,seed,fold,time.monotonic()-began)
                        if args.max_jobs and count>=args.max_jobs:return
        except BudgetExpired as error:timed=True;LOG.warning('Fresh CV phase stopped: %s',error)
        diagnostics(root);atomic_json(root/'experiment_status.json',dict(completed_jobs=count,planned_jobs=30,timed_out=timed))
        atomic_json(root/'status.json',dict(state='partial_cv_complete' if timed else 'complete',completed_jobs=count,total_jobs=30,
            candidates_ready=True,final_source='original known 8-hit fallback; compare fixed candidates manually',finished_at=now(),
            maximum_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2))


def supervise(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=datetime.fromisoformat(args.deadline).timestamp()
        if deadline<=time.time():raise ValueError('Deadline already passed')
        fallback=root/'fallback/original'
        if not fallback.exists():shutil.copytree('artifacts/pgk2_v2/final',fallback)
        if not (root/'ready.json').exists():publish(root,fallback)
        atomic_json(root/'budget.json',dict(started_at=now(),absolute_deadline=args.deadline,hard_stop=True,max_hours=3,disk_reserve_gib=2.5,ram_reserve_gib=3,
            fallback='original proven 8-hit submission; candidate files separately'))
        process=subprocess.Popen([sys.executable,'-m','dreamq.pgk2_confirm','worker','--output',str(root),'--deadline',args.deadline],start_new_session=True)
        atomic_json(root/'process.json',dict(supervisor_pid=os.getpid(),worker_pid=process.pid,deadline=args.deadline))
        try:code=process.wait(timeout=max(1,deadline-time.time()-25))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
            restore_ready(root);atomic_json(root/'status.json',dict(state='hard_deadline_reached',finished_at=now(),submission_ready=completed(root/'final')));return
        restore_ready(root)
        if code:
            atomic_json(root/'failure.json',dict(worker_exit=code,at=now(),fallback_ready=completed(root/'final')));raise SystemExit(code)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['worker','supervise','report']);parser.add_argument('--output',default='artifacts/pgk2_confirm_3h')
    parser.add_argument('--deadline',default='2026-12-09T23:00:12+00:00');parser.add_argument('--max-jobs',type=int,default=0);args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        if args.command=='worker':worker(args)
        elif args.command=='supervise':supervise(args)
        else:diagnostics(Path(args.output))
    except BudgetExpired as error:
        LOG.warning('Stopped at budget: %s',error);atomic_json(Path(args.output)/'status.json',dict(state='budget_exhausted',reason=str(error),finished_at=now()))
    except Exception as error:
        LOG.exception('Stopped; exports retained');root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now()));raise


if __name__=='__main__':main()
