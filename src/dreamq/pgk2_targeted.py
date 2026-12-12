"""Three-hour, bounded follow-up. Previous experiments and Marco are read-only."""
from copy import deepcopy
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import argparse,fcntl,gc,json,logging,os,resource,shutil,signal,subprocess,sys,time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from marco.config import load_config
from marco.inputs import input_banks
from marco.experiments import _dump
from dreamq.utils import digest,file_digest,versions
from dreamq.branch_models import SparseOffsetLogistic,BranchStudy
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed,mark_complete
from dreamq.pgk2_v2.inputs import load_data
from dreamq.pgk2_v2.engine import folded_ap,motif
from dreamq.pgk2_v2.reporting import metrics
from dreamq.pgk2_v2.submission import rank_submission
from dreamq.pgk2_targeted_models import VARIANTS,raw_bank,fit_correction,BaseBundle,Member,Ensemble

LOG=logging.getLogger(__name__)


def now():return datetime.now(ZoneInfo('Europe/Zagreb')).isoformat(timespec='seconds')
class BudgetExpired(Exception):pass


def check(deadline,root):
    if time.time()>=deadline:raise BudgetExpired('Wall-clock phase deadline reached')
    if shutil.disk_usage(root).free<2.5*1024**3:raise BudgetExpired('Disk reserve 2.5 GiB')
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if available<3*1024**3:raise BudgetExpired('RAM reserve 3 GiB')


def terminate(signum,frame):raise BudgetExpired('Hard deadline supervisor requested termination')


class CachedBaseline:
    def __init__(self,frame,config,root):
        self.frame,self.y,self.config,self.root=frame,frame.label.to_numpy(),config,Path(root)
        self.fp,self.banks,_=input_banks(frame,config);self.ap=folded_ap(frame)
        self.memo={}
    def scope(self,source):
        source=Path(source);audit=json.loads((source/'base_model/audit.json').read_text())
        train=np.asarray(audit['train'],int);valid=np.asarray(audit['valid'],int)
        chemical='scaffold' if 'scaffold' in source.parts else 'structure_id'
        if set(self.frame.iloc[train][chemical])&set(self.frame.iloc[valid][chemical]):raise ValueError('Cached source has group overlap')
        labels=pd.read_csv(source/'teacher/teacher_oof.csv')
        np.testing.assert_array_equal(labels.row_index,train);np.testing.assert_array_equal(labels.label,self.y[train])
        return train,valid
    def bundle(self,source):
        source=Path(source);train,valid=self.scope(source);key=digest(dict(source=str(source.resolve()),training_ids=self.frame.iloc[train].compound_id.tolist(),labels=self.y[train].tolist(),
            source_model=file_digest(source/'base_model/model.joblib'),source_oof=file_digest(source/'base_oof/predictions.npz')))
        if key in self.memo:return self.memo[key]
        directory=self.root/'baseline'/key;directory.mkdir(parents=True,exist_ok=True)
        if not completed(source/'base_model') or not completed(source/'base_oof'):raise ValueError('Required whole-base cache incomplete: '+str(source))
        legacy=joblib.load(source/'base_model/model.joblib')
        if completed(directory):head=joblib.load(directory/'head.joblib')
        else:
            with np.load(source/'base_oof/predictions.npz') as data:
                np.testing.assert_array_equal(data['row_index'],train);offset=clipped_logit(data['probability'])
            head=SparseOffsetLogistic(.1).fit(self.ap[train],self.y[train],offset)
            _dump(directory/'head.joblib',head);atomic_json(directory/'audit.json',dict(train=train,valid=valid,
                source=str(source),baseline_oof_sha256=file_digest(source/'base_oof/predictions.npz'),penalty=.1,scale=.5))
            mark_complete(directory,['head.joblib','audit.json'])
        bundle=BaseBundle(legacy,head);self.memo[key]=bundle;return bundle
    def heldout(self,source):
        _,valid=self.scope(source);model=self.bundle(source)
        return model.score(self.fp[valid],self.banks['pharm2d'][valid],self.ap[valid])
    def whole_oof(self,source,deadline):
        source=Path(source);train,valid=self.scope(source);positions={int(r):i for i,r in enumerate(train)}
        records=json.loads((source/'base_oof/audit.json').read_text())['folds']
        key=digest(dict(source=str(source.resolve()),labels=self.y[train].tolist(),kind='entire-QFE12-plus-AP',source_hash=file_digest(__file__)))
        directory=self.root/'whole_base_oof'/key;directory.mkdir(parents=True,exist_ok=True)
        if completed(directory):
            with np.load(directory/'predictions.npz') as data:return data['score'],data['folds']
        score=np.full(len(train),np.nan);folds=np.full(len(train),-1);lineage=[]
        for i,record in enumerate(records):
            check(deadline,self.root);child=Path(record['base_directory']).parent
            child_train,child_valid=self.scope(child)
            if not set(child_train)<=set(train) or not set(child_valid)<=set(train):raise ValueError('Nested reference escaped parent training')
            if set(child_train)&set(child_valid) or set(valid)&set(child_train):raise ValueError('Held-out row in training')
            pos=np.array([positions[int(r)] for r in child_valid]);score[pos]=self.heldout(child);folds[pos]=i
            lineage.append(dict(source=str(child),train=child_train,valid=child_valid,whole_pipeline_excludes_block=True))
        if not np.isfinite(score).all() or (folds<0).any():raise ValueError('Incomplete whole-base OOF')
        np.savez_compressed(directory/'predictions.npz',score=score,folds=folds)
        atomic_json(directory/'audit.json',dict(train=train,excluded=valid,folds=lineage));mark_complete(directory,['predictions.npz','audit.json'])
        return score,folds


def validate_population(frame,source):
    old=pd.read_csv(Path(source)/'population.csv',dtype={'compound_id':str});columns=['compound_id','structure_id','label']
    if not old[columns].astype(str).equals(frame[columns].reset_index(drop=True).astype(str)):raise ValueError('Source population identity/structure/labels differ; cannot reuse')


def export(root,query,model,config,metadata):
    directory=Path(root);directory.mkdir(parents=True,exist_ok=True)
    _dump(directory/'model.joblib',model);loaded=joblib.load(directory/'model.joblib')
    score=loaded.score(query,config);noq=loaded.score(query,config,True)
    prediction,ranking,ids=rank_submission(query.compound_id,score,noq)
    atomic_csv(directory/'leaderboard_all_300.csv',prediction);atomic_csv(directory/'ranked_all_300.csv',ranking)
    temporary=directory/'submission_top30.txt.tmp';temporary.write_text('\n'.join(ids)+'\n');temporary.replace(directory/'submission_top30.txt')
    old=Path('artifacts/pgk2_v2/final/submission_top30.txt').read_text().splitlines()
    comparison=dict(unchanged=len(set(old)&set(ids)),entered=[x for x in ids if x not in old],removed=[x for x in old if x not in ids])
    atomic_json(directory/'comparison_with_first_submission.json',comparison)
    without=prediction.sort_values(['Score_without_quantum','CatalogID'],ascending=[False,True]).CatalogID.head(30)
    atomic_json(directory/'quantum_ablation.json',dict(maximum_score_change=float(np.max(np.abs(score-noq))),top30_changed=len(set(ids)-set(without)),
        limitation='Architectural mask; not retrained classical control or proof of quantum advantage'))
    detail=dict(metadata);detail.setdefault('training_rows',6580)
    detail.update(variant=model.variant,seeds=[m.seed for m in model.members],ranking='mean logits across available fully refitted seed members; deterministic CatalogID ties')
    atomic_json(directory/'selection.json',detail)
    (directory/'METHOD.md').write_text('Local candidate; no upload. Selection uses labeled training CV only; leaderboard score8 was not converted into per-molecule labels. '
        'Baseline hyperparameters were previously selected on the same dataset: follow-up validation is exploratory. '
        'New features: RDKit functional Morgan2 plus physicochemical descriptors; all learned preprocessing and supervised compression are training-only. '
        'The new head is fitted against cross-fitted predictions of the entire QFE12 + AtomPair baseline. '
        'Mean-logit seed bagging is a fixed deployment choice; individual OOF results do not directly validate bagging on identical held-out cohorts. '
        'Quantum ablation does not establish a quantum advantage. All-300 CSV is an audit export, not a verified authenticated final template.\n')
    mark_complete(directory,['model.joblib','leaderboard_all_300.csv','ranked_all_300.csv','submission_top30.txt',
        'comparison_with_first_submission.json','quantum_ablation.json','selection.json','METHOD.md'])


def publish(root,directory):
    if not completed(directory):raise ValueError('Cannot publish partial export')
    target=root/'final';target.mkdir(parents=True,exist_ok=True)
    marker=json.loads((directory/'complete.json').read_text())
    (target/'complete.json').unlink(missing_ok=True)
    for name in marker['files']:
        temp=target/(name+'.tmp');shutil.copy2(directory/name,temp);temp.replace(target/name)
    mark_complete(target,list(marker['files']))
    atomic_json(root/'ready.json',dict(source=str(directory),updated_at=now(),submission_ready=True))


def restore_ready(root):
    """Repair an interrupted tiny publish from an independently completed export."""
    try:valid=completed(root/'final')
    except ValueError:valid=False
    if not valid:
        ready=json.loads((root/'ready.json').read_text());publish(root,Path(ready['source']))


def reports(root):
    paths=[p for p in (root/'evaluation').glob('*/predictions.csv.gz') if completed(p.parent)]
    if not paths:return pd.DataFrame()
    rows=[]
    for path in paths:
        frame=pd.read_csv(path)
        for name,g in frame.groupby('model'):
            row=dict(strategy=g.strategy.iloc[0],seed=int(g.seed.iloc[0]),fold=int(g.fold.iloc[0]),model=name,
                **metrics(g.label,g.score,g.motif));rows.append(row)
    data=pd.DataFrame(rows);atomic_csv(root/'fold_metrics.csv',data)
    columns=['AP','hits@10','hits@30','hits@100','outside_global_hits@30','outside_global_hits@100']
    summary=data.groupby(['strategy','model'])[columns].agg(['mean','std','count']);summary.columns=['_'.join(x) for x in summary.columns]
    atomic_csv(root/'summary.csv',summary.reset_index())
    baseline=data[data.model=='A_base'][['strategy','seed','fold','AP','hits@30']].rename(columns={'AP':'baseline_AP','hits@30':'baseline_hits30'})
    paired=data.merge(baseline,on=['strategy','seed','fold']);paired['delta_AP']=paired.AP-paired.baseline_AP;paired['delta_hits30']=paired['hits@30']-paired.baseline_hits30
    atomic_csv(root/'paired_fold_deltas.csv',paired)
    choices=[]
    for name,g in paired.groupby('model'):
        s=g.groupby('strategy')[['AP','hits@30','delta_AP','delta_hits30']].mean()
        # Equal strategy weight, even if budget stops after a partial next seed.
        choices.append(dict(model=name,mean_AP=float(s.AP.mean()),mean_hits30=float(s['hits@30'].mean()),
            delta_AP=float(s.delta_AP.mean()),delta_hits30=float(s.delta_hits30.mean()),folds=len(g),strategies=len(s),
            admissible=bool(s.delta_AP.mean()>=-.01),complexity=VARIANTS[name]['complexity']))
    table=pd.DataFrame(choices).sort_values(['admissible','mean_hits30','mean_AP','complexity'],ascending=[False,False,False,True])
    atomic_csv(root/'selection_candidates.csv',table)
    return table


def worker(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    deadline=datetime.fromisoformat(args.deadline).timestamp();experiment_end=deadline-45*60
    config=load_config('configs/pgk2_v2.yaml');config['artifact_dir']=str(root)
    signal.signal(signal.SIGTERM,terminate)
    with (root/'.worker.lock').open('a') as lock,threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tables,_,manifest=load_data(config);frame=tables['labeled'];query=tables['leaderboard']
        validate_population(frame,config['v2']['baseline_source'])
        dependencies=[Path(__file__).with_name('branch_models.py'),Path(__file__).with_name('features.py')]
        dependencies+=list(Path(__file__).parent.joinpath('pgk2_v2').glob('*.py'))
        dependencies+=list(Path(__file__).resolve().parents[1].joinpath('marco').glob('*.py'))
        signature=digest(dict(source=file_digest(__file__),models=file_digest(Path(__file__).with_name('pgk2_targeted_models.py')),
            dependencies={str(p):file_digest(p) for p in dependencies},config=config,
            labels=frame[['compound_id','structure_id','label']].values.tolist(),variants=VARIANTS,device='cuda:0',versions=versions(),
            query=query[['compound_id','structure_id']].values.tolist()))
        if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text())['signature']!=signature:raise ValueError('Frozen plan changed; use a fresh output directory')
        if not (root/'plan.json').exists():atomic_json(root/'plan.json',dict(signature=signature,variants=VARIANTS,deadline=args.deadline,created_at=now(),
            folds=3,seeds=[2055,2056,2057,2058,2059],strategies=['scaffold','stratified'],outer_hyperparameters='fixed; final selection exploratory on mean CV hits30 with AP degradation guard .01',
            final_reserve_minutes=45,preprocessing_scope='every imputer, occurrence filter, quantile bound, SVD, scaler and PLS fitted on applicable training only',
            baseline_hyperparameters='AP penalty.1 and scale.5 fixed from first submission; prior selection used the same training dataset'))
        atomic_json(root/'data_manifest.json',manifest)
        bank=CachedBaseline(frame,config,root/'cache');bits,desc=raw_bank(frame);inside=motif(frame)
        completed_count=0;cv_timed_out=False
        try:
            # Complete first seed across both strategies before spending time on another.
            for seed in [2055,2056,2057,2058,2059]:
                for fold in range(3):
                    for strategy in ['scaffold','stratified']:
                        check(experiment_end,root);source=Path(config['v2']['baseline_source'])/f'nodes/seed_{seed}/{strategy}/fold_{fold}'
                        directory=root/'evaluation'/f'{strategy}_{seed}_{fold}';directory.mkdir(parents=True,exist_ok=True)
                        if completed(directory):completed_count+=1;continue
                        start=time.monotonic();train,valid=bank.scope(source)
                        atomic_json(root/'status.json',dict(state='experiments',completed_jobs=completed_count,total_jobs=30,seed=seed,fold=fold,strategy=strategy,updated_at=now(),deadline=args.deadline))
                        offset,block=bank.whole_oof(source,experiment_end);base=bank.heldout(source)
                        outputs=[];groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy()
                        for name in VARIANTS:
                            check(experiment_end,root);began=time.monotonic()
                            correction,audit=fit_correction(name,bits[train],desc[train],bank.y[train],offset,block,inside[train],groups[train],seed+97*fold,'cuda:0')
                            score=base.copy()
                            if correction is not None:score+=correction.delta(bits[valid],desc[valid],base,inside[valid])
                            out=frame.iloc[valid][['compound_id','structure_id','scaffold','label']].copy()
                            out=out.assign(motif=inside[valid],score=score,base_score=base,model=name,strategy=strategy,seed=seed,fold=fold)
                            outputs.append(out);atomic_json(directory/(name+'_audit.json'),dict(train=train,valid=valid,training_labels_sha256=digest(bank.y[train].tolist()),**audit))
                            LOG.info('FIT %s %s seed=%d fold=%d %.2fs',name,strategy,seed,fold,time.monotonic()-began)
                        atomic_csv(directory/'predictions.csv.gz',pd.concat(outputs,ignore_index=True),compression='gzip')
                        mark_complete(directory,['predictions.csv.gz']+[name+'_audit.json' for name in VARIANTS]);completed_count+=1
                        reports(root);LOG.info('DONE %d/30 %.1fs RSS%.0fMiB',completed_count,time.monotonic()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                        bank.memo.clear();gc.collect()
        except BudgetExpired as error:
            cv_timed_out=True;LOG.warning('CV stopped: %s',error)
        atomic_json(root/'experiment_status.json',dict(state='timed_out' if cv_timed_out else 'complete',completed_jobs=completed_count,planned_jobs=30))
        selection=reports(root)
        if selection.empty:raise BudgetExpired('No complete evaluation; original submission retained as fallback')
        choice=selection[selection.admissible].iloc[0].to_dict();name=choice['model']
        atomic_json(root/'selected.json',dict(selected=choice,criterion='equal-strategy mean CV hits30, AP tie-break; AP loss <=.01; not leaderboard labels'))
        LOG.info('SELECT %s %s',name,choice);members=[]
        final_root=root/'refit';final_root.mkdir(exist_ok=True)
        # Produce a complete reloadable export as each seed finishes; retain the latest valid export on timeout.
        try:
            for seed in [2055,2056,2057,2058,2059]:
                check(deadline-40,root)
                atomic_json(root/'status.json',dict(state='refit',variant=name,completed_seed_members=len(members),seed=seed,updated_at=now(),deadline=args.deadline))
                sources=[Path(config['v2']['baseline_source'])/f'nodes/seed_{seed}/scaffold/fold_{i}' for i in range(3)]
                full_offset=np.full(len(frame),np.nan);blocks=np.full(len(frame),-1)
                for i,source in enumerate(sources):
                    check(deadline-40,root);_,valid=bank.scope(source);full_offset[valid]=bank.heldout(source);blocks[valid]=i
                if not np.isfinite(full_offset).all():raise ValueError('Incomplete full-training whole-baseline OOF')
                # AP is fitted to out-of-fold legacy QFE, separately from the whole-base offset above.
                legacy_oof=np.full(len(frame),np.nan)
                for source in sources:
                    _,valid=bank.scope(source);model=bank.bundle(source).legacy
                    legacy_oof[valid]=model.predict_proba(bank.fp[valid],bank.banks['pharm2d'][valid])[:,1]
                directory=final_root/f'seed_{seed}';directory.mkdir(exist_ok=True)
                if completed(directory):member=joblib.load(directory/'member.joblib')
                else:
                    if seed==2055:legacy=joblib.load('artifacts/pgk2_v2/final/model.joblib').legacy
                    else:
                        check(deadline-180,root);local=deepcopy(config);local['seed']=seed
                        study=BranchStudy(frame,bank.fp,bank.banks['pharm2d'],dict(family='pharm2d',budget=2048,name='pharm2d_2048'),frame.scaffold.to_numpy(),local)
                        legacy=study.node(np.arange(len(frame)),np.array([],int),seed,directory/'legacy').base_model()
                    head=SparseOffsetLogistic(.1).fit(bank.ap,bank.y,clipped_logit(legacy_oof))
                    correction,audit=fit_correction(name,bits,desc,bank.y,full_offset,blocks,inside,frame.scaffold.to_numpy(),seed,'cuda:0')
                    member=Member(BaseBundle(legacy,head),correction,seed)
                    _dump(directory/'member.joblib',member);atomic_json(directory/'audit.json',dict(train=np.arange(len(frame)),seed=seed,**audit));mark_complete(directory,['member.joblib','audit.json'])
                members.append(member);check(deadline-15,root)
                destination=root/'exports'/f'{name}_{len(members)}seeds'
                if not completed(destination):export(destination,query,Ensemble(members.copy(),name),config,dict(validation=choice,exploratory=True,created_at=now()))
                publish(root,destination);bank.memo.clear();gc.collect()
                LOG.info('READY %s seed_members=%d',name,len(members))
        except BudgetExpired as error:LOG.warning('Final budget: %s; retaining latest complete export',error)
        atomic_json(root/'status.json',dict(state='complete' if not cv_timed_out else 'cv_partial_export_ready',completed_jobs=completed_count,total_jobs=30,
            variant=name,seed_members=len(members),submission_state='complete' if completed(root/'final') else 'fallback',finished_at=now(),deadline=args.deadline,
            maximum_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,gpu_peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2))


def supervise(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=datetime.fromisoformat(args.deadline).timestamp()
        if deadline<=time.time():raise ValueError('Absolute deadline already passed')
        original=Path('artifacts/pgk2_v2/final')
        if not completed(original):raise ValueError('Original submission checkpoint invalid')
        fallback=root/'exports'/'original_fallback'
        if not fallback.exists():shutil.copytree(original,fallback)
        if not (root/'ready.json').exists():publish(root,fallback)
        atomic_json(root/'budget.json',dict(started_at=now(),absolute_deadline=args.deadline,experiment_end=datetime.fromtimestamp(deadline-45*60,ZoneInfo('Europe/Zagreb')).isoformat(),
            hard_stop=True,fallback='original proven 8-hit submission, never claimed improved',requested_total_hours=3))
        command=[sys.executable,'-m','dreamq.pgk2_targeted','worker','--output',str(root),'--deadline',args.deadline]
        process=subprocess.Popen(command,start_new_session=True)
        atomic_json(root/'process.json',dict(supervisor_pid=os.getpid(),worker_pid=process.pid,deadline=args.deadline))
        try:code=process.wait(timeout=max(1,deadline-time.time()-25))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
            restore_ready(root)
            atomic_json(root/'status.json',dict(state='hard_deadline_reached',finished_at=now(),submission_ready=bool(completed(root/'final')),ready_source=json.loads((root/'ready.json').read_text())))
            return
        restore_ready(root)
        if code:
            atomic_json(root/'failure.json',dict(worker_exit=code,at=now(),submission_ready=bool(completed(root/'final'))))
            raise SystemExit(code)


def main():
    parser=argparse.ArgumentParser(description='Bounded amide follow-up with robust preprocessing and QFE8 one/two layers')
    parser.add_argument('command',choices=['worker','supervise','report']);parser.add_argument('--output',default='artifacts/pgk2_targeted_3h')
    parser.add_argument('--deadline',default='2026-12-09T20:15:31+00:00')
    args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if args.command=='report':reports(Path(args.output));return
    try:
        if args.command=='supervise':supervise(args)
        else:worker(args)
    except BudgetExpired as error:
        root=Path(args.output);atomic_json(root/'status.json',dict(state='budget_exhausted',reason=str(error),finished_at=now(),fallback_ready=(root/'ready.json').exists()))
    except Exception as error:
        LOG.exception('Stopped; prior exports retained');root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now()));raise


if __name__=='__main__':main()
