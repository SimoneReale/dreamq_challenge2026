"""Three-hour nested molecular-kernel rescue experiment with bounded refits."""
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
from dreamq.utils import digest,file_digest,versions
from dreamq.night_branches_features import inputs as chemical_inputs
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed,mark_complete
from dreamq.pgk2_targeted import CachedBaseline,validate_population,check,BudgetExpired,now,terminate,publish,restore_ready,export
from dreamq.pgk2_retune import TeacherBank,reports
from dreamq.pgk2_v2.inputs import load_data
from dreamq.pgk2_v2.engine import motif
from dreamq.pgk2_v2.reporting import metrics
from dreamq.pgk2_kernel_rescue_models import VIEWS,ALPHAS,RECIPES,CalibratedKernel,generalized_tanimoto,fuse,combine_scores,RescueMember,RescueEnsemble

LOG=logging.getLogger(__name__)
SEEDS=[2055,2056,2057,2058,2059]
C10=dict(view='morgan2',C=10.)


def link_tree(source,target):
    """Existing immutable cache files are shared; new fits write their own paths."""
    source,target=Path(source),Path(target)
    if not source.exists():return
    for path in source.rglob('*'):
        if path.is_file() and not path.name.endswith('.tmp'):
            destination=target/path.relative_to(source);destination.parent.mkdir(parents=True,exist_ok=True)
            if not destination.exists():os.link(path,destination)


def summarize_candidates(blocks):
    baseline=[metrics(b['y'],b['base'],b['inside']) for b in blocks];rows=[]
    for name in RECIPES:
        values=[metrics(b['y'],fuse(b['base'],b['prob'],name),b['inside']) for b in blocks]
        delta=np.array([v['AP']-r['AP'] for v,r in zip(values,baseline)])
        hits=np.array([v['hits@30']-r['hits@30'] for v,r in zip(values,baseline)])
        outside=[v['outside_AP']-r['outside_AP'] for v,r in zip(values,baseline) if v['outside_AP'] is not None and r['outside_AP'] is not None]
        mean=float(delta.mean());se=float(delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta)>1 else 0.
        eligible=bool(mean>=.002 and mean-.5*se>0 and (delta>0).sum()>=2 and hits.mean()>=-1e-10 and hits.min()>=-1 and
                      (not outside or np.mean(outside)>=-.01))
        rows.append(dict(recipe=name,mean_AP=float(np.mean([v['AP'] for v in values])),mean_hits30=float(np.mean([v['hits@30'] for v in values])),
            delta_AP=mean,delta_AP_se=se,delta_hits30=float(hits.mean()),AP_wins=int((delta>0).sum()),
            outside_delta_AP=float(np.mean(outside)) if outside else None,admissible=eligible,conservative_score=mean-.5*se))
    acceptable=sorted([r for r in rows if r['admissible']],key=lambda r:(r['conservative_score'],r['delta_hits30']),reverse=True)
    top1=[acceptable[0]['recipe']] if acceptable else [];top3=[];families=set()
    for row in acceptable:
        name=row['recipe'];family=tuple(RECIPES[name]['views'])
        if family in families:continue
        top3.append(name);families.add(family)
        if len(top3)==3:break
    # Check the proposed averaged rule on the same inner folds before deploying it.
    if top3:
        combined=[metrics(b['y'],combine_scores(b['base'],b['prob'],top3),b['inside']) for b in blocks]
        if np.mean([v['AP']-r['AP'] for v,r in zip(combined,baseline)])<.002 or np.mean([v['hits@30']-r['hits@30'] for v,r in zip(combined,baseline)])< -1e-10:top3=top1.copy()
    return top1,top3,rows


class KernelStore:
    def __init__(self,frame,config,baseline,root,deadline):
        self.frame,self.y,self.root,self.deadline=frame,frame.label.to_numpy(),Path(root),deadline
        self.root.mkdir(parents=True,exist_ok=True)
        chemical,_=chemical_inputs(frame,config['cache_dir']);self.banks={name:chemical[name] for name in VIEWS if name!='pharm2d'}
        self.banks['pharm2d']=baseline.banks['pharm2d'];self.identities=frame.structure_id.to_numpy();self.grams={};self.memo={}
        self.signature=digest(dict(smiles=frame.canonical_smiles.tolist(),views=VIEWS,versions=versions(),
            source=file_digest(Path(__file__).with_name('pgk2_kernel_rescue_models.py')),
            split_source=file_digest(Path(__file__).with_name('cross_validation.py')),
            feature_source=file_digest(Path(__file__).with_name('night_branches_features.py'))))
        for view in VIEWS:
            check(deadline,self.root);directory=self.root/'grams'/view;directory.mkdir(parents=True,exist_ok=True)
            if not completed(directory):
                kernel=generalized_tanimoto(self.banks[view],self.banks[view]);path=directory/'kernel.tmp.npy';np.save(path,kernel);path.replace(directory/'kernel.npy')
                atomic_json(directory/'manifest.json',dict(signature=self.signature,view=view,labels_used=False,shape=kernel.shape,dtype=str(kernel.dtype)))
                mark_complete(directory,['kernel.npy','manifest.json']);del kernel
            manifest=json.loads((directory/'manifest.json').read_text())
            if manifest['signature']!=self.signature:raise ValueError('Molecular kernel cache signature changed')
            self.grams[view]=np.load(directory/'kernel.npy',mmap_mode='r');LOG.info('KERNEL ready %s',view)
    def get(self,train,groups,view,seed):
        check(self.deadline,self.root);train=np.asarray(train,int)
        key=digest(dict(kernel=self.signature,view=view,rows=train.tolist(),labels=self.y[train].tolist(),groups=np.asarray(groups)[train].tolist(),seed=seed,alphas=ALPHAS))
        if key in self.memo:return self.memo[key]
        directory=self.root/'models'/key;directory.mkdir(parents=True,exist_ok=True)
        if completed(directory):model=joblib.load(directory/'model.joblib')
        else:
            model=CalibratedKernel().fit(self.grams[view],train,self.y,groups,self.identities,seed)
            _dump(directory/'model.joblib',model)
            atomic_json(directory/'audit.json',dict(train=train,view=view,seed=seed,calibration=model.audit,split_info=model.split_info,
                landmarks=model.model.landmarks,fit=model.model.audit,all_learned_steps_training_only=True))
            mark_complete(directory,['model.joblib','audit.json'])
        np.testing.assert_array_equal(model.rows,train);self.memo[key]=model;return model
    def predict(self,model,valid,view):return model.probability_kernel(self.grams[view][np.ix_(valid,model.model.landmarks)])
    def attach(self,model,view):
        # A detached copy prevents reference attachment from altering a shared cache object.
        import copy
        result=copy.copy(model);result.reference=self.banks[view][model.model.landmarks].copy();return result


class Study:
    def __init__(self,frame,config,root,deadline):
        self.frame,self.config,self.root,self.deadline=frame,config,Path(root),deadline
        link_tree('artifacts/pgk2_targeted_3h/cache/baseline',self.root/'cache/baseline')
        self.base=CachedBaseline(frame,config,self.root/'cache');self.inside=motif(frame);self.y=self.base.y
        self.kernels=KernelStore(frame,config,self.base,self.root/'kernel_cache',deadline)
        self.teacher=TeacherBank.__new__(TeacherBank);self.teacher.frame=frame;self.teacher.y=self.y;self.teacher.deadline=deadline
        self.teacher.root=self.root/'teacher_cache';self.teacher.root.mkdir(exist_ok=True);self.teacher.memo={}
        paths=list(Path('artifacts/pgk2_retune_3h/kernels').glob('*_morgan2.npy'))
        if len(paths)!=1:raise ValueError('Expected exactly one validated previous Morgan2 Gram')
        self.teacher.grams={'morgan2':np.load(paths[0],mmap_mode='r')};self.teacher.banks={'morgan2':self.base.fp}
        if self.teacher.grams['morgan2'].shape!=(len(frame),len(frame)):raise ValueError('Previous Gram population mismatch')
        from dreamq.residual_quantum_kernel.tanimoto import tanimoto_kernel
        probe=np.unique(np.linspace(0,len(frame)-1,32,dtype=int))
        np.testing.assert_allclose(self.teacher.grams['morgan2'][np.ix_(probe,probe)],
            tanimoto_kernel(self.base.fp[probe],self.base.fp[probe]),rtol=0,atol=5e-8)
        link_tree('artifacts/pgk2_retune_3h/kernels/models',self.teacher.root/'models')
    def set_deadline(self,deadline):self.deadline=deadline;self.kernels.deadline=deadline;self.teacher.deadline=deadline
    def node(self,source,groups,seed):
        train,valid=self.base.scope(source);prob={}
        for view in VIEWS:
            check(self.deadline,self.root);model=self.kernels.get(train,groups,view,seed);prob[view]=self.kernels.predict(model,valid,view)
        teacher=self.teacher.get(train,groups,C10,seed);prob['c10']=expit(self.teacher.predict(teacher,valid))
        return dict(train=train,valid=valid,y=self.y[valid],inside=self.inside[valid],base=self.base.heldout(source),prob=prob,source=str(source))
    def tune(self,sources,groups,seed,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);blocks=[]
        for i,source in enumerate(sources):blocks.append(self.node(source,groups,seed+13*(i+1)))
        parent=set(blocks[0]['train'])|set(blocks[0]['valid']);valid=[]
        for block in blocks:
            if set(block['train'])&set(block['valid']) or set(block['train'])|set(block['valid'])!=parent:raise ValueError('Inner scope escaped parent')
            valid.extend(block['valid'].tolist())
        if sorted(valid)!=sorted(parent):raise ValueError('Inner blocks do not partition parent')
        top1,top3,rows=summarize_candidates(blocks)
        atomic_csv(directory/'candidates.csv',pd.DataFrame(rows))
        atomic_json(directory/'selection.json',dict(top1=top1,top3=top3,criterion='delta AP >=.002; positive half-SE margin; >=2 inner AP wins; mean hits30 >=0; min delta hits30 >=-1; outside delta AP >=-.01',
            lineage=[dict(source=b['source'],train=b['train'],valid=b['valid']) for b in blocks]))
        return top1,top3


def diagnostics(root):
    reports(root);pieces=[]
    for path in (root/'evaluation').glob('*/predictions.csv.gz'):
        if not completed(path.parent):continue
        frame=pd.read_csv(path);frame['rank']=frame.groupby('model').score.rank(ascending=False,method='average');pieces.append(frame[frame.label==1])
    if pieces:
        positive=pd.concat(pieces,ignore_index=True);atomic_csv(root/'positive_ranks.csv',positive)
        named={'Z45723235':10,'Z351264444':16,'Z2479687389':22,'Z2080929654':25,'Z1675240202':28}
        five=positive[positive.compound_id.isin(named)].copy();five['SDF_Name']=five.compound_id.map(named);atomic_csv(root/'five_sdf_diagnostics.csv',five)


def worker(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True);deadline=datetime.fromisoformat(args.deadline).timestamp();cv_end=deadline-30*60
    signal.signal(signal.SIGTERM,terminate)
    with (root/'.worker.lock').open('a') as lock,threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=load_config('configs/pgk2_v2.yaml');cfg['artifact_dir']=str(root);tables,_,manifest=load_data(cfg)
        frame,query=tables['labeled'],tables['leaderboard'];validate_population(frame,cfg['v2']['baseline_source'])
        dependencies=[Path(__file__).with_name(n) for n in ['pgk2_kernel_rescue_models.py','pgk2_targeted.py','pgk2_targeted_models.py',
            'pgk2_retune.py','pgk2_retune_models.py','night_branches_features.py','cross_validation.py','model_zoo.py']]
        dependencies+=list(Path(__file__).parent.joinpath('pgk2_v2').glob('*.py'))
        dependencies+=list(Path(__file__).resolve().parents[1].joinpath('marco').glob('*.py'))
        signature=digest(dict(config=cfg,recipes=RECIPES,alphas=ALPHAS,versions=versions(),
            code={str(p):file_digest(p) for p in [Path(__file__)]+dependencies},
            population=frame[['compound_id','structure_id','label']].values.tolist(),query=query[['compound_id','structure_id']].values.tolist()))
        if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text())['signature']!=signature:raise ValueError('Frozen plan mismatch')
        atomic_json(root/'plan.json',dict(signature=signature,created_at=now(),deadline=args.deadline,views=VIEWS,alphas=ALPHAS,recipes=RECIPES,
            folds=3,seeds=SEEDS,strategies=['scaffold','stratified'],full_refit_reserve_minutes=30,
            method='class-balanced Nystrom ridge on training-only positive/hard-negative/random-negative landmarks; grouped OOF sigmoid; average two regularizations; probability fusion with original quantum baseline',
            validation='fixed recipes and nested conservative top1/top3; outer labels reporting only; repeatedly explored 39 positives, exploratory'))
        atomic_json(root/'data_manifest.json',manifest)
        atomic_json(root/'status.json',dict(state='initializing',completed_jobs=0,total_jobs=30,deadline=args.deadline,updated_at=now()))
        study=Study(frame,cfg,root,cv_end);count=0;timed=False
        try:
            for seed in SEEDS:
                for fold in range(3):
                    for strategy in ['scaffold','stratified']:
                        check(cv_end,root);directory=root/'evaluation'/f'{strategy}_{seed}_{fold}';directory.mkdir(parents=True,exist_ok=True)
                        if completed(directory):count+=1;continue
                        began=time.monotonic();source=Path(cfg['v2']['baseline_source'])/f'nodes/seed_{seed}/{strategy}/fold_{fold}';node_seed=seed+97*fold
                        groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy()
                        atomic_json(root/'status.json',dict(state='nested_cv',completed_jobs=count,total_jobs=30,seed=seed,fold=fold,strategy=strategy,updated_at=now(),deadline=args.deadline))
                        children=[Path(record['base_directory']).parent for record in json.loads((source/'base_oof/audit.json').read_text())['folds']]
                        top1,top3=study.tune(children,groups,node_seed,directory/'inner');block=study.node(source,groups,node_seed)
                        predictions={'baseline':block['base'],**{name:fuse(block['base'],block['prob'],name) for name in RECIPES}}
                        predictions['selected_conservative']=combine_scores(block['base'],block['prob'],top1)
                        predictions['selected_top3']=combine_scores(block['base'],block['prob'],top3)
                        rows=[frame.iloc[block['valid']][['compound_id','structure_id','scaffold','label']].assign(score=score,motif=block['inside'],model=name,strategy=strategy,seed=seed,fold=fold) for name,score in predictions.items()]
                        atomic_csv(directory/'predictions.csv.gz',pd.concat(rows,ignore_index=True),compression='gzip')
                        mark_complete(directory,['predictions.csv.gz','inner/selection.json','inner/candidates.csv']);count+=1
                        reports(root);LOG.info('DONE %d/30 %.1fs selected=%s RSS%.0fMiB',count,time.monotonic()-began,top3,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                        study.base.memo.clear();study.kernels.memo.clear();study.teacher.memo.clear();gc.collect()
                        if args.max_jobs and count>=args.max_jobs:return
        except BudgetExpired as error:timed=True;LOG.warning('CV phase stopped: %s',error)
        diagnostics(root);atomic_json(root/'experiment_status.json',dict(completed_jobs=count,planned_jobs=30,timed_out=timed))
        study.set_deadline(deadline-40);check(deadline-600,root)
        sources=[Path(cfg['v2']['baseline_source'])/f'nodes/seed_2055/scaffold/fold_{i}' for i in range(3)]
        top1,top3=study.tune(sources,frame.scaffold.to_numpy(),2055,root/'full_selection')
        paired=pd.read_csv(root/'paired_fold_deltas.csv');selected=paired[paired.model=='selected_top3']
        scaffold=selected[selected.strategy=='scaffold'];gate=bool(count>=12 and selected.delta_AP.mean()>0 and selected.delta_hits30.mean()>0 and scaffold.delta_AP.mean()>=0 and scaffold.delta_hits30.mean()>=0)
        # Retain a clearly marked fixed ensemble candidate when selection falls back; never call it an improvement.
        recipes=top3 or ['multiview_p30'];atomic_json(root/'selected.json',dict(recipes=recipes,inner_selected=top3,exploratory_fixed_fallback=not bool(top3),nested_gate_passed=gate,
            full_selection='scaffold inner CV only; outer gate is an exploratory acceptance check, not independent evidence'))
        members=[]
        for seed in SEEDS:
            check(deadline-90,root);atomic_json(root/'status.json',dict(state='refit',completed_jobs=count,seed=seed,completed_seed_members=len(members),deadline=args.deadline,updated_at=now()))
            old=joblib.load(f'artifacts/pgk2_targeted_3h/refit/seed_{seed}/member.joblib');train=np.arange(len(frame));groups=frame.scaffold.to_numpy()
            needed=set(v for name in recipes for v in RECIPES[name]['views']);branches={}
            for view in sorted(needed-{'c10'}):branches[view]=study.kernels.attach(study.kernels.get(train,groups,view,seed),view)
            teacher=study.teacher.attach_references(study.teacher.get(train,groups,C10,seed)) if 'c10' in needed else None
            members.append(RescueMember(old.base,branches,teacher,recipes,seed));destination=root/'exports'/f'kernel_rescue_{len(members)}seeds'
            export(destination,query,RescueEnsemble(members.copy()),cfg,dict(recipes=recipes,nested_gate_passed=gate,exploratory=True,created_at=now()))
            (destination/'METHOD.md').write_text('Local candidate; no upload. Original Tanimoto + PLS12/QFE12 + AtomPair baseline, fused with calibrated molecular-kernel classifiers. '
                'Branches use class-balanced Nystrom ridge with two fixed penalties averaged after group-OOF sigmoid calibration. All positive/hard-negative/random-negative landmarks and coefficients use training rows only. '
                'Recipes combine probabilities with fixed baseline weights; one diagnostic uses logit fusion. Nested selection requires stable inner AP gains, hits30 non-degradation and an outside-family AP guard. '
                'Original Marco code is unchanged. Labels from leaderboard submissions are never inferred. Same 39 positives have been explored repeatedly; this is exploratory evidence. '
                'Five-seed mean-logit bagging is a fixed deployment choice, not validated directly by individual-seed outer metrics. Quantum masking is architectural, not proof of quantum advantage. CSV300 is an audit export.\n')
            marker=json.loads((destination/'complete.json').read_text());mark_complete(destination,list(marker['files']))
            if gate and top3 and json.loads((destination/'quantum_ablation.json').read_text())['maximum_score_change']>1e-8:publish(root,destination)
            atomic_json(root/'latest_candidate.json',dict(directory=str(destination),seed_members=len(members),nested_gate_passed=gate,inner_selected=top3))
            LOG.info('CANDIDATE ready %d seeds gate=%s',len(members),gate);study.kernels.memo.clear();study.teacher.memo.clear();gc.collect()
        atomic_json(root/'status.json',dict(state='complete' if not timed else 'partial_cv_complete',completed_jobs=count,total_jobs=30,recipes=recipes,
            seed_members=len(members),nested_gate_passed=gate,ready_source=json.loads((root/'ready.json').read_text()),finished_at=now(),
            maximum_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2))


def supervise(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=datetime.fromisoformat(args.deadline).timestamp()
        if deadline<=time.time():raise ValueError('Deadline already passed')
        fallback=root/'exports/original_fallback'
        if not fallback.exists():shutil.copytree('artifacts/pgk2_v2/final',fallback)
        if not (root/'ready.json').exists():publish(root,fallback)
        atomic_json(root/'budget.json',dict(started_at=now(),absolute_deadline=args.deadline,hard_stop=True,full_refit_reserve_minutes=30,maximum_hours_from_request=3))
        command=[sys.executable,'-m','dreamq.pgk2_kernel_rescue','worker','--output',str(root),'--deadline',args.deadline]
        process=subprocess.Popen(command,start_new_session=True);atomic_json(root/'process.json',dict(supervisor_pid=os.getpid(),worker_pid=process.pid,deadline=args.deadline))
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
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['worker','supervise','report'])
    parser.add_argument('--output',default='artifacts/pgk2_kernel_rescue_3h');parser.add_argument('--deadline',default='2026-12-09T22:28:17+00:00')
    parser.add_argument('--max-jobs',type=int,default=0);args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        if args.command=='worker':worker(args)
        elif args.command=='supervise':supervise(args)
        else:diagnostics(Path(args.output))
    except BudgetExpired as error:
        LOG.warning('Stopped at budget: %s',error);atomic_json(Path(args.output)/'status.json',dict(state='budget_exhausted',reason=str(error),finished_at=now()))
    except Exception as error:
        LOG.exception('Stopped; prior exports retained');root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now()));raise


if __name__=='__main__':main()
