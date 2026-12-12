"""Bounded nested search for teacher kernels and joint quantum residual readouts."""
from datetime import datetime
from pathlib import Path
import argparse,fcntl,gc,json,logging,os,resource,shutil,signal,subprocess,sys,time
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from marco.config import load_config
from marco.experiments import _dump
from dreamq.cross_validation import make_splits
from dreamq.utils import digest,file_digest,versions
from dreamq.pgk2_targeted import (CachedBaseline,validate_population,check,BudgetExpired,now,terminate,
                                 publish,restore_ready,export)
from dreamq.pgk2_targeted_models import raw_bank
from dreamq.pgk2_v2.inputs import load_data
from dreamq.pgk2_v2.engine import motif
from dreamq.pgk2_v2.reporting import metrics
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed,mark_complete
from dreamq.pgk2_retune_models import (TEACHERS,HEADS,SCALES,binary_morgan,kernel_for,KernelTeacher,
                                      WeightedHead,ExtraFeatures,design,JointMember,JointEnsemble)

LOG=logging.getLogger(__name__)
SEEDS=[2055,2056,2057,2058,2059]
ENCODER='features/quantum_pls_residual12_residual_z_concat'


def quality(y,score):
    # Fractional hits for ties, consistent with previous reports.
    m=metrics(y,score)
    return dict(AP=m['AP'],hits30=m['hits@30'])


def select_candidates(rows,reference,family=None):
    candidates=[]
    for row in rows:
        if family is not None and row['family']!=family:continue
        if row['AP']>=reference['AP']-.01:candidates.append(row)
    if not candidates:return dict(reference)
    return dict(max(candidates,key=lambda r:(round(r['hits30'],10),r['AP'],-r.get('complexity',0),-r.get('scale',0))))


class TeacherBank:
    def __init__(self,frame,banks,root,deadline):
        self.frame,self.y,self.banks,self.root,self.deadline=frame,frame.label.to_numpy(),banks,Path(root),deadline
        self.root.mkdir(parents=True,exist_ok=True);self.grams={}
        # These kernels use structures only, and can safely be shared by all folds.
        population=digest(dict(rows=frame[['compound_id','canonical_smiles']].values.tolist(),
            kernel_source=file_digest(Path(__file__).with_name('pgk2_retune_models.py')),versions=versions()))
        for view in ['morgan2','morgan3','functional_mix']:
            check(deadline,self.root);path=self.root/f'{population}_{view}.npy'
            if not path.exists():
                temp=path.with_suffix('.tmp.npy');np.save(temp,kernel_for(view,banks,banks).astype(np.float32));temp.replace(path)
            gram=np.load(path,mmap_mode='r')
            if gram.shape!=(len(frame),len(frame)):raise ValueError('Kernel shape mismatch')
            self.grams[view]=gram
        self.memo={}
    def get(self,train,groups,spec,seed):
        check(self.deadline,self.root);train=np.asarray(train,int)
        key=digest(dict(train=train.tolist(),labels=self.y[train].tolist(),groups=np.asarray(groups)[train].tolist(),spec=spec,seed=seed,
                        source=file_digest(Path(__file__).with_name('pgk2_retune_models.py')),versions=versions()))
        if key in self.memo:return self.memo[key]
        path=self.root/'models'/f'{key}.joblib';path.parent.mkdir(exist_ok=True)
        if path.exists():model=joblib.load(path)
        else:
            matrix=self.grams[spec['view']][np.ix_(train,train)]
            model=KernelTeacher(spec,seed).fit(matrix,self.y[train],np.asarray(groups)[train],train)
            _dump(path,model)
        np.testing.assert_array_equal(model.row_ids,train)
        self.memo[key]=model;return model
    def predict(self,model,valid):return model.score_kernel(self.grams[model.spec['view']][np.ix_(valid,model.row_ids)])
    def crossfit(self,train,groups,spec,seed):
        train=np.asarray(train,int);splits,info=make_splits(self.y[train],np.asarray(groups)[train],3,seed)
        out=np.full(len(train),np.nan);audit=[]
        for i,(t,v) in enumerate(splits):
            model=self.get(train[t],groups,spec,seed+i+1);out[v]=self.predict(model,train[v])
            audit.append(dict(train=train[t].tolist(),valid=train[v].tolist(),calibration=model.audit))
        if not np.isfinite(out).all():raise ValueError('Incomplete training-only teacher crossfit')
        return out,dict(folds=audit,split_info=info)
    def attach_references(self,model):
        model.references={k:x[model.row_ids].copy() for k,x in self.banks.items() if k in
                          (['morgan2','functional'] if model.spec['view']=='functional_mix' else [model.spec['view']])}
        return model


class Search:
    def __init__(self,frame,config,root,deadline):
        self.frame,self.config,self.root,self.deadline=frame,config,Path(root),deadline
        self.bank=CachedBaseline(frame,config,self.root/'cache')
        self.bits,self.desc=raw_bank(frame);self.inside=motif(frame);self.y=self.bank.y
        self.teachers=TeacherBank(frame,dict(morgan2=self.bank.fp,morgan3=binary_morgan(frame,3),functional=self.bits),self.root/'kernels',deadline)
    def children(self,source):
        records=json.loads((Path(source)/'base_oof/audit.json').read_text())['folds']
        return [Path(r['base_directory']).parent for r in records]
    def feature_pair(self,source):
        directory=Path(source)/ENCODER
        if not completed(directory):raise ValueError('Incomplete legacy feature checkpoint')
        with np.load(directory/'features.npz') as data:return data['train'],data['valid']
    def scope(self,source):return self.bank.scope(source)
    def tune(self,sources,groups,seed,audit_dir):
        """All selection labels are inside the parent's training partition."""
        audit_dir=Path(audit_dir);audit_dir.mkdir(parents=True,exist_ok=True)
        blocks=[]
        for i,source in enumerate(sources):
            train,valid=self.scope(source);blocks.append((source,train,valid,seed+13*(i+1)))
        parent=set(blocks[0][1])|set(blocks[0][2]);validation=[]
        for source,t,v,s in blocks:
            if set(t)&set(v) or set(t)|set(v)!=parent:raise ValueError('Inner scope escaped parent training')
            validation.extend(v.tolist())
        if sorted(validation)!=sorted(parent):raise ValueError('Inner validation does not partition parent training')
        reference_scores=[]
        for source,t,v,s in blocks:reference_scores.append(quality(self.y[v],self.bank.heldout(source)))
        reference=dict(family='baseline',AP=float(np.mean([r['AP'] for r in reference_scores])),
                       hits30=float(np.mean([r['hits30'] for r in reference_scores])),complexity=0)
        teacher_rows=[]
        for number,spec in enumerate(TEACHERS):
            result=[]
            for source,t,v,s in blocks:
                teacher=self.teachers.get(t,groups,spec,s);result.append(quality(self.y[v],self.teachers.predict(teacher,v)))
            teacher_rows.append(dict(index=number,**spec,AP=float(np.mean([r['AP'] for r in result])),hits30=float(np.mean([r['hits30'] for r in result]))))
        # Teacher chosen on inner ranking AP, with hits30 as a tie-breaker.
        best=max(teacher_rows,key=lambda r:(r['AP'],r['hits30']));spec=TEACHERS[best['index']]
        LOG.info('INNER teacher %s AP %.5f hits30 %.3f scope=%s',spec,best['AP'],best['hits30'],audit_dir)
        atomic_csv(audit_dir/'teacher_candidates.csv',pd.DataFrame(teacher_rows))
        measurements={};lineage=[]
        for source,t,v,s in blocks:
            check(self.deadline,self.root);offset,audit=self.teachers.crossfit(t,groups,spec,s)
            teacher=self.teachers.get(t,groups,spec,s);valid_offset=self.teachers.predict(teacher,v)
            legacy_train,legacy_valid=self.feature_pair(source);extras={};designs={}
            for family in ['joint','linear','rff','qfe1','qfe2','amide_balanced']:
                check(self.deadline,self.root)
                if family=='joint':extra_t=extra_v=None
                else:
                    mapping='linear' if family=='amide_balanced' else family
                    if mapping not in extras:
                        transform=ExtraFeatures(mapping,s).fit(self.bits[t],self.desc[t],self.y[t],offset)
                        extras[mapping]=(transform.transform(self.bits[t],self.desc[t]),transform.transform(self.bits[v],self.desc[v]))
                    extra_t,extra_v=extras[mapping]
                designs[family]=(design(legacy_train,self.bank.ap[t],extra_t),design(legacy_valid,self.bank.ap[v],extra_v))
            for index,head_spec in enumerate(HEADS):
                check(self.deadline,self.root);family=head_spec['family'];xt,xv=designs[family]
                weight=self.weights(t,head_spec)
                head=WeightedHead(head_spec['regularization']).fit(xt,self.y[t],offset,weight)
                delta=head.correction(xv)
                for scale in SCALES:measurements.setdefault((index,scale),[]).append(quality(self.y[v],valid_offset+scale*delta))
            lineage.append(dict(source=str(source),train=t.tolist(),valid=v.tolist(),teacher_crossfit=audit))
        rows=[reference]
        for (index,scale),values in measurements.items():
            rows.append(dict(**HEADS[index],index=index,scale=scale,teacher=spec,complexity=1 if HEADS[index]['family']=='joint' else 2,
                             AP=float(np.mean([x['AP'] for x in values])),hits30=float(np.mean([x['hits30'] for x in values]))))
        selected=select_candidates(rows,reference)
        families={family:select_candidates(rows,reference,family) for family in ['joint','linear','rff','qfe1','qfe2','amide_balanced']}
        atomic_json(audit_dir/'selection.json',dict(selected=selected,families=families,baseline=reference,teacher=spec,
            criterion='inner mean hits30, AP tie-break; AP >= baseline minus .01',candidates=rows))
        atomic_json(audit_dir/'lineage.json',dict(blocks=lineage,learned_scope='every teacher calibration, head, scaler, PLS, SVD, quantile bound excludes inner validation'))
        return selected,families,spec
    def weights(self,train,spec):
        if spec['family']!='amide_balanced':return np.ones(len(train))
        y=self.y[train];inside=self.inside[train]
        return np.where(y==1,5.,1.)*np.where((y==1)&(~inside),2.,1.)*np.where((y==0)&inside,2.,1.)
    def fit(self,train,groups,choice,seed,transformer,legacy_train):
        spec=choice['teacher'];offset,audit=self.teachers.crossfit(train,groups,spec,seed)
        teacher=self.teachers.attach_references(self.teachers.get(train,groups,spec,seed))
        family=choice['family'];extra=None
        if family!='joint':extra=ExtraFeatures('linear' if family=='amide_balanced' else family,seed).fit(self.bits[train],self.desc[train],self.y[train],offset)
        x=design(legacy_train,self.bank.ap[train],None if extra is None else extra.transform(self.bits[train],self.desc[train]))
        head=WeightedHead(choice['regularization']).fit(x,self.y[train],offset,self.weights(train,choice))
        return JointMember(teacher,transformer,head,choice['scale'],extra,seed),dict(teacher_crossfit=audit,head=head.audit,choice=choice)
    def score(self,member,valid,ablate=False):
        return member.score_arrays({k:x[valid] for k,x in self.teachers.banks.items()},self.bank.banks['pharm2d'][valid],
                                   self.bank.ap[valid],self.bits[valid],self.desc[valid],ablate)


def reports(root):
    rows=[]
    for path in (root/'evaluation').glob('*/predictions.csv.gz'):
        if not completed(path.parent):continue
        data=pd.read_csv(path)
        for model,g in data.groupby('model'):
            rows.append(dict(strategy=g.strategy.iloc[0],seed=int(g.seed.iloc[0]),fold=int(g.fold.iloc[0]),model=model,**metrics(g.label,g.score,g.motif)))
    if not rows:return None
    table=pd.DataFrame(rows);atomic_csv(root/'fold_metrics.csv',table)
    columns=['AP','hits@10','hits@30','hits@100','outside_AP','outside_global_hits@30','outside_global_hits@100']
    summary=table.groupby(['strategy','model'])[columns].mean().reset_index();atomic_csv(root/'summary.csv',summary)
    reference=table[table.model=='baseline'].set_index(['strategy','seed','fold']);paired=[]
    for _,r in table.iterrows():
        b=reference.loc[(r.strategy,r.seed,r.fold)]
        paired.append(dict(strategy=r.strategy,seed=r.seed,fold=r.fold,model=r.model,delta_AP=r.AP-b.AP,delta_hits30=r['hits@30']-b['hits@30']))
    deltas=pd.DataFrame(paired);atomic_csv(root/'paired_fold_deltas.csv',deltas)
    aggregate=deltas.groupby('model')[['delta_AP','delta_hits30']].mean();atomic_csv(root/'mean_paired_deltas.csv',aggregate.reset_index())
    (root/'REPORT.md').write_text('# Nested follow-up\n\nParameters and family selection use inner labels only. Outer results describe each selection procedure. '
        'Same previously explored 39 positives; folds and seeds are correlated. No independent confirmation or promised leaderboard gain.\n\n'+summary.to_markdown(index=False)+'\n')
    return aggregate


def worker(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    deadline=datetime.fromisoformat(args.deadline).timestamp();experiment_end=deadline-35*60
    signal.signal(signal.SIGTERM,terminate)
    with (root/'.worker.lock').open('a') as lock,threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=load_config('configs/pgk2_v2.yaml');config['artifact_dir']=str(root)
        tables,_,manifest=load_data(config);frame,query=tables['labeled'],tables['leaderboard'];validate_population(frame,config['v2']['baseline_source'])
        signature=digest(dict(config=config,teachers=TEACHERS,heads=HEADS,scales=SCALES,
            code={str(p):file_digest(p) for p in [Path(__file__),Path(__file__).with_name('pgk2_retune_models.py')]},versions=versions(),
            data=frame[['compound_id','canonical_smiles','label','scaffold']].values.tolist(),query=query[['compound_id','structure_id']].values.tolist()))
        if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text())['signature']!=signature:raise ValueError('Frozen plan mismatch')
        atomic_json(root/'plan.json',dict(signature=signature,teachers=TEACHERS,heads=HEADS,scales=SCALES,
            outer_folds=30,seeds=SEEDS,deadline=args.deadline,final_reserve_minutes=35,
            procedure='inner choose teacher by AP, then joint head/scale/family by hits30 with AP guard; outer labels reporting only',
            legacy_encoder='reuse each training-only cached Marco PLS12+QFE12 encoder; encoder residual target remains original C1 teacher',
            amide_weights='positive5, outside-positive additional2, inside-negative2; never leaderboard-inferred labels',
            limitations='repeatedly explored same 39 positives; no guaranteed CV or leaderboard improvement'))
        atomic_json(root/'data_manifest.json',manifest)
        search=Search(frame,config,root,experiment_end);count=0;timed_out=False
        try:
            for seed in SEEDS:
                for fold in range(3):
                    for strategy in ['scaffold','stratified']:
                        check(experiment_end,root)
                        directory=root/'evaluation'/f'{strategy}_{seed}_{fold}';directory.mkdir(parents=True,exist_ok=True)
                        if completed(directory):count+=1;continue
                        began=time.monotonic();source=Path(config['v2']['baseline_source'])/f'nodes/seed_{seed}/{strategy}/fold_{fold}'
                        train,valid=search.scope(source);groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy();node_seed=seed+97*fold
                        atomic_json(root/'status.json',dict(state='nested_cv',completed_jobs=count,total_jobs=30,strategy=strategy,seed=seed,fold=fold,updated_at=now(),deadline=args.deadline))
                        choice,families,teacher_spec=search.tune(search.children(source),groups,node_seed,directory/'inner')
                        outputs={'baseline':search.bank.heldout(source)}
                        teacher=search.teachers.get(train,groups,teacher_spec,node_seed);outputs['teacher_selected']=search.teachers.predict(teacher,valid)
                        legacy_train,_=search.feature_pair(source);transformer=None;fitted={}
                        for name,selected in dict(families,selected_inner=choice).items():
                            check(experiment_end,root)
                            if selected['family']=='baseline':outputs[name]=outputs['baseline'];continue
                            key=digest(selected)
                            if key not in fitted:
                                if transformer is None:transformer=joblib.load(source/ENCODER/'transformer.joblib')
                                model,audit=search.fit(train,groups,selected,node_seed,transformer,legacy_train)
                                fitted[key]=search.score(model,valid);atomic_json(directory/(name+'_fit.json'),dict(train=train,valid=valid,**audit))
                            outputs[name]=fitted[key]
                        results=[]
                        for name,score in outputs.items():
                            results.append(frame.iloc[valid][['compound_id','structure_id','scaffold','label']].assign(score=score,motif=search.inside[valid],model=name,strategy=strategy,seed=seed,fold=fold))
                        atomic_csv(directory/'predictions.csv.gz',pd.concat(results,ignore_index=True),compression='gzip')
                        mark_complete(directory,['predictions.csv.gz','inner/selection.json','inner/lineage.json','inner/teacher_candidates.csv']);count+=1
                        reports(root);LOG.info('DONE nested %d/30 %.1fs RSS%.0fMiB',count,time.monotonic()-began,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                        search.bank.memo.clear();search.teachers.memo.clear();gc.collect()
                        if args.max_jobs and count>=args.max_jobs:return
        except BudgetExpired as error:timed_out=True;LOG.warning('CV budget reached: %s',error)
        result=reports(root);atomic_json(root/'experiment_status.json',dict(completed_jobs=count,planned_jobs=30,timed_out=timed_out))
        # Select the full-data recipe using training inner CV, never the outer winner.
        search.deadline=deadline-40;search.teachers.deadline=deadline-40
        check(deadline-600,root)
        sources=[Path(config['v2']['baseline_source'])/f'nodes/seed_2055/scaffold/fold_{i}' for i in range(3)]
        choice,_,_=search.tune(sources,frame.scaffold.to_numpy(),2055,root/'full_selection')
        atomic_json(root/'selected.json',dict(selected=choice,outer_results='diagnostic; not used to select deployment hyperparameters'))
        # A partial or losing nested procedure retains the known original export.
        eligible=count>=6 and result is not None and result.loc['selected_inner','delta_AP']>0 and result.loc['selected_inner','delta_hits30']>0
        members=[]
        if choice['family']!='baseline':
            for seed in SEEDS:
                check(deadline-90,root)
                atomic_json(root/'status.json',dict(state='refit',completed_jobs=count,seed=seed,completed_seed_members=len(members),deadline=args.deadline,updated_at=now()))
                old=joblib.load(f'artifacts/pgk2_targeted_3h/refit/seed_{seed}/member.joblib')
                transformer=old.base.legacy.transformer;legacy_train=transformer.transform(search.bank.banks['pharm2d'])
                member,audit=search.fit(np.arange(len(frame)),frame.scaffold.to_numpy(),choice,seed,transformer,legacy_train);members.append(member)
                directory=root/'refit'/f'seed_{seed}';directory.mkdir(parents=True,exist_ok=True)
                atomic_json(directory/'audit.json',audit)
                destination=root/'exports'/f'joint_{len(members)}seeds'
                export(destination,query,JointEnsemble(members.copy(),choice['family']),config,dict(nested_gate_passed=eligible,exploratory=True,created_at=now(),choice=choice))
                # Replace the generic old follow-up write-up with the actual joint architecture.
                (destination/'METHOD.md').write_text('Local candidate; no upload. Retuned group-calibrated Tanimoto teacher plus a jointly fitted offset logistic readout of cached training-only PLS12/QFE12, AtomPair, and optional functional Morgan/physicochemical features. '
                    'Every learned preprocessing and supervised reduction fits the pertinent training subset. Original Marco encoders are unchanged and retain their original C1 residual target. '
                    'Teacher and head/family/scale selection use inner CV only; selected_inner is evaluated on untouched outer folds of this follow-up. '
                    'The same small labeled dataset has been explored previously, so this is not independent confirmation. Mean-logit seed bagging is a fixed deployment choice, not validated directly by individual-seed fold metrics. '
                    'Quantum masking is an architectural diagnostic, not proof of quantum advantage. CSV300 is an audit export, not an authenticated final-template validation.\n')
                marker=json.loads((destination/'complete.json').read_text());mark_complete(destination,list(marker['files']))
                ablation=json.loads((destination/'quantum_ablation.json').read_text())
                if eligible and ablation['maximum_score_change']>1e-8:publish(root,destination)
                atomic_json(root/'latest_candidate.json',dict(directory=str(destination),nested_gate_passed=eligible,seed_members=len(members)))
                LOG.info('CANDIDATE ready %d seeds, deployment gate=%s',len(members),eligible)
                search.teachers.memo.clear();gc.collect()
        atomic_json(root/'status.json',dict(state='complete' if not timed_out else 'partial_cv_complete',completed_jobs=count,total_jobs=30,
            selected=choice,seed_members=len(members),nested_gate_passed=eligible,ready_source=json.loads((root/'ready.json').read_text()),finished_at=now(),
            maximum_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2))


def supervise(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=datetime.fromisoformat(args.deadline).timestamp()
        if deadline<=time.time():raise ValueError('Deadline already passed')
        fallback=root/'exports/original_fallback'
        if not fallback.exists():shutil.copytree('artifacts/pgk2_v2/final',fallback)
        if not (root/'ready.json').exists():publish(root,fallback)
        atomic_json(root/'budget.json',dict(started_at=now(),absolute_deadline=args.deadline,hard_stop=True,final_reserve_minutes=35,
                                           maximum_requested_hours=3,fallback='original proven 8-hit submission'))
        command=[sys.executable,'-m','dreamq.pgk2_retune','worker','--output',str(root),'--deadline',args.deadline]
        process=subprocess.Popen(command,start_new_session=True)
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
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['worker','supervise','report'])
    parser.add_argument('--output',default='artifacts/pgk2_retune_3h');parser.add_argument('--deadline',default='2026-12-09T20:15:31+00:00')
    parser.add_argument('--max-jobs',type=int,default=0,help='Pilot only: finish after this many complete outer jobs')
    args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        if args.command=='worker':worker(args)
        elif args.command=='supervise':supervise(args)
        else:reports(Path(args.output))
    except BudgetExpired as error:
        LOG.warning('Stopped at budget: %s',error);atomic_json(Path(args.output)/'status.json',dict(state='budget_exhausted',reason=str(error),finished_at=now()))
    except Exception as error:
        LOG.exception('Stopped; completed exports retained');root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now()));raise


if __name__=='__main__':main()
