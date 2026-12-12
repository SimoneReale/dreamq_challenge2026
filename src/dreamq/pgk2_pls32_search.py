"""Ten-hour nested multi-view PLS32/QFE search with a single locked supervisor."""
import argparse, fcntl, gc, json, logging, os, pickle, resource, shutil, signal, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from marco.config import load_config
from marco.inputs import input_banks
from dreamq.data import canonicalize
from dreamq.cross_validation import make_splits
from dreamq.night_branches_features import inputs as chemical_inputs
from dreamq.pgk2_v2.inputs import load_data
from dreamq.pgk2_v2.engine import motif
from dreamq.pgk2_v2.reporting import metrics
from dreamq.pgk2_kernel_rescue import diagnostics
from dreamq.pgk2_targeted import validate_population
from dreamq.residual_quantum_kernel.tanimoto import tanimoto_kernel
from dreamq.residual_quantum_kernel.checkpoints import atomic_json, atomic_csv, completed, mark_complete
from dreamq.utils import digest, file_digest, versions
from dreamq.pgk2_pls32_models import Reduction, Map, Predictor, fit_head, teacher_crossfit

LOG=logging.getLogger(__name__)
SEEDS=[3101,3102,3103,3104,3105]
VIEWS=['pharm2d','morgan','atom_pair','masked_atom_pair','torsion','erg','physchem','CHEMELEON','CLAMP','PMATCH','USRCAT']
COMBOS={'pharma_atom': ['pharm2d','atom_pair'], 'pharma_chemeleon':['pharm2d','CHEMELEON'], 'chemistry_mix':['morgan','pharm2d','erg'], 'outside_mix':['masked_atom_pair','erg','physchem']}
PROVIDED={'CHEMELEON':2048,'CLAMP':768,'PMATCH':512,'USRCAT':60}

def now():return datetime.now(timezone.utc).isoformat()
class StopBudget(Exception):pass

def check(deadline,root):
    if time.time()>deadline:raise StopBudget('Phase deadline reached')
    if shutil.disk_usage(root).free<700*1024**2:raise StopBudget('Less than 700MiB free disk')
    avail=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))
    if avail<2*1024**2:raise StopBudget('Less than 2GiB available RAM')

def recipes():
    result=[]
    def add(view,width,mapping,head='lr',mode='direct',**kw):
        r=dict(view=view,width=width,mapping=mapping,head=head,mode=mode,**kw)
        r['name']='__'.join([view,'pls'+str(width),mapping,mode,head]+[f'{k}{v}' for k,v in sorted(kw.items())]);result.append(r)
    for view in VIEWS+list(COMBOS):
        for width in [12,32]:
            for c in [.1,1.]:add(view,width,'linear',C=c)
            add(view,width,'linear',head='rbf',C=1.)
            if view in COMBOS or view in ['pharm2d','physchem','CHEMELEON']:add(view,width,'linear',head='forest')
            if view in COMBOS or view in ['pharm2d','CHEMELEON','CLAMP']:add(view,width,'linear',head='rank')
            for mapping in ['poly','rff','qfe8_l1','qfe8_l2','qfe_blocks8']:add(view,width,mapping,C=.1)
            if view in ['pharm2d','atom_pair','CHEMELEON']:
                add(view,width,'qfe12_l1',C=.1)
                for mapping in ['linear','qfe8_l1','qfe8_l2','qfe_blocks8']:
                    for scale in [.25,.5]:add(view,width,mapping,mode='residual',penalty=.1,scale=scale)
    return result

def provided(path,frame,labeled):
    with open(path,'rb') as f:records=pickle.load(f)
    ids=[r['compoundID'] for r in records]
    if len(set(ids))!=len(ids) or set(ids)!=set(frame.compound_id):raise ValueError('Embedding IDs mismatch')
    lookup=dict(zip(ids,records));xs={k:np.full((len(frame),d),np.nan,dtype=np.float32) for k,d in PROVIDED.items()};bad=[]
    for i,(_,row) in enumerate(frame.iterrows()):
        r=lookup[row.compound_id]
        if labeled and r.get('y')!=row.label:raise ValueError('Embedding label mismatch')
        if canonicalize(r['RDKit_SMILES'])['structure_id']!=row.structure_id:
            if not labeled:raise ValueError('Leaderboard structure mismatch')
            bad.append(i);continue
        for k,d in PROVIDED.items():
            v=np.asarray(r[k],np.float32)
            if v.shape!=(d,) or not np.isfinite(v).all():raise ValueError('Invalid supplied '+k)
            xs[k][i]=v
    return xs,dict(path=str(path),sha256=file_digest(path),conflicts=frame.iloc[bad].compound_id.tolist(),provenance='upstream preprocessing, generator and checkpoint unknown')

class Study:
    def __init__(self,root,deadline,device):
        self.root,self.deadline,self.device=root,deadline,device
        cfg=load_config('configs/pgk2_v2.yaml');cfg['artifact_dir']=str(root);self.cfg=cfg
        tables,_,manifest=load_data(cfg);self.frame=tables['labeled'];self.query=tables['leaderboard'];validate_population(self.frame,cfg['v2']['baseline_source'])
        self.n=len(self.frame);self.y=np.r_[self.frame.label.to_numpy(),np.zeros(len(self.query),int)]
        self.inside=motif(self.frame);self.banks={};self.valid={}
        ptrain,ta=provided('embeddings/embeddings_updated_10092026.pkl',self.frame,True)
        pquery,qa=provided('embeddings_complete.pkl',self.query,False)
        atomic_json(root/'embedding_audit.json',dict(train=ta,query=qa))
        fp,banks,_=input_banks(self.frame,cfg);qfp,qbanks,_=input_banks(self.query,cfg)
        cb,_=chemical_inputs(self.frame,cfg['cache_dir']);cq,_=chemical_inputs(self.query,cfg['cache_dir'])
        train={'morgan':fp,'pharm2d':banks['pharm2d'],**{v:cb[v] for v in VIEWS if v in cb},**ptrain}
        query={'morgan':qfp,'pharm2d':qbanks['pharm2d'],**{v:cq[v] for v in VIEWS if v in cq},**pquery}
        for v in VIEWS:
            a,b=train[v],query[v]
            self.banks[v]=sparse.vstack([a,b],format='csr') if sparse.issparse(a) else np.vstack([a,b])
            self.valid[v]=np.isfinite(self.banks[v]).all(axis=1) if v in PROVIDED else np.ones(self.n+len(self.query),bool)
        # Deterministic kernels are label-free; reuse verified old training Gram matrix.
        cache=Path('artifacts/pgk2_retune_3h/kernels/380d263a854161f8b8168ad3c39fdaaef81bcbf2f12db349761304893b9f6df2_morgan2.npy')
        k=np.load(cache,mmap_mode='r');probe=np.linspace(0,self.n-1,64,dtype=int)
        np.testing.assert_allclose(k[np.ix_(probe,probe)],tanimoto_kernel(fp[probe],fp[probe]),atol=5e-8,rtol=0)
        kt=tanimoto_kernel(qfp,fp);kq=tanimoto_kernel(qfp,qfp)
        self.kernel=np.block([[k,kt.T],[kt,kq]]).astype(np.float32)
        atomic_json(root/'data_manifest.json',dict(data=manifest,training_kernel=str(cache),kernel_sha256=file_digest(cache),n=self.n,views={v:int(x.shape[1]) for v,x in self.banks.items()}))
        self.last_teacher=None
    def group(self,strategy):return np.r_[self.frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy(),self.query['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy()]
    def bank(self,view):
        if view not in COMBOS:return self.banks[view],self.valid[view]
        parts=COMBOS[view]
        # Each coordinate is standardized on training only downstream. PLS sees all views jointly.
        x=sparse.hstack([sparse.csr_matrix(self.banks[v]) for v in parts],format='csr')
        return x,np.logical_and.reduce([self.valid[v] for v in parts])
    def scope(self,tr,va,groups,seed,specs,save_models=False):
        check(self.deadline,self.root);outputs={};models={};audits=[];teacher=None;offset=None
        if any(r['mode']=='residual' for r in specs):
            teacher,offset,ta=teacher_crossfit(self.kernel,self.y,groups,tr,seed)
            base=teacher.score(self.kernel[np.ix_(va,tr)]);outputs['tanimoto_C10']=base;audits.append(dict(teacher=ta))
        group_specs={}
        for r in specs:group_specs.setdefault((r['view'],r['width'],r['mode']),[]).append(r)
        for (view,width,mode),rs in group_specs.items():
            check(self.deadline,self.root);x,available=self.bank(view);mask=available[tr];fit=tr[mask]
            target=self.y[fit].astype(float) if mode=='direct' else self.y[fit]-expit(offset[mask])
            reduction=Reduction(width,seed).fit(x[fit],target);z=reduction.transform(x[fit]);v=reduction.transform(x[va])
            maps={}
            for r in rs:maps.setdefault(r['mapping'],[]).append(r)
            for kind,heads in maps.items():
                check(self.deadline,self.root);mapping=Map(kind,seed,self.device).fit(z);zt=mapping.transform(z);zv=mapping.transform(v)
                fitted={}
                for r in heads:
                    check(self.deadline,self.root)
                    hk=(r['head'],r.get('C'),r.get('penalty'))
                    if hk not in fitted:fitted[hk]=fit_head(zt,self.y[fit],r,offset[mask] if mode=='residual' else None,seed)
                    scaler,head=fitted[hk]
                    if mode=='residual':s=base+r['scale']*head.correction(zv)
                    elif r['head']=='forest':s=head.predict_proba(scaler.transform(zv))[:,1]
                    else:s=head.decision_function(scaler.transform(zv))
                    if not np.isfinite(s).all():raise ValueError('Nonfinite predictions '+r['name'])
                    outputs[r['name']]=s
                    if save_models:models[r['name']]=Predictor(reduction,mapping,scaler,head,r,teacher)
                audits.append(dict(view=view,width=width,actual_components=reduction.actual,mode=mode,map=kind,fit_rows=fit.tolist(),missing_rows=tr[~mask].tolist(),dimensions=zt.shape[1]))
            del x;gc.collect()
        return outputs,models,audits
    def select(self,tr,groups,seed,specs,directory):
        directory.mkdir(parents=True,exist_ok=True)
        splits,info=make_splits(self.y[tr],groups[tr],3,seed);rows=[];audits=[]
        for i,(t,v) in enumerate(splits):
            check(self.deadline,self.root);dest=directory/f'inner_{i}';dest.mkdir(exist_ok=True)
            if completed(dest):
                rows.extend(pd.read_csv(dest/'metrics.csv').to_dict('records'));continue
            active=specs
            if i:
                # Screening occurs strictly within outer training. The untouched outer
                # fold evaluates this entire successive-screening procedure.
                first=pd.DataFrame(rows);first=first[first.fold==0].set_index('model')
                ordered=first.sort_values(['hits@30','AP'],ascending=False).index.tolist()
                lookup={r['name']:r for r in specs};keep=set();seen=set()
                for mode,limit in [('direct',12),('residual',6)]:
                    candidates=[n for n in ordered if n in lookup and lookup[n]['mode']==mode]
                    keep.update(candidates[:limit])
                    quantum=[n for n in candidates if lookup[n]['mapping'].startswith('qfe')]
                    keep.update(quantum[:limit])
                for n in ordered:
                    if n not in lookup:continue
                    r=lookup[n];key=(r['view'],r['mode'])
                    if key not in seen:keep.add(n);seen.add(key)
                keep.update(r['name'] for r in anchors(specs))
                active=[r for r in specs if r['name'] in keep]
                atomic_json(directory/'screening.json',dict(first_inner_only=True,retained=sorted(keep),original=len(specs),remaining=len(active),outer_labels_used=False))
            start=time.monotonic();pred,_,audit=self.scope(tr[t],tr[v],groups,seed+31*i,active)
            local=[]
            for name,score in pred.items():local.append(dict(model=name,fold=i,**metrics(self.y[tr[v]],score,self.inside[tr[v]])))
            atomic_csv(dest/'metrics.csv',pd.DataFrame(local));atomic_json(dest/'audit.json',dict(train=tr[t],valid=tr[v],models=audit))
            # Compact full inner predictions support future audit without recalculating QFE.
            np.savez_compressed(dest/'predictions.npz',rows=tr[v],**pred)
            mark_complete(dest,['metrics.csv','audit.json','predictions.npz']);rows.extend(local)
            LOG.info('INNER %s %d/3 %.1fs candidates=%d',directory,i+1,time.monotonic()-start,len(pred))
        table=pd.DataFrame(rows);counts=table.groupby('model').fold.nunique()
        mean=table.groupby('model')[['hits@30','AP','outside_global_hits@30']].mean()
        mean=mean.loc[counts[counts==len(splits)].index]
        def pick(names):
            # Primary top30 objective, with AP within 0.02 of the strongest candidate in this family.
            sub=mean.loc[[n for n in names if n in mean.index]].copy()
            sub=sub[sub.AP>=sub.AP.max()-.02]
            return sub.sort_values(['hits@30','AP','outside_global_hits@30'],ascending=False).index.tolist()
        direct=pick([r['name'] for r in specs if r['mode']=='direct' and r['mapping'].startswith('qfe')])
        residual=pick([r['name'] for r in specs if r['mode']=='residual' and r['mapping'].startswith('qfe')])
        # At most one model per input view for the direct rank ensemble.
        lookup={r['name']:r for r in specs};diverse=[];seen=set()
        for n in direct:
            view=lookup[n]['view']
            if view not in seen:diverse.append(n);seen.add(view)
            if len(diverse)==3:break
        selection=dict(direct=direct[0],direct_top3=diverse,residual=residual[0],inner_splits=info,
            rule='first inner-fold screen, survivors evaluated on all three inner folds; final candidate components must use QFE; within each mode AP >= best eligible quantum AP - .02, then hits30, AP, outside hits30; direct ensemble max one per view')
        atomic_csv(directory/'candidates.csv',mean.reset_index());atomic_json(directory/'selection.json',selection)
        return selection

def selected_outputs(pred,selection):
    return dict(selected_direct=pred[selection['direct']],selected_direct_top3=np.mean([rankdata(pred[n])/len(pred[n]) for n in selection['direct_top3']],axis=0),selected_residual=pred[selection['residual']])

def anchors(specs):
    return [r for r in specs if r['view']=='pharm2d' and r['mapping'] in ['linear','qfe8_l1','qfe_blocks8'] and ((r['mode']=='direct' and r.get('C')==.1 and r['head']=='lr') or (r['mode']=='residual' and r.get('scale')==.5))]

def export(study,specs,root):
    tr=np.arange(study.n);va=np.arange(study.n,study.n+len(study.query));groups=study.group('scaffold')
    selection=study.select(tr,groups,8101,specs,root/'full_selection')
    required=set([selection['direct'],selection['residual'],*selection['direct_top3']]);wanted=[r for r in specs if r['name'] in required]
    # Ensure a selected teacher-only residual can be calculated.
    if selection['residual']=='tanimoto_C10' and not any(r['mode']=='residual' for r in wanted):wanted.append(next(r for r in specs if r['mode']=='residual'))
    score_members=[]
    for seed in [8101,8102,8103]:
        check(study.deadline,root);pred,models,audit=study.scope(tr,va,groups,seed,wanted,save_models=True)
        directory=root/'candidates'/f'seed_{seed}';directory.mkdir(parents=True,exist_ok=True)
        out=selected_outputs(pred,selection);score_members.append(out)
        for model in models.values():model.cpu()
        joblib.dump(models,directory/'models.joblib',compress=3)
        loaded=joblib.load(directory/'models.joblib')
        for name,model in loaded.items():
            x,_=study.bank(model.recipe['view']);k=study.kernel[np.ix_(va,tr)] if model.teacher is not None else None
            np.testing.assert_allclose(model.predict(x[va],k),pred[name],atol=2e-7,rtol=2e-7)
        # If selected residual is teacher-only preserve it independently for reload.
        if selection['residual']=='tanimoto_C10':joblib.dump(next(m.teacher for m in models.values() if m.teacher is not None),directory/'teacher.joblib',compress=3)
        atomic_json(directory/'audit.json',dict(selection=selection,training=audit));mark_complete(directory,['models.joblib','audit.json']+(['teacher.joblib'] if selection['residual']=='tanimoto_C10' else []))
        for name in out:
            final=root/'candidates'/name;final.mkdir(exist_ok=True)
            score=np.mean([rankdata(m[name])/len(m[name]) for m in score_members],axis=0)
            ranking=pd.DataFrame(dict(CatalogID=study.query.compound_id,Score=score)).sort_values(['Score','CatalogID'],ascending=[False,True])
            ids=ranking.CatalogID.head(30).tolist()
            if len(ids)!=30 or len(set(ids))!=30 or not set(ids)<=set(study.query.compound_id):raise ValueError('Invalid top30 IDs')
            atomic_csv(final/'ranked_all_300.csv',ranking);(final/'submission_top30.txt').write_text('\n'.join(ids)+'\n')
            atomic_json(final/'method.json',dict(selection=selection,members=len(score_members),aggregation='mean within-leaderboard fractional rank across seed models',candidate_only=True,no_upload=True,limitation='same repeatedly explored dataset; no guarantee of ten hits; full-data choice uses internal scaffold folds'))
            mark_complete(final,['ranked_all_300.csv','submission_top30.txt','method.json'])
        LOG.info('REFIT complete seed=%d; local candidates ready members=%d',seed,len(score_members))
        del models,loaded;gc.collect()


def worker(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.worker.lock').open('a') as lock,threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def interrupted(*unused):raise StopBudget('Supervisor stop')
        signal.signal(signal.SIGTERM,interrupted)
        deadline=datetime.fromisoformat(args.deadline).timestamp();cv_end=deadline-90*60
        atomic_json(root/'status.json',dict(state='initializing',completed_jobs=0,total_jobs=30,deadline=args.deadline,updated_at=now()))
        if not torch.cuda.is_available():raise RuntimeError('GPU required; launch using host GPU access')
        torch.set_num_threads(2);specs=recipes();study=Study(root,cv_end,'cuda:0')
        signature=digest(dict(specs=specs,population=study.frame[['compound_id','structure_id','label']].values.tolist(),
            code={p.name:file_digest(p) for p in [Path(__file__),Path(__file__).with_name('pgk2_pls32_models.py')]},versions=versions(),inputs=json.loads((root/'embedding_audit.json').read_text())))
        if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text())['signature']!=signature:raise ValueError('Frozen plan mismatch')
        atomic_json(root/'plan.json',dict(signature=signature,created_at=now(),deadline=args.deadline,cv_stop=datetime.fromtimestamp(cv_end,timezone.utc).isoformat(),refit_reserve_minutes=90,
            candidate_count=len(specs),recipes=specs,outer_seeds=SEEDS,outer_folds=3,inner_folds=3,strategies=['scaffold','stratified'],
            qfe='native QuantumFeatureMap, all 32 coordinates reuploaded on 8 or 12 wires, or four independent 8-wire circuits; not Marco original circuit, no 32-wire statevector',
            preprocessing='train-only median imputation, standardization, SVD96 for >256 columns, PLS12/32 fitted to labels or training OOF Tanimoto residual; mappings trained within each inner training set',
            selection='final candidate components must use QFE; within-mode AP guard .02, then inner hits30 primary; same already explored 39 positives, repeated CV is not independent data',
            screening='first inner fold all recipes; top12 direct, top6 residual, top12 direct quantum, top6 residual quantum, best per view/mode and fixed Pharma anchors continue on remaining two inner folds; outer validation untouched',
            cache='reuse verified Morgan Gram matrix, deterministic molecular banks; checkpoint compact inner predictions, selected outer predictions and model metrics; save models only for final refit',
            resource='single locked worker, GPU exact statevectors max12 wires, two CPU BLAS threads, hard 10h deadline including implementation; min700MiB disk and min2GiB RAM'))
        count=0;timed=False
        try:
            for seed in SEEDS:
                for fold in range(3):
                    for strategy in ['scaffold','stratified']:
                        check(cv_end,root);dest=root/'evaluation'/f'{strategy}_{seed}_{fold}';dest.mkdir(parents=True,exist_ok=True)
                        if completed(dest):count+=1;continue
                        source=Path(f'artifacts/pgk2_confirm_3h/evaluation/{strategy}_{seed}_{fold}')
                        if not completed(source):raise ValueError('Missing reference checkpoint')
                        scope=json.loads((source/'audit.json').read_text());tr=np.asarray(scope['train'],int);va=np.asarray(scope['valid'],int);groups=study.group(strategy)
                        if set(groups[tr])&set(groups[va]):raise ValueError('Group leakage')
                        atomic_json(root/'status.json',dict(state='nested_cv',completed_jobs=count,total_jobs=30,seed=seed,strategy=strategy,fold=fold,deadline=args.deadline,updated_at=now()))
                        start=time.monotonic();selection=study.select(tr,groups,seed+97*fold,specs,dest/'inner')
                        wanted=set([selection['direct'],selection['residual'],*selection['direct_top3'],*[r['name'] for r in anchors(specs)]])
                        pred,_,audit=study.scope(tr,va,groups,seed+97*fold,[r for r in specs if r['name'] in wanted])
                        outputs=selected_outputs(pred,selection);outputs.update({r['name']:pred[r['name']] for r in anchors(specs)})
                        prior=pd.read_csv(source/'predictions.csv.gz',dtype={'compound_id':str});ids=study.frame.iloc[va].compound_id
                        for old,new in [('baseline','baseline'),('c10_erg_30_15','reference')]:outputs[new]=prior[prior.model==old].set_index('compound_id').loc[ids].score.to_numpy()
                        rows=[study.frame.iloc[va][['compound_id','structure_id','scaffold','label']].assign(score=s,motif=study.inside[va],model=n,strategy=strategy,seed=seed,fold=fold) for n,s in outputs.items()]
                        atomic_csv(dest/'predictions.csv.gz',pd.concat(rows,ignore_index=True),compression='gzip')
                        atomic_json(dest/'audit.json',dict(train=tr,valid=va,selection=selection,fits=audit,reference=str(source)))
                        mark_complete(dest,['predictions.csv.gz','audit.json','inner/selection.json','inner/candidates.csv']);count+=1;diagnostics(root)
                        LOG.info('OUTER %d/30 %s seed=%d fold=%d %.1fs selected=%s',count,strategy,seed,fold,time.monotonic()-start,selection['direct'])
                        atomic_json(root/'status.json',dict(state='nested_cv',completed_jobs=count,total_jobs=30,deadline=args.deadline,updated_at=now()))
        except StopBudget as e:timed=True;LOG.warning('CV stopped: %s',e)
        diagnostics(root);study.deadline=deadline-90
        atomic_json(root/'status.json',dict(state='full_selection_refit',completed_jobs=count,total_jobs=30,deadline=args.deadline,updated_at=now()))
        try:export(study,specs,root)
        except StopBudget as e:timed=True;LOG.warning('Refit stopped: %s',e)
        atomic_json(root/'status.json',dict(state='budget_complete' if timed else 'complete',completed_jobs=count,total_jobs=30,finished_at=now(),
            max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,gpu_peak_mib=torch.cuda.max_memory_allocated()/1024**2,candidates=[str(p.parent) for p in (root/'candidates').glob('*/submission_top30.txt')] if (root/'candidates').exists() else []))


def supervise(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=datetime.fromisoformat(args.deadline).timestamp()
        if deadline<=time.time():raise ValueError('Expired budget')
        command=[sys.executable,'-m','dreamq.pgk2_pls32_search','worker','--output',str(root),'--deadline',args.deadline]
        process=subprocess.Popen(command,start_new_session=True)
        atomic_json(root/'process.json',dict(supervisor_pid=os.getpid(),worker_pid=process.pid,deadline=args.deadline,started_at=now()))
        def stop(*unused):
            if process.poll() is None:os.killpg(process.pid,signal.SIGTERM)
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        try:code=process.wait(timeout=max(1,deadline-time.time()-25))
        except subprocess.TimeoutExpired:
            stop()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            atomic_json(root/'status.json',dict(state='hard_deadline_reached',finished_at=now()));return
        if code:
            atomic_json(root/'failure.json',dict(exit_code=code,at=now()));raise SystemExit(code)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['worker','supervise']);p.add_argument('--output',default='artifacts/pgk2_pls32_10h');p.add_argument('--deadline',required=True);a=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:worker(a) if a.command=='worker' else supervise(a)
    except BlockingIOError:
        LOG.error('Another supervisor/worker owns this experiment; refusing duplicate start')
        raise SystemExit(2)
    except Exception as e:
        LOG.exception('Experiment stopped');root=Path(a.output);root.mkdir(parents=True,exist_ok=True);atomic_json(root/'status.json',dict(state='failed',error=repr(e),updated_at=now()));raise

if __name__=='__main__':main()
