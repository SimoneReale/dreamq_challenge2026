"""Fixed-recipe paired CV for additional collaborator representations."""
import fcntl, json, logging, pickle, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from marco.config import load_config
from dreamq.data import canonicalize
from dreamq.pgk2_v2.inputs import load_data
from dreamq.pgk2_v2.engine import motif
from dreamq.pgk2_targeted import now, validate_population
from dreamq.pgk2_chemeleon_models import Teacher
from dreamq.pgk2_kernel_rescue import diagnostics
from dreamq.residual_quantum_kernel.checkpoints import atomic_json, atomic_csv, mark_complete, completed
from dreamq.utils import file_digest

ROOT=Path('artifacts/pgk2_extra_views');TRAIN=Path('embeddings/embeddings_updated_10092026.pkl');QUERY=Path('embeddings_complete.pkl')
DIMS={'SPECTRAL':64,'ELECTRO':15,'FCFP4':1024};SEEDS=(3101,3102,3103,3104,3105)
LOG=logging.getLogger(__name__)

def load(path,frame,labeled):
    with path.open('rb') as f:records=pickle.load(f)
    ids=[r['compoundID'] for r in records]
    if len(set(ids))!=len(ids) or set(ids)!=set(frame.compound_id):raise ValueError(f'ID mismatch {path}')
    by=dict(zip(ids,records));xs={k:np.full((len(frame),d),np.nan,dtype=np.float32) for k,d in DIMS.items()};conflicts=[]
    for i,(_,row) in enumerate(frame.iterrows()):
        rec=by[row.compound_id]
        if labeled and rec.get('y')!=row.label:raise ValueError('Label mismatch')
        if canonicalize(rec['RDKit_SMILES'])['structure_id']!=row.structure_id:
            if not labeled:raise ValueError('Query structure mismatch')
            conflicts.append(row.compound_id);continue
        for k,d in DIMS.items():
            x=np.asarray(rec[k],dtype=np.float32)
            if x.shape!=(d,) or not np.isfinite(x).all():raise ValueError(f'Invalid {k}: {row.compound_id}')
            xs[k][i]=x
    return xs,dict(path=str(path),sha256=file_digest(path),dimensions=DIMS,structure_conflicts_excluded_from_fit=conflicts,provenance='generator, checkpoint, upstream preprocessing unknown')

def ranked_mix(a,b,w):return (1-w)*rankdata(a)/len(a)+w*rankdata(b)/len(b)

def rbf(X,y,tr,va):
    valid=tr[np.isfinite(X[tr]).all(axis=1)];scaler=StandardScaler().fit(X[valid]);xt=scaler.transform(X[valid]);clean=np.where(np.isfinite(X[va]),X[va],scaler.mean_);xv=scaler.transform(clean)
    model=SVC(C=1.,kernel='rbf',gamma='scale',class_weight='balanced',cache_size=512).fit(xt,y[valid]);return model.decision_function(xv)

def fp_kernel(X):
    clean=np.nan_to_num(X)
    if not np.isin(clean,[0,1]).all():raise ValueError('FCFP4 must be binary')
    inter=clean@clean.T;counts=clean.sum(axis=1);den=counts[:,None]+counts[None,:]-inter
    return np.divide(inter,den,out=np.zeros_like(inter),where=den>0)

def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic_json(ROOT/'status.json',dict(state='initializing',completed_jobs=0,total_jobs=30,updated_at=now()))
        cfg=load_config('configs/pgk2_v2.yaml');cfg['artifact_dir']=str(ROOT);tables,_,_=load_data(cfg)
        frame=tables['labeled'];query=tables['leaderboard'];validate_population(frame,cfg['v2']['baseline_source'])
        x,ta=load(TRAIN,frame,True);_,qa=load(QUERY,query,False)
        atomic_json(ROOT/'embedding_audit.json',dict(train=ta,leaderboard=qa))
        atomic_json(ROOT/'plan.json',dict(seeds=SEEDS,folds=3,strategies=['scaffold','stratified'],reference='pre-existing C10/ErG paired out-of-fold predictions',views=DIMS,
            branches='SPECTRAL and ELECTRO: standardized balanced linear SVC with grouped OOF calibration, plus standardized RBF SVC C=1 gamma=scale; FCFP4: binary Tanimoto precomputed SVC C=1 balanced',
            weights=[.1,.2],fusion='fixed rank weighted fusion using held-out screen ranks',preprocessing='standardizer fit on valid outer training only, source structure-conflicting row excluded from model fitting and mean-imputed at prediction',
            limits='fixed recipes; same dataset 39 positives and 9 outside-family, repeated reuse; no independent prospective validation; upstream embedding provenance unknown; selected models require independent confirmation',query='all 300 molecule IDs and structures checked, no candidate exported or submitted'))
        atomic_json(ROOT/'status.json',dict(state='building_kernel',completed_jobs=0,total_jobs=30,updated_at=now()))
        kernel=fp_kernel(x['FCFP4']);y=frame.label.to_numpy();inside=motif(frame);done=0
        for seed in SEEDS:
            for strategy in ('scaffold','stratified'):
                groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy()
                for fold in range(3):
                    dest=ROOT/'evaluation'/f'{strategy}_{seed}_{fold}'
                    if completed(dest):done+=1;continue
                    t=time.monotonic();source=Path(f'artifacts/pgk2_confirm_3h/evaluation/{strategy}_{seed}_{fold}')
                    if not completed(source):raise ValueError(f'Incomplete reference: {source}')
                    audit=json.loads((source/'audit.json').read_text());tr=np.asarray(audit['train'],int);va=np.asarray(audit['valid'],int)
                    if set(groups[tr])&set(groups[va]):raise ValueError('group leakage')
                    p=pd.read_csv(source/'predictions.csv.gz',dtype={'compound_id':str});ids=frame.iloc[va].compound_id
                    ref=p[p.model=='c10_erg_30_15'].set_index('compound_id').loc[ids].score.to_numpy();base=p[p.model=='baseline'].set_index('compound_id').loc[ids].score.to_numpy()
                    outputs={'reference':ref,'baseline':base}; branch={}; audits={}
                    for k in ('SPECTRAL','ELECTRO'):
                        model=Teacher(6101+97*fold).fit(x[k][tr],y[tr],groups[tr],tr)
                        branch[k.lower()+'_linear']=model.score(x[k][va]);audits[k]=dict(calibration=model.audit,missing=model.missing_train)
                        branch[k.lower()+'_rbf']=rbf(x[k],y,tr,va)
                    valid=tr[np.isfinite(x['FCFP4'][tr]).all(axis=1)];svc=SVC(C=1.,kernel='precomputed',class_weight='balanced',cache_size=512).fit(kernel[np.ix_(valid,valid)],y[valid])
                    kv=kernel[np.ix_(va,valid)].copy();missing=~np.isfinite(x['FCFP4'][va]).all(axis=1)
                    if missing.any():kv[missing]=kernel[np.ix_(valid,valid)].mean(axis=0)
                    branch['fcfp4_tanimoto']=svc.decision_function(kv)
                    for name,score in branch.items():
                        outputs[name+'_standalone']=score
                        for w in (.1,.2):outputs[name+f'_parallel{int(w*100)}']=ranked_mix(ref,score,w)
                    dest.mkdir(parents=True,exist_ok=True)
                    rows=[frame.iloc[va][['compound_id','structure_id','scaffold','label']].assign(score=s,motif=inside[va],model=n,strategy=strategy,seed=seed,fold=fold) for n,s in outputs.items()]
                    atomic_csv(dest/'predictions.csv.gz',pd.concat(rows,ignore_index=True),compression='gzip')
                    atomic_json(dest/'audit.json',dict(train=tr,valid=va,linear=audits,missing_fcfp_valid=int(missing.sum()),reference=str(source)))
                    mark_complete(dest,['predictions.csv.gz','audit.json']);done+=1
                    diagnostics(ROOT);atomic_json(ROOT/'status.json',dict(state='cross_validation',completed_jobs=done,total_jobs=30,seed=seed,strategy=strategy,fold=fold,updated_at=now()))
                    LOG.info('DONE %d/30 %s seed=%s fold=%s %.1fs',done,strategy,seed,fold,time.monotonic()-t)
        diagnostics(ROOT);atomic_json(ROOT/'status.json',dict(state='complete',completed_jobs=done,total_jobs=30,finished_at=now()))

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        with threadpool_limits(limits=2):run()
    except Exception as e:
        LOG.exception('Stopped');ROOT.mkdir(parents=True,exist_ok=True);atomic_json(ROOT/'status.json',dict(state='failed',error=repr(e),updated_at=now()));raise
