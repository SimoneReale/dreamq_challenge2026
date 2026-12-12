"""Exploratory paired CV of PMATCH, USRCAT and CLAMP parallel branches."""
import json, logging, pickle, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from marco.config import load_config
from dreamq.data import canonicalize
from dreamq.pgk2_v2.inputs import load_data
from dreamq.pgk2_v2.engine import motif
from dreamq.pgk2_targeted import now, validate_population
from dreamq.pgk2_chemeleon_models import Teacher, fit_quantum
from dreamq.pgk2_kernel_rescue import diagnostics
from dreamq.residual_quantum_kernel.checkpoints import atomic_json, atomic_csv, mark_complete
from dreamq.utils import file_digest

ROOT=Path('artifacts/pgk2_embedding_branches')
TRAIN=Path('embeddings/embeddings_updated_10092026.pkl')
QUERY=Path('embeddings_complete.pkl')
DIMS={'PMATCH':512,'USRCAT':60,'CLAMP':768}
LOG=logging.getLogger(__name__)

def load(path, frame, labeled):
    with path.open('rb') as f: records=pickle.load(f)
    ids=[r['compoundID'] for r in records]
    if len(set(ids))!=len(ids) or set(ids)!=set(frame.compound_id): raise ValueError(f'ID coverage mismatch {path}')
    by_id=dict(zip(ids,records)); arrays={k:np.full((len(frame),d),np.nan,dtype=np.float32) for k,d in DIMS.items()}; conflicts=[]
    for i,(_,row) in enumerate(frame.iterrows()):
        rec=by_id[row.compound_id]
        if labeled and rec.get('y')!=row.label: raise ValueError('Label mismatch '+row.compound_id)
        if canonicalize(rec['RDKit_SMILES'])['structure_id']!=row.structure_id:
            if not labeled: raise ValueError('Query structure mismatch '+row.compound_id)
            conflicts.append(row.compound_id);continue
        for k,d in DIMS.items():
            v=np.asarray(rec[k],dtype=np.float32)
            if v.shape!=(d,) or not np.isfinite(v).all(): raise ValueError(f'Invalid {k}: {row.compound_id}')
            arrays[k][i]=v
    return arrays,dict(file=str(path),sha256=file_digest(path),dimensions=DIMS,structure_conflicts_excluded_from_fit=conflicts,provenance='checkpoint, generation and upstream fitting unverified')

def fusion(base,branch):
    # Rankings are computed within each held-out screen, not using labels.
    return .8*rankdata(base)/len(base)+.2*rankdata(branch)/len(branch)

def save_predictions(directory,frame,valid,inside,strategy,fold,outputs,audit):
    directory.mkdir(parents=True,exist_ok=True)
    rows=[frame.iloc[valid][['compound_id','structure_id','scaffold','label']].assign(score=score,motif=inside[valid],model=name,strategy=strategy,seed=3101,fold=fold) for name,score in outputs.items()]
    atomic_csv(directory/'predictions.csv.gz',pd.concat(rows,ignore_index=True),compression='gzip')
    atomic_json(directory/'audit.json',audit)
    mark_complete(directory,['predictions.csv.gz','audit.json'])

def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    cfg=load_config('configs/pgk2_v2.yaml');cfg['artifact_dir']=str(ROOT)
    tables,_,manifest=load_data(cfg);frame=tables['labeled'];query=tables['leaderboard'];validate_population(frame,cfg['v2']['baseline_source'])
    train,ta=load(TRAIN,frame,True);_,qa=load(QUERY,query,False)
    atomic_json(ROOT/'embedding_audit.json',dict(train=ta,leaderboard=qa))
    atomic_json(ROOT/'plan.json',dict(models=list(DIMS),splits='seed 3101, 3 scaffold and 3 structure-grouped stratified folds, reused from confirmation',classical='fold-local standardization, balanced linear SVM C=.01, grouped OOF sigmoid calibration',fusion='80% reference rank, 20% branch rank in each held-out screen',quantum='best classical fusion by mean paired AP on the same six folds; SVD where needed, PLS12 and QFE12 residual, exploratory selection; no claim of independent validation',limits='39 positives and nine outside-family positives; data and checkpoint provenance unknown; selected CV is optimistic'))
    y=frame.label.to_numpy();inside=motif(frame);done=0
    for strategy in ['scaffold','stratified']:
        groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy()
        for fold in range(3):
            started=time.monotonic();source=Path(f'artifacts/pgk2_confirm_3h/evaluation/{strategy}_3101_{fold}')
            a=json.loads((source/'audit.json').read_text());tr=np.array(a['train'],int);va=np.array(a['valid'],int)
            if set(groups[tr]) & set(groups[va]):raise ValueError('Group leakage')
            prior=pd.read_csv(source/'predictions.csv.gz',dtype={'compound_id':str});ids=frame.iloc[va].compound_id
            base=prior[prior.model=='baseline'].set_index('compound_id').loc[ids].score.to_numpy()
            ref=prior[prior.model=='c10_erg_30_15'].set_index('compound_id').loc[ids].score.to_numpy()
            out={'baseline':base,'reference':ref};audits={}
            for k in DIMS:
                teacher=Teacher(6101+97*fold).fit(train[k][tr],y[tr],groups[tr],tr)
                score=teacher.score(train[k][va]);out[k.lower()+'_standalone']=score;out[k.lower()+'_parallel20']=fusion(ref,score)
                audits[k]={'calibration':teacher.audit,'missing_train':teacher.missing_train}
            save_predictions(ROOT/'evaluation'/f'{strategy}_3101_{fold}',frame,va,inside,strategy,fold,out,dict(train=tr,valid=va,branches=audits))
            done+=1;atomic_json(ROOT/'status.json',dict(state='classical_cv',completed_jobs=done,total_jobs=12,updated_at=now()))
            LOG.info('Classical %s fold %d complete in %.1fs',strategy,fold,time.monotonic()-started)
    diagnostics(ROOT)
    summary=pd.read_csv(ROOT/'summary.csv'); candidates=summary[summary.model.str.endswith('_parallel20')].groupby('model').AP.mean().sort_values(ascending=False)
    selected=candidates.index[0].split('_')[0].upper()
    atomic_json(ROOT/'selection.json',dict(selected=selected,rule='highest mean AP over six already evaluated folds',exploratory=True,mean_AP=candidates.to_dict(),warning='Selection on evaluation folds is optimistically biased; assess on independent folds'))
    LOG.info('Selected %s for exploratory QFE',selected)
    for strategy in ['scaffold','stratified']:
        groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy()
        for fold in range(3):
            started=time.monotonic();directory=ROOT/'evaluation'/f'{strategy}_3101_{fold}'
            audit=json.loads((directory/'audit.json').read_text());tr=np.array(audit['train'],int);va=np.array(audit['valid'],int)
            device='cuda:0' if torch.cuda.is_available() else 'cpu'
            LOG.info('QFE backend %s',device)
            model,qaudit=fit_quantum(train[selected][tr],y[tr],groups[tr],tr,6101+97*fold,device=device)
            data=pd.read_csv(directory/'predictions.csv.gz');ref=data[data.model=='reference'].score.to_numpy()
            score=model.score(train[selected][va]);out={selected.lower()+'_qfe12_standalone':score,selected.lower()+'_qfe12_parallel20':fusion(ref,score)}
            new=[frame.iloc[va][['compound_id','structure_id','scaffold','label']].assign(score=s,motif=inside[va],model=n,strategy=strategy,seed=3101,fold=fold) for n,s in out.items()]
            atomic_csv(directory/'predictions.csv.gz',pd.concat([data,*new],ignore_index=True),compression='gzip');audit['qfe']=qaudit;atomic_json(directory/'audit.json',audit);mark_complete(directory,['predictions.csv.gz','audit.json'])
            done+=1;atomic_json(ROOT/'status.json',dict(state='qfe_cv',selected=selected,completed_jobs=done,total_jobs=12,updated_at=now()))
            diagnostics(ROOT);LOG.info('QFE %s %s fold %d complete in %.1fs',selected,strategy,fold,time.monotonic()-started)
    atomic_json(ROOT/'status.json',dict(state='complete',selected=selected,completed_jobs=done,total_jobs=12,finished_at=now()))

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        with threadpool_limits(limits=2):run()
    except Exception as error:
        LOG.exception('Experiment failed');ROOT.mkdir(parents=True,exist_ok=True);atomic_json(ROOT/'status.json',dict(state='failed',error=repr(error),updated_at=now()));raise
