"""Fixed-recipe paired CLAMP follow-up on previously unused split seeds."""
import json, logging, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from marco.config import load_config
from dreamq.pgk2_v2.inputs import load_data
from dreamq.pgk2_v2.engine import motif
from dreamq.pgk2_targeted import now, validate_population
from dreamq.pgk2_embedding_branches import load, TRAIN, QUERY, fusion
from dreamq.pgk2_chemeleon_models import Teacher, fit_quantum
from dreamq.pgk2_kernel_rescue import diagnostics
from dreamq.residual_quantum_kernel.checkpoints import atomic_json, atomic_csv, mark_complete, completed

ROOT=Path('artifacts/pgk2_clamp_confirm')
SEEDS=(3102,3103,3104,3105)
LOG=logging.getLogger(__name__)

def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    cfg=load_config('configs/pgk2_v2.yaml');cfg['artifact_dir']=str(ROOT)
    tables,_,_=load_data(cfg);frame=tables['labeled'];query=tables['leaderboard'];validate_population(frame,cfg['v2']['baseline_source'])
    arrays,train_audit=load(TRAIN,frame,True);_,query_audit=load(QUERY,query,False);X=arrays['CLAMP']
    atomic_json(ROOT/'embedding_audit.json',dict(train=train_audit,leaderboard=query_audit))
    atomic_json(ROOT/'plan.json',dict(seeds=SEEDS,strategies=['scaffold','stratified'],folds_per_seed=3,
        comparison='fixed reference C10/ErG and 80% reference rank + 20% CLAMP rank; standalone CLAMP also reported',
        classical='balanced linear SVM C=.01 with fold-local scaling and group-OOF calibration',
        quantum='same existing CLAMP PLS12 + QFE12 residual recipe, one layer; comparison to CLAMP teacher is not a matched fully refitted classical residual control',
        seed_policy='CLAMP algorithm seed 6101 + 97*fold, as exploratory run; split seeds vary',
        selection='no tuning or model selection on these folds',
        limitation='split seeds reused from previous C10/ErG confirmation; same repeatedly explored 39 positives, not independent data; upstream embedding provenance unknown',
        backend='CUDA if available else CPU'))
    y=frame.label.to_numpy();inside=motif(frame);done=0;total=len(SEEDS)*2*3
    for seed in SEEDS:
        for strategy in ('scaffold','stratified'):
            groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy()
            for fold in range(3):
                directory=ROOT/'evaluation'/f'{strategy}_{seed}_{fold}'
                if completed(directory): done+=1;continue
                start=time.monotonic();source=Path(f'artifacts/pgk2_confirm_3h/evaluation/{strategy}_{seed}_{fold}')
                if not completed(source):raise ValueError(f'Missing completed reference {source}')
                audit=json.loads((source/'audit.json').read_text());tr=np.asarray(audit['train'],int);va=np.asarray(audit['valid'],int)
                if len(set(tr)&set(va)) or set(groups[tr])&set(groups[va]):raise ValueError('Group leakage')
                prior=pd.read_csv(source/'predictions.csv.gz',dtype={'compound_id':str});ids=frame.iloc[va].compound_id
                ref=prior[prior.model=='c10_erg_30_15'].set_index('compound_id').loc[ids].score.to_numpy()
                base=prior[prior.model=='baseline'].set_index('compound_id').loc[ids].score.to_numpy()
                model_seed=6101+97*fold
                teacher=Teacher(model_seed).fit(X[tr],y[tr],groups[tr],tr);classical=teacher.score(X[va])
                device='cuda:0' if torch.cuda.is_available() else 'cpu'
                atomic_json(ROOT/'status.json',dict(state='cross_validation',completed_jobs=done,total_jobs=total,seed=seed,strategy=strategy,fold=fold,backend=device,updated_at=now()))
                model,qaudit=fit_quantum(X[tr],y[tr],groups[tr],tr,model_seed,device=device);quantum=model.score(X[va])
                outputs={'baseline':base,'reference':ref,'clamp_standalone':classical,'clamp_parallel20':fusion(ref,classical),
                    'clamp_qfe12_standalone':quantum,'clamp_qfe12_parallel20':fusion(ref,quantum)}
                rows=[frame.iloc[va][['compound_id','structure_id','scaffold','label']].assign(score=s,motif=inside[va],model=n,strategy=strategy,seed=seed,fold=fold) for n,s in outputs.items()]
                directory.mkdir(parents=True,exist_ok=True);atomic_csv(directory/'predictions.csv.gz',pd.concat(rows,ignore_index=True),compression='gzip')
                atomic_json(directory/'audit.json',dict(train=tr,valid=va,classical_calibration=teacher.audit,qfe=qaudit,device=device,reference=str(source)))
                mark_complete(directory,['predictions.csv.gz','audit.json']);done+=1
                diagnostics(ROOT)
                atomic_json(ROOT/'status.json',dict(state='cross_validation',completed_jobs=done,total_jobs=total,seed=seed,strategy=strategy,fold=fold,backend=device,updated_at=now()))
                LOG.info('DONE %d/%d %s seed=%s fold=%s %.1fs device=%s',done,total,strategy,seed,fold,time.monotonic()-start,device)
    diagnostics(ROOT);atomic_json(ROOT/'status.json',dict(state='complete',completed_jobs=done,total_jobs=total,finished_at=now()))

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        with threadpool_limits(limits=2):run()
    except Exception as e:
        LOG.exception('Experiment failed');ROOT.mkdir(parents=True,exist_ok=True);atomic_json(ROOT/'status.json',dict(state='failed',error=repr(e),updated_at=now()));raise
