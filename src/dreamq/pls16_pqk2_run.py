"""Paired PLS16/QFE residual and two-layer molecular PQK experiment."""
from copy import deepcopy
from pathlib import Path
import argparse, fcntl, json, logging, shutil, time
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from qiskit.quantum_info import SparsePauliOp, Statevector
from dreamq.pqk_two_layer import ROOT,circuit_for,local_exact,features
from dreamq.marco_pqk37_experiment import distances,pqk_search,now,freeze,memory_available_gib
from dreamq.residual_quantum_kernel.checkpoints import atomic_csv,atomic_json,completed,mark_complete
from dreamq.residual_quantum_kernel.splits import groups_for
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.utils import file_digest
from marco.config import load_config
from marco.inputs import input_banks, InputSelector
from marco.main import QuantumFeatureExtractor
from marco.preprocessing import reduced_scores, make_preprocessor, fit_preprocessor
from marco.backends import Corrector
from marco.selection import select_head
from marco.reporting import metrics
from marco.experiments import _dump

LOG=logging.getLogger(__name__)

from dreamq.pls16_transformer import PLS16Transformer


def validate():
    errors=[]
    for smiles,n in [('CCO',4),('CC(=O)Oc1ccccc1C(=O)O',13),('C1CCCCC1',8)]:
        c=circuit_for(smiles,n); state=Statevector.from_instruction(c)
        expected=np.array([state.expectation_value(SparsePauliOp('I'*i+p+'I'*(n-1-i))).real for p in 'XYZ' for i in range(n)])
        errors.append(float(np.max(abs(local_exact(c)-expected))))
    if max(errors)>1e-10: raise ValueError(f'Two-layer simulation failed: {errors}')
    return errors


def summary(root):
    rows=[]
    for path in sorted(root.glob('seed_*/*/fold_*/predictions.csv.gz')):
        if not completed(path.parent): continue
        df=pd.read_csv(path)
        for (seed,strategy,fold,model),g in df.groupby(['seed','strategy','fold','model']):
            rows.append(dict(seed=seed,strategy=strategy,fold=fold,model=model,**metrics(g.label,g.score,[10,30,50,100])))
    if not rows:return 0
    df=pd.DataFrame(rows);atomic_csv(root/'fold_metrics.csv',df)
    columns=['AP','ROC_AUC','PR_AUC','hits@10','hits@30','hits@50','hits@100']
    means=df.groupby(['strategy','model'])[columns].mean().reset_index();atomic_csv(root/'summary.csv',means)
    teacher=df[df.model.eq('teacher')][['seed','strategy','fold',*columns]]
    pair=df.merge(teacher,on=['seed','strategy','fold'],suffixes=('','_teacher'))
    for c in columns:pair['delta_'+c]=pair[c]-pair[c+'_teacher']
    atomic_csv(root/'paired_seed_deltas.csv',pair.groupby(['seed','strategy','model'])[['delta_'+c for c in columns]].mean().reset_index())
    n=len(df[['seed','strategy','fold']].drop_duplicates())
    (root/'REPORT.md').write_text('# PLS16 + PQK37 due layer\n\nFold completati: '+str(n)+'/30. Medie per fold; non leggere i risultati parziali come conclusivi.\n\n'+means.to_markdown(index=False,floatfmt='.6f')+'\n')
    return n


def fit16(tasks,final,X,y,config,seed,directory):
    directory.mkdir(parents=True,exist_ok=True); scores={}
    for quantum,name in [(True,'qfe_pls16_residual'),(False,'pls16_classical_residual')]:
        target=directory/name;target.mkdir(exist_ok=True)
        arrays=[]; final_trans=None
        for i,task in enumerate([*tasks,final]):
            # Partitions are recomputed after an interruption; only the final
            # transformer/head are persisted to keep storage bounded.
            trans=PLS16Transformer(quantum,config['marco'],seed).fit(X[task['train']],y[task['train']],task['cross_fit'].residuals)
            arrays.append((trans.transform(X[task['train']]),trans.transform(X[task['valid']])))
            if i==len(tasks):final_trans=trans
        record,search,inner=select_head(tasks,arrays[:-1],y,'logistic','residual',config['marco'],seed,config['threads'],name)
        offset=clipped_logit(final['cross_fit'].probabilities)
        head=Corrector('logistic',record['params'],seed,config['threads']).fit(arrays[-1][0],y[final['train']],offset)
        scores[name]=expit(clipped_logit(final['valid_probability'])+record['scale']*head.correction(arrays[-1][1]))
        atomic_json(target/'selection.json',record);atomic_csv(target/'search.csv',search)
        atomic_csv(target/'inner.csv.gz',inner,compression='gzip')
        _dump(target/'transformer.joblib',final_trans);_dump(target/'head.joblib',head)
    return scores


def run(config,smoke=False):
    root=Path(config['artifact_dir']);root.mkdir(parents=True,exist_ok=True)
    previous=Path(config['previous_output']); oldplan=json.loads((previous/'plan.json').read_text())
    if not (previous/'verification.json').is_file():raise RuntimeError('Previous run must be verified')
    verification=json.loads((previous/'verification.json').read_text())
    if verification['verified_folds']!=30 or verification['max_replay_error']>1e-10:raise RuntimeError('Previous audit failed')
    # Reuse prior tasks only if every source involved is unchanged.
    for path,sha in oldplan['sources'].items():
        if file_digest(ROOT/path)!=sha:raise ValueError(f'Prior source changed: {path}')
    frame=pd.read_csv(previous/'population.csv')
    if smoke:
        rng=np.random.default_rng(2050);neg=rng.choice(np.flatnonzero(frame.label.to_numpy()==0),201,replace=False)
        frame=frame.iloc[np.sort(np.r_[np.flatnonzero(frame.label.to_numpy()==1),neg])].reset_index(drop=True)
    config['development_run']=smoke
    y=frame.label.to_numpy()
    with (root/'.lock').open('a') as lock,threadpool_limits(limits=config['threads']):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signature=freeze(config,root,frame)
        if memory_available_gib()<6 or shutil.disk_usage(root).free/1024**3<config['minimum_disk_gib']:
            raise RuntimeError('Insufficient free RAM or disk')
        atomic_json(root/'status.json',dict(state='preflight',started_at=now(),signature=signature))
        errors=validate(); atomic_json(root/'preflight.json',dict(errors=errors,qubits=37,layers=2,
            previous_verified=verification,ram_available_gib=memory_available_gib(),disk_gib=shutil.disk_usage(root).free/1024**3))
        atomic_json(root/'status.json',dict(state='features',updated_at=now(),completed_folds=0,total_folds=30))
        z,cache=features(frame,Path(config['cache_dir'])/'pqk37_two_layer')
        atomic_json(root/'feature_cache.json',dict(path=cache,rows=len(z),columns=z.shape[1]))
        d2=distances(z,root); fingerprints,banks,_=input_banks(frame,config)
        for seed in config['marco']['seeds']:
            for strategy in config['cv']['strategies']:
                for fold in range(3):
                    old=previous/f'seed_{seed}'/strategy/f'fold_{fold}'
                    if not completed(old):raise RuntimeError(f'Previous fold incomplete {old}')
                    out=root/f'seed_{seed}'/strategy/f'fold_{fold}';out.mkdir(parents=True,exist_ok=True)
                    if completed(out):continue
                    atomic_json(root/'status.json',dict(state='running',seed=seed,strategy=strategy,fold=fold,updated_at=now(),total_folds=30))
                    tasks=[joblib.load(old/'tasks'/f'inner_{i}'/'task.joblib') for i in range(3)]
                    final=joblib.load(old/'tasks'/'final'/'task.joblib')
                    a,b=final['train'],final['valid'];groups=groups_for(frame,strategy)
                    if set(groups[a])&set(groups[b]):raise RuntimeError('Outer group leakage')
                    base=pd.read_csv(old/'predictions.csv.gz')
                    base=base[base.model.isin(['teacher','best_qfe_residual','classical_pls_residual','pqk37_residual','pqk37_standalone'])]
                    if not all(np.array_equal(np.sort(g.row_index.to_numpy()),np.sort(b)) for _,g in base.groupby('model')):raise RuntimeError('Previous rows do not match')
                    LOG.info('START %s seed=%d fold=%d',strategy,seed,fold)
                    scores=fit16(tasks,final,banks['pharm2d'],y,config,seed+97*fold,out/'pls16')
                    scores.update({name.replace('pqk37_','pqk37_2layer_'):score for name,score in pqk_search(tasks,final,y,d2,config,out/'pqk',seed+97*fold).items()})
                    extra=pd.concat([pd.DataFrame(dict(row_index=b,source_row_index=frame.iloc[b].source_row_index,
                        compound_id=frame.iloc[b].compound_id,structure_id=frame.iloc[b].structure_id,scaffold=frame.iloc[b].scaffold,
                        label=y[b],seed=seed,strategy=strategy,fold=fold,model=name,score=values)) for name,values in scores.items()],ignore_index=True)
                    atomic_csv(out/'predictions.csv.gz',pd.concat([base,extra],ignore_index=True),compression='gzip')
                    atomic_json(out/'audit.json',dict(train=a,valid=b,previous_fold=str(old),previous_marker_sha256=file_digest(old/'complete.json')))
                    mark_complete(out,[str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()])
                    done=summary(root);LOG.info('DONE %d/30',done)
                    if shutil.disk_usage(root).free/1024**3<config['minimum_disk_gib']:
                        raise RuntimeError('Disk floor reached: resume after freeing space')
        done=summary(root);atomic_json(root/'status.json',dict(state='complete',completed_folds=done,total_folds=30,finished_at=now()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/pls16_pqk2.yaml');args=p.parse_args()
    cfg=load_config(args.config);cfg['previous_output']=str((ROOT/cfg['previous_output']).resolve())
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:run(cfg)
    except Exception as e:
        root=Path(cfg['artifact_dir']);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'failure.json',dict(time=now(),error=repr(e)))
        atomic_json(root/'status.json',dict(state='failed',time=now(),error=repr(e)))
        LOG.exception('Stopped; checkpoints retained');raise
if __name__=='__main__':main()
