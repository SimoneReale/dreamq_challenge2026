"""Nested multi-view stacking with independently measured quantum residuals.

The complete stack is refitted in every reference split. No globally generated
OOF matrix is sliced to train an inner stack or its residual target.
"""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import fcntl
import gc
import json
import logging
import math
import os
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from dreamq.utils import read_config, digest, file_digest, versions, seed_all
from dreamq.residual_quantum_kernel.checkpoints import atomic_json, atomic_csv, mark_complete, completed
from dreamq.residual_quantum_kernel.data import load_labeled
from dreamq.residual_quantum_kernel.descriptors import molecular_inputs
from dreamq.residual_quantum_kernel.run_experiment import development_subset
from dreamq.residual_quantum_kernel.splits import make_splits, fold_assignments, groups_for
from dreamq.residual_quantum_kernel.teacher import Teacher, clipped_logit
from .performance_models import ClassicalPredictor
from .performance_stacking import OOFStacker
from .performance_quantum import ResidualKernelBank
from .validation import ranking_metrics

LOG = logging.getLogger(__name__)
ENSEMBLES = ('ensemble_stack', 'ensemble_equal', 'ensemble_teacher_blend')
SELECTORS = ('classical_ap', 'classical_hits', 'hybrid_ap', 'hybrid_hits', 'quantum_guarded')


def timestamp():
    return datetime.now(ZoneInfo('Europe/Zagreb')).isoformat(timespec='seconds')


def load_config(path, profile='full', output=None):
    c=read_config(path); p=c['performance_v5']; p['profile']=profile
    if profile not in ('full','real-smoke'): raise ValueError('Unknown v5 profile')
    if profile=='real-smoke':
        p.update(seeds=p['seeds'][:1],max_samples=600,teacher_calibration_folds=2)
        c['cv'].update(folds=2,inner_folds=2)
        for e in p['experts']:
            if e['kind'] in ('extra_trees','lightgbm','xgboost'):
                e.setdefault('options',{})['n_estimators']=20
        for b in p['banks'].values(): b.update(kernel_landmarks=12,C_candidates=[1.])
    if output: c['artifact_dir']=str(Path(output).resolve())
    elif profile!='full': c['artifact_dir']+='_'+profile.replace('-','_')
    validate(c)
    return c


def validate(c):
    p=c['performance_v5']; specs=p['experts']
    if not p['seeds'] or len(set(p['seeds']))!=len(p['seeds']) or any(not isinstance(x,int) or x<0 for x in p['seeds']): raise ValueError('Distinct nonnegative seeds required')
    if not specs or specs[0]['name']!='teacher' or specs[0]['kind']!='teacher': raise ValueError('Teacher must be the first expert')
    if len({e['name'] for e in specs})!=len(specs): raise ValueError('Duplicate expert names')
    if set(c['cv']['strategies'])-{'stratified','scaffold'}: raise ValueError('Unknown grouped strategy')
    for n in (c['cv']['folds'],c['cv']['inner_folds'],p['stack_folds'],p['residual_reference_folds'],p['teacher_calibration_folds']):
        if not isinstance(n,int) or n<2: raise ValueError('At least two folds at every level required')
    if not p['gates'] or 0 not in p['gates'] or any(not math.isfinite(g) or not 0<=g<=1 for g in p['gates']): raise ValueError('Residual gates must include zero and lie in [0,1]')
    if not math.isfinite(p['max_hours']) or p['max_hours']<=0 or not math.isfinite(p['minimum_free_gb']) or p['minimum_free_gb']<0: raise ValueError('Invalid resource budget')
    if not math.isfinite(p['stack_shrinkage']) or p['stack_shrinkage']<0: raise ValueError('Invalid stack shrinkage')
    if any(k not in p['top_k'] for k in (10,100)): raise ValueError('Selection requires hits@10 and hits@100')
    r=p['selection']
    if not 0<r['positive_fold_fraction']<=1 or any(not math.isfinite(r[k]) or r[k]<0 for k in ('minimum_delta_AP','max_hits10_drop','max_hits100_drop')): raise ValueError('Invalid selection thresholds')
    for name,b in p['banks'].items():
        if not name.isidentifier() or not b['kinds'] or len(set(b['kinds']))!=len(b['kinds']): raise ValueError('Invalid residual bank')
        if b['kernel_landmarks']<2 or not b['C_candidates'] or any(not math.isfinite(v) or v<=0 for v in b['C_candidates']): raise ValueError('Invalid residual budget')


def load_views(c):
    from rdkit import Chem
    from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
    from dreamq.embedding_data import load_embeddings, require_coverage
    p=c['performance_v5']; full=load_labeled(c)
    frame=development_subset(full,p['max_samples'],p['seeds'][0])
    fp,compact=molecular_inputs(frame,c)
    mols=[Chem.MolFromSmiles(s) for s in frame.canonical_smiles]
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=3,fpSize=c['features']['morgan_bits'])
    m3=sparse.csr_matrix(np.log1p(np.stack([gen.GetCountFingerprintAsNumPy(m) for m in mols])).astype(np.float32))
    maccs=np.asarray([list(MACCSkeys.GenMACCSKeys(m)) for m in mols],dtype=np.float32)
    def desc(m):
        row=[]
        for _,f in Descriptors.descList:
            try: value=float(f(m))
            except (ValueError,RuntimeError,OverflowError,ZeroDivisionError): value=np.nan
            row.append(value if np.isfinite(value) else np.nan)
        return row
    LOG.info('Computing %d local RDKit descriptors for %d molecules',len(Descriptors.descList),len(frame))
    rdkit=np.asarray([desc(m) for m in mols],dtype=np.float32)
    source=Path(p['embedding']['input'])
    if not source.is_absolute(): source=Path(c['data_dir']).parent/source
    table=load_embeddings(source,full,trusted_sha256=p['embedding']['trusted_sha256'])
    aligned=table.align(frame.compound_id.astype(str).to_numpy());require_coverage(aligned,['CLAMP'])
    clamp=np.asarray(aligned['CLAMP'],dtype=np.float32)
    views={'morgan':fp,'morgan3':m3,'clamp':clamp,'maccs':maccs,'rdkit':rdkit,
           'fusion':np.concatenate([clamp,rdkit,maccs],axis=1)}
    info={'rows':len(frame),'positives':int(frame.label.sum()),'dimensions':{k:v.shape[1] for k,v in views.items()},
          'rdkit_descriptors':[n for n,_ in Descriptors.descList],'external_provenance':'CLAMP trusted source hash checked; upstream pretraining not independently established'}
    return frame,views,info


def subset(views,indices):
    return {k:v[indices] for k,v in views.items()}


class ExpertSet:
    def __init__(self,specs,models,stacker):
        self.specs,self.models,self.stacker=specs,models,stacker

    def score(self,views):
        columns=[]
        for spec,model in zip(self.specs,self.models):
            x=views[spec['view']]
            columns.append(clipped_logit(model.predict_proba(x)) if spec['kind']=='teacher' else model.score(x))
        matrix=np.column_stack(columns)
        result={e['name']:matrix[:,i] for i,e in enumerate(self.specs)}
        result.update(ensemble_stack=self.stacker.score(matrix),ensemble_equal=self.stacker.equal_score(matrix),
                      ensemble_teacher_blend=self.stacker.teacher_blend_score(matrix))
        return result


def fit_experts(views,y,groups,rows,p,seed):
    models=[]
    for spec in p['experts']:
        if spec['kind']=='teacher':
            model=Teacher(1.,p['teacher_calibration_folds'],seed,'sigmoid',1000.).fit(views[spec['view']],y,groups,rows)
        else:
            model=ClassicalPredictor(spec['kind'],seed=seed,**spec.get('options',{})).fit(views[spec['view']],y)
        models.append(model)
    return ExpertSet(p['experts'],models,None)


def raw_matrix(bundle,views):
    columns=[]
    for spec,model in zip(bundle.specs,bundle.models):
        x=views[spec['view']]
        columns.append(clipped_logit(model.predict_proba(x)) if spec['kind']=='teacher' else model.score(x))
    matrix=np.column_stack(columns)
    if not np.isfinite(matrix).all(): raise ValueError('Nonfinite expert predictions')
    return matrix


def fit_ensemble(views,y,groups,rows,p,seed):
    """Base OOF is created wholly within rows; meta-head sees only base OOF."""
    tasks,info=make_splits(y,groups,p['stack_folds'],seed)
    matrix=np.full((len(y),len(p['experts'])),np.nan); audit=[]
    for number,(a,b) in enumerate(tasks):
        fitted=fit_experts(subset(views,a),y[a],groups[a],rows[a],p,seed+101*(number+1))
        matrix[b]=raw_matrix(fitted,subset(views,b))
        audit.append({'train':rows[a],'valid':rows[b]})
        del fitted
    stacker=OOFStacker(teacher_index=0,shrinkage=p['stack_shrinkage']).fit(matrix,y)
    fitted=fit_experts(views,y,groups,rows,p,seed)
    fitted.stacker=stacker
    return fitted,{'train_rows':rows,'base_OOF':audit,'split_info':info,'stack':stacker.audit}


def honest_ensemble_reference(views,y,groups,rows,p,seed):
    """OOF of the complete stack, including its calibration and weight fitting."""
    tasks,info=make_splits(y,groups,p['residual_reference_folds'],seed+15401)
    result=np.full(len(y),np.nan);audit=[]
    for number,(a,b) in enumerate(tasks):
        fitted,record=fit_ensemble(subset(views,a),y[a],groups[a],rows[a],p,seed+2039*(number+1))
        result[b]=fitted.score(subset(views,b))['ensemble_stack']
        audit.append({'train':rows[a],'valid':rows[b],'ensemble':record})
        del fitted
    if not np.isfinite(result).all(): raise ValueError('Incomplete ensemble OOF reference')
    return result,{'rows':rows,'split_info':info,'reference_folds':audit}


def bank_fit(views,y,offset,p,seed):
    banks={}
    for name,spec in p['banks'].items():
        banks[name]=ResidualKernelBank().fit(views[spec['view']],y,offset,seed,deepcopy(spec))
    return banks


def bank_scores(banks,views,p):
    result={}; metadata={}
    for name,bank in banks.items():
        for key,delta in bank.corrections(views[p['banks'][name]['view']]).items():
            full=f'{name}::{key}';result[full]=delta;metadata[full]={'bank':name,**bank.candidates[key]}
    return result,metadata


def metric_details(tasks,y,scores,ids,top_k):
    values=[ranking_metrics(y[b],scores[b],ids[b],top_k) for _,b in tasks]
    return {'AP':float(np.mean([v['AP'] for v in values])),
            **{f'hits@{k}':float(np.mean([v[f'hits@{k}'] for v in values])) for k in top_k},
            'fold_AP':[v['AP'] for v in values]}


def choose_residual(tasks,y,ids,offset,by_candidate,metadata,kind,p):
    base=metric_details(tasks,y,offset,ids,p['top_k']);r=p['selection'];history=[]
    for key,delta in by_candidate.items():
        if metadata[key]['kind']!=kind: continue
        for gate in p['gates']:
            # Only one exact-zero candidate; avoid duplicate degrees of freedom.
            if metadata[key]['C']==0 and gate!=0:continue
            if metadata[key]['C']!=0 and gate==0:continue
            scores=offset+gate*delta;v=metric_details(tasks,y,scores,ids,p['top_k'])
            positive=sum(a>b+1e-12 for a,b in zip(v['fold_AP'],base['fold_AP']))
            active=gate>0 and metadata[key]['C']>0
            eligible=(not active or (v['AP']>=base['AP']+r['minimum_delta_AP'] and
                       positive>=math.ceil(len(tasks)*r['positive_fold_fraction']-1e-12) and
                       v['hits@10']>=base['hits@10']-r['max_hits10_drop'] and
                       v['hits@100']>=base['hits@100']-r['max_hits100_drop']))
            history.append({'candidate':key,'gate':gate,'eligible':eligible,'positive_folds':positive,
                            **metadata[key],**v})
    available=[h for h in history if h['eligible']]
    if not available: raise ValueError('Residual family has no zero fallback')
    best=max(available,key=lambda h:(h['AP'],h['hits@100'],-h['gate'],-h['C']))
    return best,history


def choose_output(names,metrics,reference,objective,p):
    base=metrics[reference];r=p['selection']
    eligible=[]
    for name in names:
        v=metrics[name]
        if name==reference or (v['AP']>=base['AP']-(0.01 if objective=='hits' else 0.) and
          v['hits@10']>=base['hits@10']-r['max_hits10_drop']):eligible.append(name)
    if objective=='hits':return max(eligible,key=lambda n:(metrics[n]['hits@100'],metrics[n]['AP'],-names.index(n)))
    return max(eligible,key=lambda n:(metrics[n]['AP'],metrics[n]['hits@100'],-names.index(n)))


class PerformanceBundle:
    def __init__(self,ensemble,banks,selections,choices,p):
        self.ensemble,self.banks,self.selections,self.choices,self.p=ensemble,banks,selections,choices,p

    def score(self,views):
        output=self.ensemble.score(views);offset=output['ensemble_stack']
        deltas,_=bank_scores(self.banks,views,self.p)
        for name,choice in self.selections.items(): output[name]=offset+choice['gate']*deltas[choice['candidate']]
        for name,choice in self.choices.items(): output[name]=output[choice].copy()
        return output


def train_fold(views,y,groups,rows,ids,c,seed,directory=None):
    p=c['performance_v5'];tasks,info=make_splits(y,groups,c['cv']['inner_folds'],seed,c['cv']['split_attempts'])
    outputs={};corrections={};metadata=None;inner_records=[]
    for number,(a,b) in enumerate(tasks):
        LOG.info('V5 inner %d/%d train=%d valid=%d positives=%d',number+1,len(tasks),len(a),len(b),y[a].sum())
        stage=None if directory is None else directory/'selection_cache'/f'inner_{number}'
        if stage is not None and completed(stage):
            packet=joblib.load(stage/'predictions.joblib');LOG.info('Reusing checked inner checkpoint %d',number)
        else:
            train=subset(views,a);query=subset(views,b);s=seed+107*(number+1)
            fitted,ens_audit=fit_ensemble(train,y[a],groups[a],rows[a],p,s)
            scores=fitted.score(query)
            reference,reference_audit=honest_ensemble_reference(train,y[a],groups[a],rows[a],p,s)
            banks=bank_fit(train,y[a],reference,p,s)
            deltas,meta=bank_scores(banks,query,p)
            packet={'scores':scores,'deltas':deltas,'metadata':meta,
                    'audit':{'train':rows[a],'valid':rows[b],'ensemble':ens_audit,
                             'residual_reference':reference_audit,'banks':{n:{**k.audit,'landmark_rows':rows[a][k.indices]} for n,k in banks.items()}}}
            if stage is not None:
                stage.mkdir(parents=True,exist_ok=True);joblib.dump(packet,stage/'predictions.joblib',compress=3)
                mark_complete(stage,['predictions.joblib'])
            del fitted,banks;gc.collect()
        metadata=packet['metadata']
        for name,scores in packet['scores'].items():outputs.setdefault(name,np.full(len(y),np.nan))[b]=scores
        for name,scores in packet['deltas'].items():corrections.setdefault(name,np.full(len(y),np.nan))[b]=scores
        inner_records.append(packet['audit'])
    if not all(np.isfinite(v).all() for v in [*outputs.values(),*corrections.values()]):raise ValueError('Incomplete inner OOF scores')
    # These stack offsets are honest OOF of the entire ensemble (not meta-in-sample).
    offset=outputs['ensemble_stack'];selections={};selection_audit={};activity={}
    for bank,spec in p['banks'].items():
        for kind in spec['kinds']:
            candidates={k:v for k,v in corrections.items() if metadata[k]['bank']==bank}
            best,history=choose_residual(tasks,y,ids,offset,candidates,metadata,kind,p)
            name=f'stack__{bank}__{kind}';selections[name]=best
            outputs[name]=offset+best['gate']*corrections[best['candidate']]
            activity[name]=bool(best.get('active_quantum',False) and best['gate']>0 and best['C']>0)
            selection_audit[name]={'selected':best,'candidates':history}
    metrics={n:metric_details(tasks,y,s,ids,p['top_k']) for n,s in outputs.items()}
    raw_classical=[e['name'] for e in p['experts']]+list(ENSEMBLES)
    classical=raw_classical+[n for n in selections if 'zz' not in n.split('__')[2]]
    all_names=list(outputs)
    choices={'classical_ap':choose_output(classical,metrics,'teacher','ap',p),
             'classical_hits':choose_output(classical,metrics,'teacher','hits',p),
             'hybrid_ap':choose_output(all_names,metrics,'teacher','ap',p),
             'hybrid_hits':choose_output(all_names,metrics,'teacher','hits',p)}
    quantum=['ensemble_stack']+[n for n in selections if activity[n]]
    choices['quantum_guarded']=choose_output(quantum,metrics,'ensemble_stack','ap',p)
    fitted,ens_audit=fit_ensemble(views,y,groups,rows,p,seed)
    banks=bank_fit(views,y,offset,p,seed)
    # Verify final nonzero head actually contributes; a nominal family is insufficient.
    _,final_metadata=bank_scores(banks,{k:v[:min(3,v.shape[0])] for k,v in views.items()},p)
    for name,choice in selections.items():
        activity[name]=bool(final_metadata[choice['candidate']].get('active_quantum',False) and choice['gate']>0 and choice['C']>0)
    for name,chosen in choices.items(): activity[name]=activity.get(chosen,False)
    bundle=PerformanceBundle(fitted,banks,selections,choices,p)
    audit={'train_rows':rows,'inner_split_info':info,'inner_folds':inner_records,'final_ensemble':ens_audit,
           'residual_offset':'OOF of complete ensemble trained only within each selection training partition',
           'final_residual_reference_rows':rows,'selections':selection_audit,'choices':choices,
           'inner_metrics':metrics,'active_quantum':activity,'final_banks':{n:{**b.audit,'landmark_rows':rows[b.indices]} for n,b in banks.items()}}
    return bundle,audit,outputs


def source_hashes():
    package=Path(__file__).parents[1]
    return {str(p.relative_to(package)):file_digest(p) for p in sorted(package.rglob('*.py'))}


def freeze(root,c):
    p=c['performance_v5'];embedding=Path(p['embedding']['input'])
    if not embedding.is_absolute():embedding=Path(c['data_dir']).parent/embedding
    if file_digest(embedding)!=p['embedding']['trusted_sha256']:raise ValueError('Embedding source hash mismatch')
    value={'config':c,'sources':source_hashes(),'versions':versions(),
           'labeled_sha256':file_digest(Path(c['data_dir'])/c['data']['labeled']['file']),
           'embedding_sha256':file_digest(embedding)}
    signature=digest(value)
    if (root/'plan.json').exists():
        if json.loads((root/'plan.json').read_text())['signature']!=signature:raise ValueError('Source/config/data/version changed: use a new output directory')
    else:atomic_json(root/'plan.json',{'signature':signature,'created_at':timestamp(),**value})
    return signature,value['sources']


def preflight(root,c,frame):
    p=c['performance_v5'];y=frame.label.to_numpy();records=[]
    for seed in p['seeds']:
        for strategy in c['cv']['strategies']:
            current={**c,'seed':seed};assign,_,_=fold_assignments(frame,strategy,current,root/f'seed_{seed}'/'folds')
            groups=groups_for(frame,strategy)
            def check_ensemble(indices,s):
                tasks,_=make_splits(y[indices],groups[indices],p['stack_folds'],s)
                for number,(a,_) in enumerate(tasks):
                    make_splits(y[indices[a]],groups[indices[a]],p['teacher_calibration_folds'],s+101*(number+1))
                make_splits(y[indices],groups[indices],p['teacher_calibration_folds'],s)
            for fold,part in assign.groupby('fold'):
                test=part.row_index.to_numpy();train=np.setdiff1d(np.arange(len(frame)),test);s=seed+97*int(fold)
                inner,_=make_splits(y[train],groups[train],c['cv']['inner_folds'],s,c['cv']['split_attempts'])
                check_ensemble(train,s)
                for number,(a,_) in enumerate(inner):
                    ii=train[a];ss=s+107*(number+1);check_ensemble(ii,ss)
                    refs,_=make_splits(y[ii],groups[ii],p['residual_reference_folds'],ss+15401)
                    for j,(aa,_) in enumerate(refs):check_ensemble(ii[aa],ss+2039*(j+1))
                records.append({'seed':seed,'strategy':strategy,'fold':int(fold),'train':len(train),'test':len(test)})
            LOG.info('PREFLIGHT v5 seed=%d strategy=%s ready',seed,strategy)
    atomic_json(root/'preflight.json',{'status':'ready','folds':records,'planned_folds':len(records)})
    return records


def paired_references(name):
    refs=['teacher','ensemble_stack']
    if '__zz_030' in name:refs += [name.replace('__zz_030','__local_030'),name.replace('__zz_030','__amplitude')]
    if '__projected_zz_030' in name: refs += [name.replace('__projected_zz_030','__projected_local_030'),name.replace('__projected_zz_030','__projected_amplitude')]
    if '__reupload_zz' in name: refs += [name.replace('__reupload_zz','__reupload_product'),name.replace('__reupload_zz','__rbf')]
    if name in ('hybrid_ap','hybrid_hits'):refs += [name.replace('hybrid_','classical_')]
    if name=='quantum_guarded':refs+=['classical_ap']
    return list(dict.fromkeys(refs))


def summarize(root,c):
    tables=[];acts=[]
    for p in sorted(root.glob('seed_*/*/fold_*/complete.json')):
        d=p.parent;tables.append(pd.read_csv(d/'metrics.csv'))
        a=json.loads((d/'selection_summary.json').read_text());acts.extend(a['activity'])
    if not tables:return
    f=pd.concat(tables,ignore_index=True);atomic_csv(root/'fold_metrics.csv',f)
    means=f.groupby(['strategy','model'],as_index=False).agg(AP=('AP','mean'),**{f'hits@{k}':(f'hits@{k}','mean') for k in c['performance_v5']['top_k']},seeds=('seed','nunique'),completed_folds=('fold','size'))
    atomic_csv(root/'model_means.csv',means);atomic_csv(root/'quantum_activity.csv',pd.DataFrame(acts))
    contrasts=[]
    keys=['seed','strategy','fold']
    for name,g in f.groupby('model'):
        for ref in paired_references(name):
            if name==ref:continue
            j=g.merge(f[f.model==ref],on=keys,suffixes=('','_ref'))
            for _,row in j.iterrows():
                contrasts.append({**{k:row[k] for k in keys},'model':name,'reference':ref,
                                  **{'delta_'+metric:row[metric]-row[metric+'_ref'] for metric in ['AP','hits@10','hits@100']}})
    d=pd.DataFrame(contrasts);atomic_csv(root/'matched_contrasts.csv',d)
    seed=d.groupby(['strategy','model','reference','seed'],as_index=False)[['delta_AP','delta_hits@10','delta_hits@100']].mean()
    atomic_csv(root/'paired_seed_deltas.csv',seed)
    q=seed.groupby(['strategy','model','reference'],as_index=False).agg(delta_AP=('delta_AP','mean'),delta_hits100=('delta_hits@100','mean'),positive_seeds=('delta_AP',lambda x:int((x>0).sum())),seeds=('seed','nunique'))
    atomic_csv(root/'paired_summary.csv',q)
    # Predeclared descriptive screen, never a significance or speedup claim.
    expected=pd.DataFrame(json.loads((root/'preflight.json').read_text())['folds']).groupby('strategy').size()
    activity=pd.DataFrame(acts).groupby(['strategy','model'],as_index=False).agg(active_quantum_folds=('active_quantum','sum'),completed_folds=('fold','size'))
    quantum_names=[n for n in f.model.unique() if '__zz_030' in n or '__projected_zz_030' in n or '__reupload_zz' in n or n in ('hybrid_ap','hybrid_hits','quantum_guarded')]
    evidence=q[q.model.isin(quantum_names)].merge(activity,on=['strategy','model'])
    evidence['expected_folds']=evidence.strategy.map(expected)
    evidence['descriptive_screen_pass']=((evidence.completed_folds==evidence.expected_folds)&(evidence.seeds>=5)&(evidence.positive_seeds>=4)&(evidence.delta_AP>=.002)&(evidence.delta_hits100>=0)&(evidence.active_quantum_folds>0))
    atomic_csv(root/'quantum_evidence.csv',evidence)
    evidence_lines=['# V5: contributo quantum accoppiato','',
      'Schermo descrittivo: copertura completa, almeno cinque seed, AP positiva in almeno quattro seed, delta AP >= 0.002, delta hit@100 >= 0 e componente ZZ effettivamente attiva.',
      'Non è un test di significatività; seed correlati, confronti multipli e dati già esplorati. Nessuna prova di vantaggio computazionale.',
      'Ogni metodo deve superare tutti i propri controlli. Un solo confronto positivo non basta. Gli ibridi devono superare il selettore classico corrispondente.','',
      '| Split | Metodo | Controlli passati | Totale | Tutti passati |','|---|---|---:|---:|---|']
    for (strategy,name),g in evidence.groupby(['strategy','model']):
        evidence_lines.append(f'| {strategy} | {name} | {int(g.descriptive_screen_pass.sum())} | {len(g)} | {bool(g.descriptive_screen_pass.all())} |')
    (root/'QUANTUM_EVIDENCE.md').write_text('\n'.join(evidence_lines)+'\n')
    lines=['# Esperimenti v5: ensemble multivista e residui quantum','',f'Aggiornato: {timestamp()}',f'Fold esterni conclusi: {len(f[keys].drop_duplicates())}.','',
           'Metriche entro fold. I seed ricampionano le stesse molecole; non costituiscono conferma indipendente.',
           'Le varianti quantum devono superare teacher, ensemble forte e controlli locali/prodotto a parità di selezione.',
           'Simulazione classica esatta; nessuna prova di vantaggio computazionale quantistico.','',
           '| Split | Modello | AP | Hit@10 | Hit@100 | Fold |','|---|---|---:|---:|---:|---:|']
    for _,r in means.iterrows():lines.append(f'| {r.strategy} | {r.model} | {r.AP:.6f} | {r["hits@10"]:.3f} | {r["hits@100"]:.3f} | {r.completed_folds} |')
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')


def run(c,check=False,max_hours=None):
    root=Path(c['artifact_dir']);root.mkdir(parents=True,exist_ok=True);p=c['performance_v5'];started=time.monotonic()
    status={'status':'running','started_at':timestamp(),'pid':os.getpid(),'completed_folds':0}
    with (root/'.lock').open('a') as lock,threadpool_limits(limits=c['threads']):
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as err:raise ValueError('Another v5 process holds output lock') from err
        signature,sources=freeze(root,c)
        if completed(root):
            for marker in root.rglob('complete.json'):completed(marker.parent)
            LOG.info('V5 already complete; all child checksums verified');return
        seed_all(p['seeds'][0],c['threads']);frame,views,info=load_views(c);atomic_json(root/'inputs.json',info)
        jobs=preflight(root,c,frame);status['planned_folds']=len(jobs);status['signature']=signature
        if check:atomic_json(root/'check.json',{'status':'ready','planned_folds':len(jobs)});return
        y=frame.label.to_numpy();ids=frame.compound_id.astype(str).to_numpy();rows=np.arange(len(frame));budget=p['max_hours'] if max_hours is None else max_hours
        for seed in p['seeds']:
            for strategy in c['cv']['strategies']:
                current={**c,'seed':seed};assign,_,_=fold_assignments(frame,strategy,current,root/f'seed_{seed}'/'folds');groups=groups_for(frame,strategy)
                for fold,part in assign.groupby('fold'):
                    directory=root/f'seed_{seed}'/strategy/f'fold_{fold}';directory.mkdir(parents=True,exist_ok=True)
                    if completed(directory):status['completed_folds']+=1;continue
                    if shutil.disk_usage(root).free < p['minimum_free_gb']*1024**3:
                        status.update(status='storage_stopped',updated_at=timestamp());atomic_json(root/'status.json',status);summarize(root,c);return
                    if time.monotonic()-started>=budget*3600:
                        status.update(status='budget_stopped',updated_at=timestamp());atomic_json(root/'status.json',status);summarize(root,c);return
                    status.update(current=f'{seed}/{strategy}/{fold}',updated_at=timestamp());atomic_json(root/'status.json',status)
                    try:
                        if source_hashes()!=sources:raise ValueError('Source changed during frozen run')
                        test=part.row_index.to_numpy();train=np.setdiff1d(rows,test)
                        LOG.info('V5 START seed=%d split=%s fold=%d train=%d test=%d',seed,strategy,fold,len(train),len(test))
                        bundle,audit,inner=train_fold(subset(views,train),y[train],groups[train],rows[train],ids[train],c,seed+97*int(fold),directory)
                        predictions=bundle.score(subset(views,test));metrics=[];prediction_rows=[];activity=[]
                        for name,scores in predictions.items():
                            metrics.append({'seed':seed,'strategy':strategy,'fold':int(fold),'model':name,**ranking_metrics(y[test],scores,ids[test],p['top_k'])})
                            prediction_rows.extend({'row_index':int(i),'compound_id':ids[i],'label':int(y[i]),'model':name,'score':float(s)} for i,s in zip(test,scores))
                            activity.append({'seed':seed,'strategy':strategy,'fold':int(fold),'model':name,'active_quantum':audit['active_quantum'].get(name,False),
                              'correction_rms':float(np.sqrt(np.mean((scores-predictions['ensemble_stack'])**2))) if audit['choices'].get(name,name) in bundle.selections else 0.,
                              'selected_source':audit['choices'].get(name,name)})
                        if source_hashes()!=sources:raise ValueError('Source changed during fold')
                        atomic_csv(directory/'metrics.csv',pd.DataFrame(metrics))
                        atomic_csv(directory/'predictions.csv.gz',pd.DataFrame(prediction_rows),compression='gzip')
                        atomic_csv(directory/'inner_oof.csv.gz',pd.DataFrame({'row_index':train,'label':y[train],**inner}),compression='gzip')
                        atomic_json(directory/'audit.json',audit)
                        atomic_json(directory/'selection_summary.json',{'choices':audit['choices'],'activity':activity,'residuals':{n:v['selected'] for n,v in audit['selections'].items()}})
                        joblib.dump(bundle,directory/'models.joblib',compress=3)
                        mark_complete(directory,['metrics.csv','predictions.csv.gz','inner_oof.csv.gz','audit.json','selection_summary.json','models.joblib'],signature=signature)
                        del bundle;gc.collect();status['completed_folds']+=1;atomic_json(root/'status.json',status);summarize(root,c)
                        LOG.info('V5 COMPLETE seed=%d split=%s fold=%d %d/%d',seed,strategy,fold,status['completed_folds'],len(jobs))
                    except Exception as err:
                        status.update(status='failed',error=str(err),updated_at=timestamp());atomic_json(root/'status.json',status);LOG.exception('V5 fold failed');raise
        summarize(root,c);status.update(status='complete',ended_at=timestamp());atomic_json(root/'status.json',status)
        files=['plan.json','inputs.json','preflight.json','status.json','fold_metrics.csv','model_means.csv','quantum_activity.csv','matched_contrasts.csv','paired_seed_deltas.csv','paired_summary.csv','quantum_evidence.csv','QUANTUM_EVIDENCE.md','REPORT.md']
        files.extend(str(x.relative_to(root)) for x in sorted(root.glob('seed_*/*/fold_*/complete.json')))
        mark_complete(root,files,finished_at=timestamp(),folds=status['completed_folds']);LOG.info('V5 ALL EXPERIMENTS COMPLETE %s',root)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/quantum_experiments_v5.yaml');parser.add_argument('--profile',choices=['full','real-smoke'],default='full');parser.add_argument('--output');parser.add_argument('--check',action='store_true');parser.add_argument('--max-hours',type=float)
    args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    if args.max_hours is not None and (not math.isfinite(args.max_hours) or args.max_hours<=0):parser.error('--max-hours must be positive and finite')
    run(load_config(args.config,args.profile,args.output),args.check,args.max_hours)


if __name__=='__main__':
    # Keep persisted classes under their canonical module, also for python -m.
    from dreamq.quantum_experiments.performance import main as canonical_main
    canonical_main()
