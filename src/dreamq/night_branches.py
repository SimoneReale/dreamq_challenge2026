"""Twelve-hour exploratory suite: diverse parallel branches and amide diagnostics."""
from copy import deepcopy
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
from itertools import product
import argparse
import fcntl
import json
import logging
import resource
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from dreamq.night_branches_features import inputs
from dreamq.night_branches_models import (balancing_weights,BranchTransform,OffsetHead,FittedCorrection,ParallelPredictor)
from dreamq.branch_models import BranchStudy
from dreamq.branch_experiment import prepare_offsets
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed,mark_complete
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.utils import digest,file_digest,versions
from marco.config import load_config,check_dependencies
from marco.experiments import _dump
from marco.inputs import input_banks
from marco.reporting import metrics

LOG=logging.getLogger(__name__)
ROOT=Path(__file__).resolve().parents[2]


def now():return datetime.now(ZoneInfo('Europe/Zagreb')).isoformat(timespec='seconds')


class BudgetReached(Exception):pass


def check_budget(root,settings,deadline):
    if time.monotonic()>=deadline:raise BudgetReached('12-hour computation budget exhausted; resume checkpoints preserved')
    free=shutil.disk_usage(root).free/1024**3
    ram=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/1024**2
    if free<settings['minimum_disk_gib'] or ram<settings['minimum_ram_gib']:
        raise BudgetReached(f'Resource reserve reached: disk={free:.2f} GiB, available RAM={ram:.2f} GiB')


def recipes(settings):
    result=[]
    def add(name,bank,backend='logistic',weight='standard',transform='linear'):
        if backend=='logistic':params=[dict(penalty=p) for p in settings['penalties']]
        elif backend=='xgboost':params=[dict(max_depth=d,min_child_weight=w,reg_lambda=l,eta=.04,rounds=n)
            for d,w,l,n in [(2,5,10,150),(3,10,20,300),(2,10,50,500)]]
        else:params=[dict(max_depth=d,min_samples_leaf=l,max_features=.7) for d,l in [(3,20),(5,30),(None,40)]]
        result.append(dict(name=name,bank=bank,backend=backend,weight=weight,transform=transform,params=params,
                           objectives=['overall','robust'] if weight=='balanced' else ['overall']))
    add('ap_wide','atom_pair');add('ap_balanced','atom_pair',weight='balanced')
    add('ap_mask','masked_atom_pair');add('ap_mask_balanced','masked_atom_pair',weight='balanced')
    for bank in ['feature_morgan','masked_morgan','erg']:
        add(bank,bank);add(bank+'_balanced',bank,weight='balanced')
    for bank in ['feature_atom_pair','maccs','physchem','motif']:
        add(bank+'_balanced',bank,weight='balanced')
    for bank in ['torsion','path']:add(bank,bank)
    for bank in ['physchem','erg','feature_morgan']:
        add(bank+'_xgb',bank,'xgboost');add(bank+'_xgb_balanced',bank,'xgboost','balanced')
    for bank in ['atom_pair','physchem_erg']:add(bank+'_xgb_balanced',bank,'xgboost','balanced')
    for bank in ['feature_morgan','erg','masked_atom_pair']:add(bank+'_rff_balanced',bank,weight='balanced',transform='rff')
    for bank in ['feature_morgan','masked_atom_pair','erg']:add(bank+'_qfe8_balanced',bank,weight='balanced',transform='qfe8')
    add('feature_morgan_qfe12_balanced','feature_morgan',weight='balanced',transform='qfe12')
    for bank in ['physchem','erg']:add(bank+'_forest_balanced',bank,'forest','balanced')
    return result


def ap(y,score):
    """Average precision, including ties, equivalent to sklearn's binary AP."""
    y=np.asarray(y,dtype=int);score=np.asarray(score,dtype=float)
    if not y.sum():return None
    order=np.argsort(-score,kind='stable');a=y[order];v=score[order]
    ends=np.r_[np.flatnonzero(np.diff(v)!=0),len(v)-1];tp=np.cumsum(a)[ends]
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/y.sum())


def assess(children,corrections,ap_corrections,scale,ap_scale,y,group):
    overall=[];outside=[];loss=[]
    for child,c,a in zip(children,corrections,ap_corrections):
        rows=child['valid'];target=y[rows];base=child['valid_probability']
        if scale==0 and ap_scale==0:p=base
        else:p=expit(clipped_logit(base)+scale*c+ap_scale*a)
        overall.append(ap(target,p));sub=~group[rows];value=ap(target[sub],p[sub]) if sub.any() else None
        if value is not None:outside.append(value)
        p=np.clip(p,1e-15,1-1e-15);loss.append(float(-np.mean(target*np.log(p)+(1-target)*np.log1p(-p))))
    return dict(AP=float(np.mean(overall)),outside_AP=float(np.mean(outside)) if outside else None,
                log_loss=float(np.mean(loss)),fold_AP=overall,subgroup_folds=len(outside))


def select(candidates,objective,baseline_ap,tolerance):
    usable=candidates
    if objective=='robust':usable=[r for r in candidates if r['AP']>=baseline_ap-tolerance]
    if not usable:raise ValueError('Missing zero branch candidate')
    def key(r):
        score=r['AP']
        if objective=='robust' and r['outside_AP'] is not None:score=.5*(score+r['outside_AP'])
        return (-score,r['log_loss'],r['scale']+r['ap_scale'],r['scale'],r['parameter_index'])
    return min(usable,key=key)


def global_choice(records,objective,baseline_ap,tolerance,baseline_outside_ap=None):
    """Select a whole architecture using inner data, with an explicit null branch."""
    pool=[(name,r) for name,r in records.items() if r['objective']==objective]
    null=dict(AP=baseline_ap,outside_AP=baseline_outside_ap,log_loss=float('inf'),scale=0.,ap_scale=0.,parameter_index=0,
              objective=objective,base_inner_AP=baseline_ap)
    pool.append(('base_qfe12',null))
    if objective=='robust':pool=[(name,r) for name,r in pool if r['AP']>=baseline_ap-tolerance]
    def key(item):
        name,r=item;value=r['AP']
        if objective=='robust' and r['outside_AP'] is not None:value=.5*(value+r['outside_AP'])
        return (-value,r['log_loss'],r['scale']+r['ap_scale'],name)
    return min(pool,key=key)[0]


def load_offsets(directory):
    directory=Path(directory)
    if not completed(directory/'branch_offsets'):raise ValueError(f'Missing certified offsets {directory}')
    with np.load(directory/'branch_offsets/offsets.npz') as data:
        result={k:data[k].copy() for k in data.files}
    result['directory']=str(directory)
    if set(result['train'])&set(result['valid']):raise ValueError('Offset overlap')
    return result


class FoldWork:
    def __init__(self,root,config,banks,y,group,deadline):
        self.root,self.config,self.banks,self.y,self.group,self.deadline=root,config,banks,y,group,deadline
        self.transforms={};self.heads={};self.sources={}

    def transform(self,node,recipe):
        key=(node['directory'],recipe['bank'],recipe['transform'])
        if key not in self.transforms:
            check_budget(self.root,self.config['overnight'],self.deadline)
            train,valid=node['train'],node['valid'];X=self.banks[recipe['bank']]
            transform=BranchTransform(recipe['transform'],node['seed'],self.config['marco']).fit(X[train],self.y[train],clipped_logit(node['train_probability']))
            self.transforms[key]=(transform,transform.transform(X[train]),transform.transform(X[valid]))
        return self.transforms[key]

    def correction(self,node,recipe,parameter_index,final=False):
        key=(node['directory'],recipe['name'],parameter_index)
        directory=self.root/('final_heads' if final else 'inner_heads')/recipe['name']/f'p{parameter_index}'/digest(node['directory'])[:16]
        if final and key in self.heads:return self.heads[key]
        if completed(directory):
            if final:
                model=joblib.load(directory/'head.joblib');self.heads[key]=model;return model
            with np.load(directory/'correction.npz') as data:
                np.testing.assert_array_equal(data['row_index'],node['valid']);return data['correction']
        check_budget(self.root,self.config['overnight'],self.deadline);directory.mkdir(parents=True,exist_ok=True)
        transform,train_x,valid_x=self.transform(node,recipe)
        weights=balancing_weights(self.y[node['train']],self.group[node['train']],recipe['weight'])
        head=OffsetHead(recipe['backend'],recipe['params'][parameter_index],node['seed'],self.config['threads']).fit(
            train_x,self.y[node['train']],clipped_logit(node['train_probability']),weights)
        correction=head.correction(valid_x)
        if not np.isfinite(correction).all():raise ValueError('Nonfinite head correction')
        model=FittedCorrection(transform,head)
        np.savez_compressed(directory/'correction.npz',row_index=node['valid'],correction=correction)
        atomic_json(directory/'audit.json',dict(train=node['train'],valid=node['valid'],recipe=recipe,
            parameter_index=parameter_index,source_offsets=node['directory'],fit=head.fit_info_,
            weights_min=float(weights.min()),weights_max=float(weights.max()),
            weight_rows='training only; label-conditional family balance',seed=node['seed']))
        files=['correction.npz','audit.json']
        if final:_dump(directory/'head.joblib',model);files.append('head.joblib');self.heads[key]=model
        mark_complete(directory,files)
        return model if final else correction


def evaluate(root_node,children,recipe_list,work,base,fp,pharma,metadata,reference=None):
    directory=work.root/'evaluation';directory.mkdir(parents=True,exist_ok=True)
    train=root_node['train'];valid=root_node['valid']
    for child in children:
        if set(child['train'])|set(child['valid'])!=set(train):raise ValueError('Inner partition coverage')
        if set(child['train'])&set(valid):raise ValueError('Outer leakage')
    ap_recipe=dict(name='fixed_ap_anchor',bank='atom_pair',backend='logistic',weight='standard',transform='linear',
                   params=[dict(penalty=work.config['overnight']['ensemble_ap_penalty'])])
    ap_pieces=[work.correction(c,ap_recipe,0) for c in children]
    zero=[np.zeros(len(c['valid'])) for c in children]
    base_metrics=assess(children,zero,zero,0,0,work.y,work.group)
    base_metric=base_metrics['AP']
    scores={'base_qfe12':root_node['valid_probability'],'teacher':base.teacher.predict_proba(fp[valid])}
    if reference is not None:
        for model in ['base_plus_atom_pair','base_plus_morgan3']:
            part=reference[reference.model.eq(model)].set_index('row_index')
            scores['previous_'+model]=part.loc[valid,'score'].to_numpy()
    rates={v:(work.y[train][work.group[train]==v].sum()+1)/(np.sum(work.group[train]==v)+2) for v in [False,True]}
    for value in [False,True]:
        if not np.any(work.group[train]==value):rates[value]=(work.y[train].sum()+1)/(len(train)+2)
    scores['motif_only']=np.asarray([rates[v] for v in work.group[valid]])
    selections={};models={};verification=[]
    for recipe in recipe_list:
        check_budget(work.root,work.config['overnight'],work.deadline)
        LOG.info('RECIPE %s %s',metadata,recipe['name'])
        target=directory/recipe['name'];target.mkdir(parents=True,exist_ok=True)
        if completed(target):
            saved=pd.read_csv(target/'predictions.csv.gz')
            for name,part in saved.groupby('model'):
                np.testing.assert_array_equal(part.row_index,valid);scores[name]=part.score.to_numpy()
            selections.update(json.loads((target/'selections.json').read_text()));continue
        candidates=[];parallel=[]
        for parameter_index in range(len(recipe['params'])):
            pieces=[work.correction(c,recipe,parameter_index) for c in children]
            for scale in work.config['overnight']['scales']:
                candidates.append(dict(parameter_index=parameter_index,scale=float(scale),ap_scale=0.,
                    **assess(children,pieces,zero,scale,0,work.y,work.group)))
            for ap_scale,scale in product(work.config['overnight']['ensemble_ap_scales'],work.config['overnight']['ensemble_new_scales']):
                parallel.append(dict(parameter_index=parameter_index,scale=float(scale),ap_scale=float(ap_scale),
                    **assess(children,pieces,ap_pieces,scale,ap_scale,work.y,work.group)))
        own_scores={};own_selections={};own_models={}
        for objective in recipe['objectives']:
            for ensemble,choices in [(False,candidates),(True,parallel)]:
                chosen=select(choices,objective,base_metric,work.config['overnight']['overall_ap_tolerance'])
                name=('ap_parallel__' if ensemble else 'branch__')+recipe['name']+'__'+objective
                terms=[]
                if chosen['ap_scale']!=0:terms.append(('atom_pair',work.correction(root_node,ap_recipe,0,final=True),chosen['ap_scale']))
                if chosen['scale']!=0:terms.append((recipe['bank'],work.correction(root_node,recipe,chosen['parameter_index'],final=True),chosen['scale']))
                model=ParallelPredictor(base,terms)
                banks={k:v[valid] for k,v in work.banks.items()}
                prediction=model.predict_proba(fp[valid],pharma[valid],banks)[:,1]
                own_scores[name]=prediction
                own_selections[name]=dict(**chosen,objective=objective,base_inner_AP=base_metric,
                    recipe=recipe,subgroup_objective_available=chosen['outside_AP'] is not None,
                    terms=[dict(bank=k,scale=s) for k,_,s in terms])
                # Save only corrections; the shared base remains a source reference.
                own_models[name]=terms
        _dump(target/'terms.joblib',own_models)
        atomic_json(target/'selections.json',own_selections)
        atomic_json(target/'search.json',dict(single=candidates,parallel=parallel))
        parts=[]
        for name,p in own_scores.items():
            row=work.frame.iloc[valid][['compound_id','structure_id','scaffold','label']].copy()
            row['row_index']=valid;row['model']=name;row['score']=p
            for key,value in metadata.items():row[key]=value
            parts.append(row)
        atomic_csv(target/'predictions.csv.gz',pd.concat(parts,ignore_index=True),compression='gzip')
        # Fresh deserialization replay validates the exact saved correction stack.
        replay=joblib.load(target/'terms.joblib');max_error=0.
        for name,terms in replay.items():
            p=ParallelPredictor(base,terms).predict_proba(fp[valid],pharma[valid],{k:v[valid] for k,v in work.banks.items()})[:,1]
            error=float(np.max(np.abs(p-own_scores[name])));max_error=max(max_error,error)
            if error>1e-12:raise ValueError('Serialized replay differs')
        atomic_json(target/'audit.json',dict(train=train,valid=valid,inner_nodes=[c['directory'] for c in children],
            source_base=root_node['directory'],maximum_serialization_error=max_error,
            training_offset='complete tuned baseline OOF; parallel corrections, joint inner selection',
            outer_labels_used='evaluation metrics only, after selection'))
        mark_complete(target,['terms.joblib','selections.json','search.json','predictions.csv.gz','audit.json'])
        scores.update(own_scores);selections.update(own_selections)
    architecture_choices={}
    for objective in ['overall','robust']:
        chosen_name=global_choice(selections,objective,base_metric,work.config['overnight']['overall_ap_tolerance'],base_metrics['outside_AP'])
        name='selected_inner_'+objective
        scores[name]=scores[chosen_name].copy()
        architecture_choices[name]=dict(selected_model=chosen_name,selection_data='inner validation only',
            outer_labels_used=False,objective=objective)
    atomic_json(directory/'architecture_choices.json',architecture_choices)
    rows=[]
    for name,p in scores.items():
        row=work.frame.iloc[valid][['compound_id','structure_id','scaffold','label']].copy()
        row['row_index']=valid;row['model']=name;row['score']=p
        for key,value in metadata.items():row[key]=value
        rows.append(row)
    atomic_csv(directory/'predictions.csv.gz',pd.concat(rows,ignore_index=True),compression='gzip')
    atomic_json(directory/'selections.json',selections)
    atomic_json(directory/'audit.json',dict(train=train,valid=valid,source=root_node['directory'],metadata=metadata))
    mark_complete(directory,['predictions.csv.gz','selections.json','audit.json','architecture_choices.json'])


def summary(root,chemistry):
    paths=[p for p in root.glob('jobs/*/evaluation/predictions.csv.gz') if completed(p.parent)]
    if not paths:return 0
    data=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    data=data.merge(chemistry[['compound_id','both_sides_aromatic']],on='compound_id',validate='many_to_one')
    rows=[];groups=[];five=[];ids={'Z45723235':10,'Z351264444':16,'Z2479687389':22,'Z2080929654':25,'Z1675240202':28}
    for keys,g in data.groupby(['stage','strategy','seed','fold','model']):
        row=dict(zip(['stage','strategy','seed','fold','model'],keys))
        outside=g[~g.both_sides_aromatic];inside=g[g.both_sides_aromatic]
        rows.append(dict(**row,**metrics(g.label.to_numpy(),g.score.to_numpy(),[10,30,50,100]),
            outside_AP=ap(outside.label.to_numpy(),outside.score.to_numpy()),
            inside_AP=ap(inside.label.to_numpy(),inside.score.to_numpy())))
    table=pd.DataFrame(rows);atomic_csv(root/'fold_metrics.csv',table)
    means=table.groupby(['stage','strategy','model'])[['AP','outside_AP','inside_AP','PR_AUC','hits@10','hits@30','hits@100']].mean().reset_index()
    atomic_csv(root/'summary.csv',means)
    for keys,g in data.groupby(['stage','strategy','seed','model']):
        if keys[0]=='cv' and g.row_index.nunique()!=len(chemistry):continue
        g=g.copy();g['rank']=g.score.rank(ascending=False,method='average')
        # Fractional allocation of score ties gives exactly k slots.
        g['top100']=np.clip((100-g.score.rank(ascending=False,method='min')+1)/g.groupby('score').score.transform('size'),0,1)
        meta=dict(zip(['stage','strategy','seed','model'],keys))
        for present in [False,True]:
            a=g[g.both_sides_aromatic.eq(present)];pos=a.label.eq(1)
            groups.append(dict(**meta,amide=present,n=len(a),positives=int(pos.sum()),
                hits100=float(a.loc[pos,'top100'].sum()),false_positives100=float(a.loc[~pos,'top100'].sum()),
                subgroup_AP=ap(a.label.to_numpy(),a.score.to_numpy()) if len(a) else None))
        for item in g[g.compound_id.isin(ids)].itertuples():
            five.append(dict(**meta,SDF_Name=ids[item.compound_id],rank=item.rank,top100=item.top100,score=item.score))
    atomic_csv(root/'chemical_groups_by_seed.csv',pd.DataFrame(groups));atomic_csv(root/'five_sdf_by_seed.csv',pd.DataFrame(five))
    contrasts=[]
    for reference in ['base_qfe12','previous_base_plus_atom_pair']:
        b=table[table.model.eq(reference)].drop(columns='model')
        merged=table.merge(b,on=['stage','strategy','seed','fold'],suffixes=('','_reference'))
        for r in merged.itertuples():contrasts.append(dict(stage=r.stage,strategy=r.strategy,seed=r.seed,fold=r.fold,
            model=r.model,reference=reference,delta_AP=r.AP-r.AP_reference))
    atomic_csv(root/'paired_deltas.csv',pd.DataFrame(contrasts))
    report='# Overnight branches\n\nExploratory: reused labels and prespecified motif diagnostics; no independent confirmation.\n\n'
    report+=f'Completed jobs: {len(paths)}. Updated: {now()}.\n\n'
    for (stage,strategy),g in means.groupby(['stage','strategy']):
        report+=f'## {stage} / {strategy}\n\nMean within-fold metrics; top 15 by outer AP is descriptive, not an unbiased model selection.\n\n'
        report+=g.sort_values('AP',ascending=False).head(15).to_markdown(index=False,floatfmt='.5f')+'\n\n'
    (root/'REPORT.md').write_text(report)
    return len(paths)


def run(config,pilot=False):
    settings=config['overnight'];root=Path(config['artifact_dir']);root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as lock,threadpool_limits(limits=config['threads']):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic();deadline=start+settings['hours']*3600
        deadline_at=(datetime.now(ZoneInfo('Europe/Zagreb'))+timedelta(hours=settings['hours'])).isoformat(timespec='seconds')
        check_dependencies(config['marco']);check_budget(root,settings,deadline)
        source=ROOT/settings['source_dir']
        if not completed(source):raise ValueError('Source baseline run incomplete')
        old=json.loads((source/'plan.json').read_text());verification=json.loads((source/'verification.json').read_text())
        if not verification['passed']:raise ValueError('Source audit did not pass')
        for name,signature in old['sources'].items():
            if file_digest(ROOT/name)!=signature:raise ValueError(f'Original source changed: {name}')
        frame=pd.read_csv(source/'population.csv');y=frame.label.to_numpy()
        if not (root/'plan.json').exists():
            atomic_json(root/'status.json',dict(state='preparing_features',updated_at=now(),budget_hours=settings['hours']))
        LOG.info('Preparing activity-independent molecular representations')
        bank,chemistry=inputs(frame,config['cache_dir'])
        # Validate chemistry annotations against population identity, never labels as features.
        np.testing.assert_array_equal(chemistry.compound_id,frame.compound_id)
        group=chemistry.both_sides_aromatic.to_numpy(dtype=bool)
        fp,pharma,_=input_banks(frame,old['config']);pharma=pharma['pharm2d']
        all_recipes=recipes(settings)
        if pilot:
            names=['ap_wide','ap_mask_balanced','physchem_xgb_balanced','feature_morgan_qfe8_balanced','erg_rff_balanced','physchem_forest_balanced']
            all_recipes=[r for r in all_recipes if r['name'] in names]
            for r in all_recipes:r['params']=r['params'][:1]
            settings['seeds']=settings['seeds'][:1]
        own_sources={str(p.relative_to(ROOT)):file_digest(p) for directory in [ROOT/'src',ROOT/'marco_new'] for p in sorted(directory.rglob('*.py'))}
        plan=dict(config=config,recipes=all_recipes,source_signature=old['signature'],source_verification=verification,
            sources=own_sources,versions=versions(),population_sha256=file_digest(source/'population.csv'),pilot=pilot)
        signature=digest(plan)
        if (root/'plan.json').exists():
            if json.loads((root/'plan.json').read_text())['signature']!=signature:raise ValueError('Code/config changed: use a fresh output directory')
        else:atomic_json(root/'plan.json',dict(signature=signature,created_at=now(),**plan))
        if completed(root):LOG.info('Already complete');return
        atomic_csv(root/'chemistry.csv',chemistry)
        chemistry.groupby('both_sides_aromatic').compound_id.count().to_csv(root/'chemical_group_counts.csv')
        jobs=[]
        for strategy in ['scaffold','stratified']:
            for seed in settings['seeds']:
                for fold in range(3):jobs.append(dict(stage='cv',strategy=strategy,seed=seed,fold=fold))
            if strategy=='scaffold' and settings['family_probe']:
                for seed in settings['seeds']:jobs.append(dict(stage='family_probe',strategy='family_holdout',seed=seed,fold=0))
        if pilot:jobs=[j for j in jobs if (j['stage']=='cv' and j['strategy']=='scaffold' and j['fold']==0) or j['stage']=='family_probe']
        atomic_json(root/'protocol.json',dict(jobs=jobs,architectures=len(all_recipes),budget_hours=settings['hours'],deadline_at=deadline_at,
            anti_bias='training-label conditional motif balancing; explicit amide masking; inner subgroup AP with overall AP guard',
            family_probe='train aromatic secondary amides, evaluate all non-family molecules; purge shared validation scaffolds from training',
            selection='each recipe selected independently inside training; parallel AP/new branches jointly selected on inner validation',
            exploratory=True,notes='Five named positives evaluated only; never used as targeted fitting weights. Family probe uses training-only fallback to overall AP when no outside-family positives are in inner validation.'))
        try:
            for number,meta in enumerate(jobs):
                name=f"{meta['stage']}_{meta['strategy']}_{meta['seed']}_{meta['fold']}"
                destination=root/'jobs'/name;destination.mkdir(parents=True,exist_ok=True)
                if completed(destination/'evaluation'):continue
                check_budget(root,settings,deadline)
                atomic_json(root/'status.json',dict(state='running',job=meta,job_number=number+1,total_jobs=len(jobs),
                    updated_at=now(),elapsed_seconds=time.monotonic()-start,budget_hours=settings['hours'],deadline_at=deadline_at))
                LOG.info('START JOB %d/%d %s',number+1,len(jobs),name)
                work=FoldWork(destination,config,bank,y,group,deadline);work.frame=frame
                reference=None;recipe_list=all_recipes
                if meta['stage']=='cv':
                    node_dir=source/'nodes'/f"seed_{meta['seed']}"/meta['strategy']/f"fold_{meta['fold']}"
                    node=load_offsets(node_dir);node['seed']=meta['seed']+97*meta['fold']
                    children=[load_offsets(node_dir/'inner'/str(i)) for i in range(3)]
                    for i,c in enumerate(children):c['seed']=node['seed']+13*(i+1)
                    base=joblib.load(node_dir/'base_model/model.joblib')
                    reference=pd.read_csv(source/'evaluation'/f"seed_{meta['seed']}"/meta['strategy']/f"fold_{meta['fold']}"/'predictions.csv.gz')
                    groups=frame['scaffold' if meta['strategy']=='scaffold' else 'structure_id'].to_numpy()
                else:
                    valid=np.flatnonzero(~group);purge=np.isin(frame.scaffold.to_numpy(),frame.iloc[valid].scaffold.to_numpy())
                    train=np.flatnonzero(group&~purge);groups=frame.scaffold.to_numpy()
                    cfg=deepcopy(old['config']);cfg['focused']['minimum_free_gib']=settings['minimum_disk_gib']
                    cfg['marco']['quantum_block_size']=128
                    study=BranchStudy(frame,fp,pharma,dict(family='pharm2d',budget=2048,name='pharm2d_2048'),groups,cfg)
                    family=study.node(train,valid,meta['seed'],destination/'family_base')
                    atomic_json(destination/'family_partition.json',dict(train=train,valid=valid,purged=np.flatnonzero(group&purge),
                        train_positives=int(y[train].sum()),valid_positives=int(y[valid].sum()),scaffold_overlap=0))
                    # Completion markers of these fresh nodes are independent from original artifacts.
                    for child in family.children():prepare_offsets(child)
                    prepare_offsets(family)
                    node=load_offsets(family.directory);node['seed']=family.seed
                    children=[]
                    for child in family.children():
                        c=load_offsets(child.directory);c['seed']=child.seed;children.append(c)
                    base=family.base_model()
                    recipe_list=[r for r in all_recipes if r['name'] in settings['family_recipes']]
                assert set(groups[node['train']]).isdisjoint(groups[node['valid']])
                for child in children:assert set(groups[child['train']]).isdisjoint(groups[child['valid']])
                evaluate(node,children,recipe_list,work,base,fp,pharma,meta,reference)
                count=summary(root,chemistry)
                LOG.info('DONE JOB %d/%d peak RSS %.0f MiB',count,len(jobs),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                del work,base
        except BudgetReached as error:
            count=summary(root,chemistry)
            atomic_json(root/'status.json',dict(state='budget_or_resource_limit',reason=str(error),completed_jobs=count,total_jobs=len(jobs),
                updated_at=now(),elapsed_seconds=time.monotonic()-start,resumable=True))
            LOG.warning('%s',error);return
        count=summary(root,chemistry)
        atomic_json(root/'status.json',dict(state='complete',completed_jobs=count,total_jobs=len(jobs),finished_at=now(),
            elapsed_seconds=time.monotonic()-start,maximum_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
        atomic_json(root/'verification.json',dict(passed=True,completed_jobs=count,source_audit=verification,
            verification='Each serialized correction stack replayed on outer validation; partition coverage/group exclusion checked; source whole-base OOF certified by prior independent audit.'))
        mark_complete(root,['plan.json','protocol.json','status.json','summary.csv','fold_metrics.csv','paired_deltas.csv',
                            'chemical_groups_by_seed.csv','five_sdf_by_seed.csv','verification.json'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/branches_overnight.yaml')
    parser.add_argument('--output');parser.add_argument('--pilot',action='store_true');args=parser.parse_args()
    config=load_config(args.config)
    if args.output:config['artifact_dir']=str(Path(args.output).resolve())
    if args.pilot and not args.output:raise ValueError('Pilot needs separate --output')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s');logging.getLogger('qiskit').setLevel(logging.WARNING)
    try:run(config,args.pilot)
    except BlockingIOError:raise
    except Exception as error:
        root=Path(config['artifact_dir']);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now(),resumable=True))
        LOG.exception('Stopped; checkpoints retained');raise


if __name__=='__main__':main()
