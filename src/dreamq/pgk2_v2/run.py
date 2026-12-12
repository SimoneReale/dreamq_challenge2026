from copy import deepcopy
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import fcntl
import json
import logging
import resource
import shutil
import time
import importlib.metadata

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from dreamq.utils import digest,file_digest,versions
from dreamq.cross_validation import fold_assignments
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed,mark_complete
from dreamq.residual_quantum_kernel.run_experiment import development_subset
from marco.config import load_config,check_dependencies
from marco.experiments import _dump
from .inputs import load_data,FeatureStore,supplied_features,MissingPrerequisite
from .engine import Context,Node,fit,motif
from .registry import requested,experiments,PRESETS
from .reporting import metrics,reports
from .maps import benchmark
from .submission import rank_submission

LOG=logging.getLogger(__name__);ROOT=Path(__file__).resolve().parents[3]


def now():return datetime.now(ZoneInfo('Europe/Zagreb')).isoformat(timespec='seconds')


class TimedOut(Exception):pass


def resource_check(root,deadline=None):
    if deadline is not None and time.monotonic()>deadline:raise TimedOut('Experiment time budget reached; CV remains partial')
    if shutil.disk_usage(root).free<3*1024**3:raise TimedOut('Disk reserve 3 GiB reached; completed fits retained')
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if available<3*1024**3:raise TimedOut('RAM reserve reached')


def selection_key(record):
    return (-record['AP'],record['complexity'],record['scale'],-record['penalty'],record['experiment'])


def candidate_search(node,specs,deadline=None):
    candidates=[];ctx=node.ctx;children=node.children()
    for spec in specs:
        scales=[1.] if spec['representation'] in ['teacher','teacher_margin','current'] or spec['readout'] in ['standalone_lr','stacking','recalibration','forest'] else spec['scales']
        penalties=[.01] if spec['representation'] in ['teacher','teacher_margin','current'] else spec['penalties']
        for penalty in penalties:
            pieces=[];quantum=[]
            try:
                for child in children:
                    resource_check(ctx.root,deadline);start=time.monotonic();model=fit(child,spec,penalty)
                    scores={scale:model.score(ctx.frame.iloc[child.valid],ctx.store,scale) for scale in scales}
                    pieces.append((child,scores));quantum.append({scale:model.active_quantum(scale) for scale in scales})
                    LOG.info('INNER %s penalty=%g train=%d valid=%d %.2fs',spec['id'],penalty,len(child.train),len(child.valid),time.monotonic()-start)
            except MissingPrerequisite as error:
                directory=ctx.root/'skipped';directory.mkdir(parents=True,exist_ok=True)
                atomic_json(directory/(digest(dict(node=node.key,spec=spec))[:16]+'.json'),dict(experiment=spec['id'],state='skipped',reason=str(error),node=node.key))
                LOG.warning('SKIP %s: %s',spec['id'],error);continue
            for scale in scales:
                values=[float(average_precision_score(ctx.y[c.valid],p[scale])) for c,p in pieces]
                candidates.append(dict(experiment=spec['id'],penalty=float(penalty),scale=float(scale),AP=float(np.mean(values)),
                    fold_AP=values,complexity=spec['complexity'],quantum_active=all(q[scale] for q in quantum)))
    if not candidates:raise ValueError('No feasible candidate; no silent split fallback')
    return candidates


def evaluate(node,specs,metadata,directory,deadline):
    directory.mkdir(parents=True,exist_ok=True)
    if completed(directory):return
    search=candidate_search(node,specs,deadline);choices={}
    for spec in specs:
        options=[r for r in search if r['experiment']==spec['id']]
        if options:choices[spec['id']]=min(options,key=selection_key)
    choices['selected_inner']=min(search,key=selection_key)
    ctx=node.ctx;query=ctx.frame.iloc[node.valid];records=[]
    teacher_model=fit(node,experiments()['teacher']);teacher_score=teacher_model.score(query,ctx.store)
    for name,choice in choices.items():
        resource_check(ctx.root,deadline);model=fit(node,experiments()[choice['experiment']],choice['penalty'])
        score=model.score(query,ctx.store,choice['scale'])
        values=query[['compound_id','structure_id','scaffold','label']].copy();values['row_index']=node.valid
        values['motif']=motif(query);values['teacher_score']=teacher_score;values['correction']=score-teacher_score
        values['score']=score;values['model']=name;values['quantum_active']=model.active_quantum(choice['scale'])
        if model.last_gate is not None:values['gate']=model.last_gate
        if model.pack is not None:values['batch_angle_clip_rate']=getattr(model.pack.transform,'last_clip_rate',np.nan)
        for k,v in metadata.items():values[k]=v
        records.append(values)
    atomic_csv(directory/'predictions.csv.gz',pd.concat(records,ignore_index=True),compression='gzip')
    atomic_json(directory/'selection.json',choices);atomic_json(directory/'search.json',search)
    atomic_json(directory/'audit.json',dict(train=node.train,valid=node.valid,training_ids=ctx.frame.iloc[node.train].compound_id.tolist(),
        external_labels_used_for_selection=False,group_overlap=0,teacher_epsilon=1e-7,metric='mean inner-fold AP'))
    mark_complete(directory,['predictions.csv.gz','selection.json','search.json','audit.json'])


def freeze(root,config,frame,specs,pilot):
    sources={str(p.relative_to(ROOT)):file_digest(p) for base in [ROOT/'src',ROOT/'marco_new'] for p in sorted(base.rglob('*.py'))}
    backend_versions={}
    for package in ['scikit-fingerprints','mapchiral','datasketch','rdkit','torch','scikit-learn']:
        try:backend_versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:backend_versions[package]='missing'
    external_inputs={}
    paths=[Path(config['v2']['provided_pickle'])]+list(Path(config['data_dir']).glob('*.csv'))
    for path in paths:
        if path.is_file():external_inputs[str(path)]=file_digest(path)
    state=dict(config=config,population=frame[['compound_id','structure_id','label']].values.tolist(),sources=sources,versions=versions(),backend_versions=backend_versions,external_inputs=external_inputs,experiments=specs,pilot=pilot)
    signature=digest(state);path=root/'plan.json'
    if path.exists():
        if json.loads(path.read_text())['signature']!=signature:raise ValueError('Frozen configuration/code/data changed; use a new --output')
    else:atomic_json(path,dict(signature=signature,created_at=now(),**state))


def final_fit(config,store,frame,query,root,pool):
    directory=root/'final';directory.mkdir(parents=True,exist_ok=True)
    if completed(directory):return
    atomic_json(root/'status.json',dict(state='final_selection',updated_at=now()))
    ctx=Context(frame,config,store,root/'final_training',pool=pool)
    node=Node(ctx,np.arange(len(frame)),np.array([],int),config['seed'])
    eligible=[experiments()[name] for name in config['v2']['deployment_candidates']]
    # Dedicated complete training-only CV for deployment; no outer metric ranking.
    repeated=[]
    for seed in config['marco']['seeds']:
        seed_root=root/'final_training'/f'selection_seed_{seed}';seed_root.mkdir(parents=True,exist_ok=True)
        if completed(seed_root):
            repeated.extend(json.loads((seed_root/'search.json').read_text()));continue
        local=deepcopy(config);local['seed']=seed
        inner_ctx=Context(frame,local,store,seed_root,pool=pool)
        inner_node=Node(inner_ctx,np.arange(len(frame)),np.array([],int),seed)
        result=[dict(r,seed=seed) for r in candidate_search(inner_node,eligible)];repeated.extend(result)
        atomic_json(seed_root/'search.json',result);mark_complete(seed_root,['search.json'])
        if config['v2'].get('prune_completed_transform_cache',False):
            for array in seed_root.glob('transforms/*/pack.joblib'):
                (array.parent/'complete.json').unlink(missing_ok=True);array.unlink()
        del inner_node,inner_ctx
        import gc
        gc.collect()
    candidates=[]
    for key in sorted({(r['experiment'],r['penalty'],r['scale']) for r in repeated}):
        matches=[r for r in repeated if (r['experiment'],r['penalty'],r['scale'])==key]
        record={k:v for k,v in matches[0].items() if k!='seed'}
        record.update(AP=float(np.mean([r['AP'] for r in matches])),fold_AP=[v for r in matches for v in r['fold_AP']],
            seeds=[r['seed'] for r in matches],quantum_active=all(r['quantum_active'] for r in matches))
        candidates.append(record)
    choices=sorted([r for r in candidates if r['quantum_active'] and r['scale']>0],key=selection_key)
    if not choices:raise ValueError('No active quantum candidate; submission eligibility needs review')
    selection=None;model=None
    for choice in choices:
        candidate=fit(node,experiments()[choice['experiment']],choice['penalty'])
        if not candidate.active_quantum(choice['scale']):continue
        scores=candidate.score(query,store,choice['scale']);ablated=candidate.score(query,store,choice['scale'],ablate_quantum=True)
        if np.max(np.abs(scores-ablated))>1e-9:selection,model=choice,candidate;break
    if model is None:raise ValueError('Quantum ablation does not affect scores; no qualified export')
    _dump(directory/'model.joblib',model)
    atomic_json(directory/'selection.json',dict(selected=selection,selection_scope='complete labeled training, grouped internal CV repeated over all five configured seeds',
        training_rows=len(frame),training_positives=int(frame.label.sum()),selection_seeds=config['marco']['seeds'],
        quantum_constraint='active component required by DREAM-Q; no quantum advantage inferred',candidates=candidates))
    atomic_json(root/'status.json',dict(state='submission_inference',updated_at=now(),selected=selection))
    # Re-open complete model, ensuring inference has no dependency on fit-time closures.
    model=joblib.load(directory/'model.joblib');chunks=[];ablation=[]
    for start in range(0,len(query),128):
        q=query.iloc[start:start+128];chunks.append(model.score(q,store,selection['scale']));ablation.append(model.score(q,store,selection['scale'],ablate_quantum=True))
    score=np.concatenate(chunks);noq=np.concatenate(ablation)
    prediction,ranking,ids=rank_submission(query.compound_id,score,noq)
    atomic_csv(directory/'leaderboard_all_300.csv',prediction)
    atomic_csv(directory/'ranked_all_300.csv',ranking)
    temporary=directory/'submission_top30.txt.tmp';temporary.write_text('\n'.join(ids)+'\n');temporary.replace(directory/'submission_top30.txt')
    without=prediction.sort_values(['Score_without_quantum','CatalogID'],ascending=[False,True]).CatalogID.head(30)
    evidence=dict(maximum_score_change=float(np.max(np.abs(score-noq))),top30_changed=len(set(ids)-set(without)),
        interpretation='Architectural ablation only; nonzero contribution does not prove necessity, superior generalization or quantum advantage')
    atomic_json(directory/'quantum_ablation.json',evidence)
    (directory/'METHOD.md').write_text('# Local DREAM-Q prediction export\n\n'
        f"Chosen model: `{selection['experiment']}`, penalty {selection['penalty']}, scale {selection['scale']}. "
        f'Selected using training-only grouped CV, then retrained on all {len(frame)} labels supplied to this fit. All challenge query labels remain hidden.\n\n'
        'The quantum component is a simulated explicit feature extractor; the exported ablation quantifies contribution. '
        'It does not establish a quantum advantage or independently prove that the component is essential. '
        'The top30 text file follows the user-provided leaderboard template. The all-300 CSV is a local audit export; '
        'the authenticated official final CSV template was not downloadable (HTTP 403) and its exact column names require review. '
        'No Synapse upload or submission is performed.\n')
    mark_complete(directory,['model.joblib','selection.json','leaderboard_all_300.csv','ranked_all_300.csv','submission_top30.txt','quantum_ablation.json','METHOD.md'])


def run(config,specs,pilot=False,with_final=False,strategies=None,seeds=None,folds=None):
    config=deepcopy(config)
    config['v2']['execution']=dict(strategies=strategies,seeds=seeds,folds=folds,with_final=with_final)
    root=Path(config['artifact_dir']);root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as lock,threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);start=time.monotonic()
        budget=config['v2']['pilot_minutes']*60 if pilot else config['v2']['experiment_hours']*3600
        deadline=start+budget;resource_check(root);check_dependencies(config['marco'])
        tables,pool,manifest=load_data(config);frame=tables['labeled']
        if pilot:
            frame=development_subset(frame,240,config['seed']);manifest['technical_pilot_only']=True
            manifest['datasets']['labeled']=dict(rows=len(frame),positives=int(frame.label.sum()))
        supplied=None
        path=Path(config['v2']['provided_pickle'])
        if path.is_file():
            try:
                supplied=supplied_features(path,tables['labeled'],tables['leaderboard'].compound_id,structure_policy=config['v2'].get('provided_structure_policy','error'))
                manifest['provided_features']=supplied['report']
            except ValueError as error:
                manifest['provided_features']=dict(state='blocked',reason=str(error),path=str(path),sha256=file_digest(path),
                    policy='No mislabeled/misaligned embeddings used; original molecular rows retained')
                LOG.warning('Only supplied-feature experiments disabled: %s',error)
        manifest['pool_labels']='unknown distinct from negative; all known labeled and leaderboard structures excluded from inductive external pool'
        freeze(root,config,frame,specs,pilot)
        if completed(root):
            LOG.info('Already completed; verified checksums and frozen plan');return
        atomic_json(root/'status.json',dict(state='audit',started_at=now()))
        atomic_json(root/'data_manifest.json',manifest)
        source=ROOT/config['v2']['baseline_source']
        compatible=False
        if (source/'population.csv').is_file():
            old=pd.read_csv(source/'population.csv',dtype={'compound_id':str})
            fields=['compound_id','structure_id','label']
            compatible=old[fields].astype(str).equals(tables['labeled'][fields].reset_index(drop=True).astype(str))
        config['v2']['baseline_compatible']=compatible
        if not compatible:LOG.warning('Legacy population differs or missing; recomputing baseline fits')
        atomic_json(root/'backend_benchmark.json',benchmark(config['v2']['device']))
        store=FeatureStore(config,supplied)
        choices_seeds=seeds or config['marco']['seeds'];choices_strategies=strategies or config['cv']['strategies']
        if pilot:choices_seeds=choices_seeds[:1];choices_strategies=choices_strategies[:1]
        work=[]
        for seed in choices_seeds:
            for strategy in choices_strategies:
                local=deepcopy(config);local['seed']=seed
                assignments,info,signature=fold_assignments(frame,strategy,local,root/'splits'/f'seed_{seed}')
                for fold,g in assignments.groupby('fold'):
                    if folds is not None and int(fold) not in folds:continue
                    valid=g.row_index.to_numpy();train=np.setdiff1d(np.arange(len(frame)),valid)
                    work.append((seed,strategy,int(fold),train,valid))
        if pilot:work=work[:1]
        atomic_json(root/'protocol.json',dict(pilot=pilot,planned_jobs=len(work),seeds=choices_seeds,strategies=choices_strategies,
            outside_ids_used_for_fitting=False,teacher_in_selected_inner=True,selection='inner mean AP then simpler model, smaller scale, stronger penalty',
            experiment_ids=[s['id'] for s in specs],with_final=with_final))
        count=0;timed_out=False
        try:
            for seed,strategy,fold,train,valid in work:
                resource_check(root,deadline);name=f'{strategy}_{seed}_{fold}';directory=root/'evaluation'/name
                if completed(directory):count+=1;continue
                atomic_json(root/'status.json',dict(state='experiments',seed=seed,strategy=strategy,fold=fold,completed_jobs=count,total_jobs=len(work),updated_at=now()))
                LOG.info('START %s experiments=%d',name,len(specs))
                ctx=Context(frame,config,store,root/'cache'/name,strategy,pool)
                source=ROOT/config['v2']['baseline_source']/f'nodes/seed_{seed}/{strategy}/fold_{fold}'
                node=Node(ctx,train,valid,seed+97*fold,None if pilot or not compatible else source)
                evaluate(node,specs,dict(seed=seed,strategy=strategy,fold=fold),directory,deadline);count+=1
                reports(root);LOG.info('DONE %d/%d RSS peak %.0f MiB',count,len(work),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                if config['v2'].get('prune_completed_transform_cache',False):
                    # Completed evaluation is independently checksummed. Keep lineage/audits,
                    # release only our regenerable fit arrays, never previous experiment data.
                    for array in ctx.root.glob('transforms/*/pack.joblib'):
                        (array.parent/'complete.json').unlink(missing_ok=True);array.unlink()
                del node,ctx
                import gc
                gc.collect()
        except TimedOut as error:
            timed_out=True;atomic_json(root/'experiment_status.json',dict(state='timed_out',completed_jobs=count,planned_jobs=len(work),reason=str(error)))
        if not timed_out:atomic_json(root/'experiment_status.json',dict(state='complete',completed_jobs=count,planned_jobs=len(work)))
        reports(root,detailed=True)
        if with_final:
            if pilot:raise ValueError('Pilot cannot select a submission model')
            final_fit(config,store,tables['labeled'],tables['leaderboard'],root,pool)
        import torch
        gpu=dict(device=config['v2']['device'],peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2) if torch.cuda.is_available() else dict(device='cpu',vram='unavailable')
        atomic_json(root/'status.json',dict(state='timed_out' if timed_out else 'complete',completed_jobs=count,total_jobs=len(work),gpu=gpu,
            submission_state='complete' if with_final and completed(root/'final') else 'not_requested',
            finished_at=now(),elapsed_seconds=time.monotonic()-start,max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
        if not timed_out:mark_complete(root,['plan.json','protocol.json','data_manifest.json','status.json','experiment_status.json','backend_benchmark.json'])


def main():
    parser=argparse.ArgumentParser(description='PGK2 v2: audit, concrete experiments, nested selection and local top30 export')
    parser.add_argument('command',choices=['list','audit','dry-run','features','pilot','run','report','fit-final','predict','graph'])
    parser.add_argument('--config',default='configs/pgk2_v2.yaml');parser.add_argument('--output');parser.add_argument('--presets',nargs='+',choices=PRESETS,default=['core'])
    parser.add_argument('--ids',nargs='+');parser.add_argument('--strategies',nargs='+',choices=['scaffold','stratified']);parser.add_argument('--seeds','--repeats',nargs='+',type=int)
    parser.add_argument('--folds',nargs='+',type=int);parser.add_argument('--final',action='store_true');parser.add_argument('--input');parser.add_argument('--batch-size',type=int,default=128)
    args=parser.parse_args();config=load_config(args.config)
    if args.command=='fit-final' and args.ids:
        if len(args.ids)!=1:parser.error('Explicit fit-final accepts one experiment ID')
        config['v2']['deployment_candidates']=args.ids
    if args.output:config['artifact_dir']=str(Path(args.output).resolve())
    if args.command=='pilot' and not args.output:parser.error('pilot requires separate --output')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s');logging.getLogger('qiskit').setLevel(logging.WARNING)
    specs=requested(args.presets,args.ids)
    if args.command in ['list','dry-run']:
        for spec in specs:print(json.dumps(spec))
        print(json.dumps(dict(experiments=len(specs),outer_jobs=30,approximate_inner_fits=len(specs)*2*3*30,
            dependencies='RDKit/Torch; skfp+datasketch for MAP4, mapchiral for MAP4C; supplied descriptors optional',
            cost='Use measured pilot and backend_benchmark; fit count is an upper approximation, not a time promise')));return
    root=Path(config['artifact_dir']);root.mkdir(parents=True,exist_ok=True)
    if args.command=='report':reports(root,detailed=True);return
    if args.command in ['run','pilot']:
        try:run(config,specs,args.command=='pilot',args.final,args.strategies,args.seeds,args.folds)
        except BlockingIOError:raise
        except Exception as error:
            if not (root/'complete.json').exists():atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now(),resumable=True))
            LOG.exception('Stopped; checkpoints retained');raise
        return
    tables,pool,manifest=load_data(config);atomic_json(root/'data_manifest.json',manifest)
    supplied=None;p=Path(config['v2']['provided_pickle'])
    if p.is_file():
        try:supplied=supplied_features(p,tables['labeled'],tables['leaderboard'].compound_id,structure_policy=config['v2'].get('provided_structure_policy','error'))
        except ValueError as error:LOG.warning('Supplied-feature experiments disabled: %s',error)
    store=FeatureStore(config,supplied)
    if args.command=='audit':print(json.dumps(manifest,indent=2));return
    if args.command=='features':
        for kind in sorted({s['representation'] for s in specs}):
            if kind in ['teacher','teacher_margin','current','current_ap','profiles','profiles_ap','graph','fusion','geometry','target_scores','coulomb']:continue
            try:store.get(tables['labeled'],kind);print(kind,'ready')
            except MissingPrerequisite as e:print(kind,'skipped',str(e))
        return
    if args.command=='fit-final':final_fit(config,store,tables['labeled'],tables['leaderboard'],root,pool);return
    if args.command=='graph':
        ctx=Context(tables['labeled'],config,store,root/'graph_benchmark',pool=pool)
        from .engine import Representation
        node=Node(ctx,np.arange(300),np.array([],int),config['seed'])
        graph=Representation(experiments()['graph_linear']).fit_reference(node)
        _dump(root/'graph_benchmark.joblib',graph);atomic_json(root/'graph_benchmark.json',graph.audit);print(json.dumps(graph.audit,default=str));return
    if args.command=='predict':
        from dreamq.data import read_table,canonicalize
        if not args.input:parser.error('predict requires --input CSV with CatalogID and SMILES')
        frame=read_table(Path(args.input),dict(id='CatalogID',smiles='SMILES'),False)
        frame=pd.concat([frame,pd.DataFrame([canonicalize(s) for s in frame.smiles])],axis=1)
        if frame.error.notna().any():raise ValueError('Invalid query structures')
        model=joblib.load(root/'final/model.joblib');selection=json.loads((root/'final/selection.json').read_text())['selected']
        output=[]
        for start in range(0,len(frame),args.batch_size):
            part=frame.iloc[start:start+args.batch_size];output.append(pd.DataFrame(dict(CatalogID=part.compound_id.to_numpy(),Score=model.score(part,store,selection['scale']))))
        atomic_csv(root/'batch_predictions.csv',pd.concat(output,ignore_index=True));return


if __name__=='__main__':main()
