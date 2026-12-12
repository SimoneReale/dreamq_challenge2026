"""Plan, preflight, execute and resume the predeclared representation suite."""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
import pandas as pd
import torch
import yaml
from dreamq.utils import digest, file_digest, seed_all
from .config import load_config
from .checkpoints import atomic_json, atomic_csv, completed


def timestamp():
    return datetime.now(ZoneInfo('Europe/Zagreb')).isoformat(timespec='seconds')


def suite_sources():
    package = Path(__file__).parent
    paths = list(package.glob('*.py'))+[package.parent/name for name in
        ['data.py','features.py','cross_validation.py','metrics.py','model_zoo.py','utils.py','embedding_data.py']]
    return {str(p.relative_to(package.parents[2])):file_digest(p) for p in sorted(paths)}


def build_plan(path, profile='overnight', device=None):
    path = Path(path).resolve()
    specification = yaml.safe_load(path.read_text())
    base = load_config(path.parent/specification['base_config'])
    project = Path(base['data_dir']).parent
    directory_key = {'overnight':'output_dir','smoke':'smoke_output_dir','real-smoke':'real_smoke_output_dir'}[profile]
    output = (project/specification[directory_key]).resolve()
    jobs = []
    for job in specification['jobs']:
        if profile == 'smoke' and job['kind'] == 'clamp':
            continue  # Synthetic IDs are not CLAMP data; never fabricate pretrained vectors.
        config = deepcopy(base)
        q = config['ra_qkl']
        q.update(specification['training'])
        q.update(job.get('overrides',{}))
        q['models'] = job['models']
        q['device'] = device or specification['device']
        q['representation'] = {'kind':job['kind'],'compression':job['compression'],
                               'components':8,'pharm2d_bits':2048,'max_dense_mb':1024}
        if job['kind'] == 'clamp':
            q['representation'].update(specification['embedding'])
        seed = specification['seeds'][job.get('seed_index',0)]
        config.update(seed=seed,threads=specification['threads'],project_root=str(project),
                      artifact_dir=str(output/'runs'/job['name']))
        config['cv'].update(strategies=specification['strategies'],repetitions=1)
        q['bootstrap_samples'] = specification['bootstrap_samples']
        # Complete raw-space RBF controls need bandwidths appropriate to their width.
        if job['compression'] == 'none' and job['kind'] != 'compact':
            width = {'extended':49,'pharm2d':2048,'clamp':768}[job['kind']]
            q['gamma_candidates'] = [factor/width for factor in [1.,4.,16.]]
        if profile != 'overnight':
            config['cv'].update(folds=2,inner_folds=2,strategies=['stratified'] if profile=='smoke' else ['stratified','scaffold'])
            config['threads'] = 1
            q.update(synthetic=profile=='smoke',max_samples=None if profile=='smoke' else 240,
                     teacher_folds=2,calibration_folds=2,meta_splits=1,landmarks=4 if profile=='smoke' else 8,
                     qubits=3,layers=1,alignment_steps=1,bilevel_steps=2,bilevel_min_steps=0,
                     inner_steps=3,refit_steps=6,patience=2,bootstrap_samples=10)
            q['alpha_regularization_candidates'] = [.001,.01]
            q['gamma_candidates'] = [q['gamma_candidates'][0]]
            # Keep 8 components in the test so compression is exercised as specified.
        jobs.append({'name':job['name'],'group':job['group'],'optional':job.get('optional',False),
                     'exploratory':job['kind']=='clamp','config':config})
    return specification,output,jobs


def freeze_plan(output, jobs, specification, profile):
    output.mkdir(parents=True,exist_ok=True)
    plan = {'profile':profile,'jobs':jobs,'specification':specification,'sources':suite_sources()}
    signature = digest(plan)
    path = output/'plan.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if previous['signature'] != signature:
            raise ValueError('Suite source/configuration differs from frozen plan; use a new output directory')
    else:
        atomic_json(path,{'signature':signature,'created_at':timestamp(),**plan})
    configs = output/'configs';configs.mkdir(exist_ok=True)
    for job in jobs:
        (configs/f"{job['name']}.yaml").write_text(yaml.safe_dump(job['config'],sort_keys=False))
    return signature


def validate_device(device, seed):
    from .quantum_feature_map import QuantumFeatureMap
    from .bilevel import outer_objective
    from types import SimpleNamespace
    from .config import load_config
    settings = load_config(Path(__file__).parents[3]/'configs/ra_qkl_improved_smoke.yaml')['ra_qkl']
    settings.update(device=device,inner_steps=2)
    rng = torch.Generator().manual_seed(seed)
    model = QuantumFeatureMap(8,qubits=3,layers=1,seed=seed,device=device)
    tensor = lambda x: torch.as_tensor(x,dtype=torch.float64,device=device)
    task = SimpleNamespace(za=torch.randn(12,8,generator=rng,dtype=torch.float64).to(device),
        zb=torch.randn(6,8,generator=rng,dtype=torch.float64).to(device),
        ya=tensor([0]*8+[1]*4),yb=tensor([0,0,1,0,0,1]),
        offset_a=tensor([-1.]*12),offset_b=tensor([-1.]*6),landmarks=np.array([0,2,8,9]))
    loss,_ = outer_objective(model,task,settings)
    gradients = torch.autograd.grad(loss,tuple(model.parameters()))
    norm = float(sum(g.detach().square().sum() for g in gradients).sqrt())
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('Device preflight failed: missing/nonfinite quantum hypergradient')
    return {'device':device,'outer_loss':float(loss.detach()),'hypergradient_norm':norm}


def preflight(output, jobs):
    from .data import load_labeled, synthetic_frame
    from .run_experiment import development_subset
    from .descriptors import molecular_inputs
    from .representations import representation_inputs, make_transformer
    from .splits import make_splits, groups_for
    report = {'created_at':timestamp(),'jobs':{},'representations':{}}
    validated_inputs, frames, raw_inputs = {}, {}, {}
    failed = {}
    device = None
    for job in jobs:
        print(f'[{timestamp()}] CHECK {job["name"]}',flush=True)
        try:
            config = load_config(output/'configs'/f"{job['name']}.yaml")
            q = config['ra_qkl']
            if device is None:
                seed_all(config['seed'],config['threads'])
                device = validate_device(q['device'],config['seed'])
                report['device'] = device
            key = digest({'synthetic':q['synthetic'],'maximum':q['max_samples'],
                          'representation':q['representation'],'seed':config['seed']})
            if key not in validated_inputs:
                frame_key = digest({'synthetic':q['synthetic'],'maximum':q['max_samples'],
                                    'seed':config['seed'] if q['max_samples'] is not None else None})
                if frame_key not in frames:
                    frame = synthetic_frame() if q['synthetic'] else load_labeled(config)
                    frames[frame_key] = development_subset(frame,q['max_samples'],config['seed'])
                frame = frames[frame_key]
                raw_key = digest({'frame':frame_key,'kind':q['representation']['kind'],
                                  'bits':q['representation'].get('pharm2d_bits'),
                                  'hash':q['representation'].get('trusted_sha256')})
                if raw_key not in raw_inputs:
                    compact = molecular_inputs(frame,config)[1] if q['representation']['kind']=='compact' else None
                    raw_inputs[raw_key] = representation_inputs(frame,config,compact)
                values,info = raw_inputs[raw_key]
                # Exact nested teacher/calibration feasibility with the actual model seeds.
                y = frame.label.to_numpy()
                def check_teacher(indices,groups,teacher_seed):
                    teacher,_ = make_splits(y[indices],groups[indices],q['teacher_folds'],teacher_seed)
                    for teacher_fold,(t,_) in enumerate(teacher):
                        make_splits(y[indices[t]],groups[indices[t]],q['calibration_folds'],teacher_seed+teacher_fold)
                    make_splits(y[indices],groups[indices],q['calibration_folds'],teacher_seed)
                for strategy in config['cv']['strategies']:
                    groups = groups_for(frame,strategy)
                    splits,_ = make_splits(y,groups,config['cv']['folds'],config['seed'])
                    for fold,(outer_train,_) in enumerate(splits):
                        fold_seed=config['seed']+97*fold
                        check_teacher(outer_train,groups,fold_seed)
                        meta,_ = make_splits(y[outer_train],groups[outer_train],config['cv']['inner_folds'],fold_seed)
                        if q['meta_splits']>len(meta):
                            raise ValueError('Requested meta splits exceed feasible folds')
                        for task_index,(inner_a,_) in enumerate(meta[:q['meta_splits']]):
                            check_teacher(outer_train[inner_a],groups,fold_seed+31*task_index)
                        transformed = make_transformer(q,config['seed']).fit(values[outer_train])
                        z = transformed.transform(values[outer_train[:8]])
                        if not np.isfinite(z).all():
                            raise ValueError('Nonfinite representation after training-fitted transform')
                validated_inputs[key] = info
            report['representations'][key] = validated_inputs[key]
            report['jobs'][job['name']] = {'status':'ready','exploratory':job['exploratory']}
            print(f'[{timestamp()}] READY {job["name"]}',flush=True)
        except Exception as error:
            failed[job['name']] = str(error)
            report['jobs'][job['name']] = {'status':'failed','reason':str(error),'optional':job['optional']}
    atomic_json(output/'preflight.json',report)
    required = [job['name'] for job in jobs if job['name'] in failed and not job['optional']]
    if required:
        raise ValueError(f'Required jobs failed preflight: {required}; see {output / "preflight.json"}')
    return failed


def summarize(output, jobs, statuses):
    tables,folds,updates = [],[],[]
    for job in jobs:
        root = Path(job['config']['artifact_dir'])
        if not (root/'results.csv').exists() or not (root/'complete.json').exists():
            continue
        table = pd.read_csv(root/'results.csv')
        table.insert(0,'experiment',job['name']);table.insert(1,'group',job['group'])
        table['seed'] = job['config']['seed'];table['exploratory_representation'] = job['exploratory']
        table['representation'] = job['config']['ra_qkl']['representation']['kind']
        table['compression'] = job['config']['ra_qkl']['representation']['compression']
        for strategy,part in table.groupby('strategy'):
            reference = part[part.model=='M0'].iloc[0].AP
            table.loc[part.index,'delta_AP_teacher'] = part.AP-reference
        tables.append(table)
        for strategy in job['config']['cv']['strategies']:
            path=root/strategy/'fold_metrics.csv'
            if path.exists():
                f=pd.read_csv(path);f['experiment']=job['name'];f['strategy']=strategy;folds.append(f)
            for path in (root/strategy).glob('fold_*/M*/refit_audit.json'):
                audit=json.loads(path.read_text()); selection=audit.get('bilevel_selection')
                if selection:
                    updates.append({'experiment':job['name'],'strategy':strategy,'fold':path.parents[1].name,
                                    'model':path.parent.name,**selection})
    if tables:
        result=pd.concat(tables,ignore_index=True)
        atomic_csv(output/'results.csv',result)
        atomic_csv(output/'contrasts.csv',suite_contrasts(result))
        atomic_csv(output/'fold_metrics.csv',pd.concat(folds,ignore_index=True))
        atomic_csv(output/'bilevel_selection.csv',pd.DataFrame(updates))
        lines=['# Risultati suite RA-QKL notturna','',f'Aggiornato: {timestamp()}','',
               'Confronto esplorativo. Ogni AP deriva dai propri outer-test; nessun vincitore viene rifittato automaticamente.',
               'CLAMP è esplorativo; il suo pretraining upstream non è completamente documentato.',
               'I confronti predefiniti fra modelli e fra input completi/compressi sono in contrasts.csv.',
               'Confrontare esperimenti soltanto a parità di seed e strategia. Le repliche non sono test indipendenti.',
               '', '| Esperimento | Seed | Split | Modello | AP | ΔAP teacher | Hit@50 | Hit@100 |',
               '|---|---:|---|---|---:|---:|---:|---:|']
        for _,row in result.sort_values(['seed','strategy','experiment','model']).iterrows():
            lines.append(f"| {row.experiment} | {row.seed} | {row.strategy} | {row.model} | {row.AP:.6f} | {row.delta_AP_teacher:+.6f} | {row['hits@50']:.0f} | {row['hits@100']:.0f} |")
        lines += ['', '## Stato dei run','']+[f"- {name}: {value['status']}" for name,value in statuses.items()]
        (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
        plot_suite(result,output)
    atomic_json(output/'status.json',{'updated_at':timestamp(),'jobs':statuses})
    if not tables:
        (output/'REPORT.md').write_text('# Suite RA-QKL\n\n'+f'Aggiornato: {timestamp()}\n\n'+
            '\n'.join(f"- {name}: {value['status']}" for name,value in statuses.items())+'\n')


def suite_contrasts(result):
    rows=[]
    def add(a,b,kind):
        rows.append({'contrast':kind,'experiment':a.experiment,'reference_experiment':b.experiment,
                     'strategy':a.strategy,'seed':int(a.seed),'model':a.model,'reference_model':b.model,
                     'delta_AP':a.AP-b.AP,'delta_mean_fold_AP':a.fold_AP_mean-b.fold_AP_mean,
                     'delta_hits_50':a['hits@50']-b['hits@50'],'delta_hits_100':a['hits@100']-b['hits@100'],
                     'delta_brier':a.brier-b.brier})
    pairs=[('M1','M0','RBF_vs_teacher'),('M2','M1','fixed_quantum_vs_same_input_RBF'),
           ('M3','M2','residual_alignment'),('M4','M2','bilevel'),('M5','M3','bilevel_after_alignment'),
           ('M5','M4','alignment_before_bilevel'),('M3','M6','residual_vs_label_alignment')]
    for _,part in result.groupby(['experiment','strategy','seed']):
        for a,b,kind in pairs:
            left,right=part[part.model==a],part[part.model==b]
            if len(left) and len(right):add(left.iloc[0],right.iloc[0],kind)
    for _,row in result[(result.model=='M1')&(result.compression!='none')].iterrows():
        full=result[(result.model=='M1')&(result.representation==row.representation)&
                    (result.compression=='none')&(result.seed==row.seed)&(result.strategy==row.strategy)]
        if len(full)==1:add(row,full.iloc[0],'compressed_RBF_vs_full_RBF')
    for experiment,reference in {'pharm_rank':'pharm_svd8','pharm_strong_anchor':'pharm_svd8',
                                 'extended_rank':'extended_pca8'}.items():
        for _,row in result[(result.experiment==experiment)&(result.model=='M4')].iterrows():
            other=result[(result.experiment==reference)&(result.model=='M4')&
                         (result.seed==row.seed)&(result.strategy==row.strategy)]
            if len(other)==1:add(row,other.iloc[0],'optimization_variant')
    return pd.DataFrame(rows)


def plot_suite(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(16,6))
    for ax,strategy in zip(axes,['stratified','scaffold']):
        part=result[(result.strategy==strategy)&(result.model!='M0')]
        for model,group in part.groupby('model'):
            ax.scatter(group.experiment,group.delta_AP_teacher,label=model,s=30)
        ax.axhline(0,c='gray',lw=.8);ax.tick_params(axis='x',rotation=75)
        ax.set(title=strategy,ylabel='AP - teacher')
        if len(part): ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)


def execute(output, jobs, failed, max_hours=None):
    logs=output/'logs';logs.mkdir(exist_ok=True)
    statuses={job['name']:{'status':'pending'} for job in jobs};started=time.monotonic(); interrupted=False
    expected_sources=json.loads((output/'plan.json').read_text())['sources']
    for job in jobs:
        if suite_sources()!=expected_sources:
            raise ValueError('Suite sources changed during execution; use a new output directory')
        name=job['name']
        if name in failed:
            statuses[name]={'status':'preflight_failed','reason':failed[name]};continue
        if max_hours is not None and time.monotonic()-started >= max_hours*3600:
            statuses[name]={'status':'pending_time_budget'};continue
        config_path=output/'configs'/f'{name}.yaml'
        root=Path(job['config']['artifact_dir'])
        statuses[name]={'status':'running','started_at':timestamp()}
        atomic_json(output/'status.json',{'updated_at':timestamp(),'jobs':statuses})
        print(f'[{timestamp()}] RUN {name}; log: {logs / (name+".log")}',flush=True)
        with (logs/f'{name}.log').open('a',buffering=1) as log:
            log.write(f'\n[{timestamp()}] Launch/resume {name}\n')
            environment=os.environ.copy();environment.setdefault('MPLCONFIGDIR',str(output/'matplotlib'))
            environment.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
            environment['OMP_NUM_THREADS']=str(job['config']['threads'])
            environment['OPENBLAS_NUM_THREADS']=str(job['config']['threads'])
            project=Path(__file__).parents[3]
            environment['PYTHONPATH']=str(project/'src')+os.pathsep+environment.get('PYTHONPATH','')
            process=subprocess.Popen([sys.executable,'-u','-m','dreamq.residual_quantum_kernel.run_experiment',
                                      '--config',str(config_path)],cwd=project,stdout=log,stderr=subprocess.STDOUT,
                                     env=environment,start_new_session=True)
            try:
                code=process.wait()
            except KeyboardInterrupt:
                os.killpg(process.pid,signal.SIGINT)
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()
                statuses[name].update(status='interrupted',ended_at=timestamp());interrupted=True
                summarize(output,jobs,statuses);break
        if suite_sources()!=expected_sources:
            statuses[name].update(status='source_changed',ended_at=timestamp())
            summarize(output,jobs,statuses)
            raise ValueError('Suite sources changed while the child was running; stopping')
        statuses[name].update(status='complete' if code==0 and completed(root) else 'failed',
                              returncode=code,ended_at=timestamp())
        summarize(output,jobs,statuses)
        print(f'[{timestamp()}] {name}: {statuses[name]["status"]}',flush=True)
    summarize(output,jobs,statuses)
    if all(value['status']=='complete' for value in statuses.values()):
        from .checkpoints import mark_complete
        mark_complete(output,['results.csv','status.json','REPORT.md'],jobs=len(jobs),finished_at=timestamp())
    if interrupted:
        return 130
    return 1 if any(v['status'] in ('failed','preflight_failed') for v in statuses.values()) else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/ra_qkl_overnight.yaml')
    parser.add_argument('--profile',choices=['overnight','smoke','real-smoke'],default='overnight')
    parser.add_argument('--device',choices=['cpu','cuda','auto'])
    parser.add_argument('--plan',action='store_true',help='Display plan without writing outputs or running models')
    parser.add_argument('--check',action='store_true',help='Validate/cache inputs and device, without fitting experiments')
    parser.add_argument('--max-hours',type=float,help='Stop starting new jobs after this duration; current job finishes')
    args=parser.parse_args()
    specification,output,jobs=build_plan(args.config,args.profile,args.device)
    if args.plan:
        print(f'Output: {output}\nJobs: {len(jobs)}')
        for job in jobs:
            q=job['config']['ra_qkl'];print(job['name'],q['representation'],q['models'],'seed',job['config']['seed'])
        return
    output.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(output/'matplotlib'))
    with (output/'.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another process owns this suite output directory')
        freeze_plan(output,jobs,specification,args.profile)
        signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        if completed(output):
            print(f'Suite already complete: {output / "REPORT.md"}');return
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=jobs[0]['config']['threads']):
            failed=preflight(output,jobs)
        if args.check:
            print(f'Preflight complete: {output / "preflight.json"}');return
        raise SystemExit(execute(output,jobs,failed,args.max_hours))


if __name__=='__main__':
    main()
