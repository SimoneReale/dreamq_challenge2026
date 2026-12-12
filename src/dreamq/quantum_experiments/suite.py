"""Corrected, predeclared multi-representation experiments with resumable jobs."""
from copy import deepcopy
from pathlib import Path
import argparse
import fcntl
import json
import logging
import re
import time

import numpy as np
import pandas as pd
import yaml

from dreamq.utils import digest, file_digest, versions, _merge
from dreamq.residual_quantum_kernel.checkpoints import atomic_json, atomic_csv, completed, mark_complete
from .config import load_config, validate
from .run import run, plan, timestamp

LOG = logging.getLogger(__name__)


def input_hashes(jobs):
    paths = set()
    for job in jobs:
        config = job['config']
        settings = config['quantum_experiments']
        if not settings['synthetic']:
            paths.add(Path(config['data_dir'])/config['data']['labeled']['file'])
        if settings['input']['kind'] in ('clamp', 'embedding'):
            path = Path(settings['input']['input'])
            paths.add(path if path.is_absolute() else Path(config['data_dir']).parent/path)
    return {str(path.resolve()):file_digest(path) for path in sorted(paths)}


def build(path, profile='full', output=None):
    path = Path(path).resolve()
    specification = yaml.safe_load(path.read_text())
    base = load_config(path.parent/specification['base_config'], profile)
    project = Path(base['data_dir']).parent
    root = Path(output).resolve() if output else project/specification['output_dir']
    if not output and profile != 'full':
        root = root.with_name(root.name+'_'+profile.replace('-','_'))
    jobs = []
    for job in specification['jobs']:
        if not re.fullmatch('[a-z][a-z0-9_]*', job['name']):
            raise ValueError('Invalid job name')
        if profile == 'smoke' and job['input']['kind'] in ('clamp','embedding'):
            continue
        config = deepcopy(base)
        settings = _merge(config['quantum_experiments'],job.get('settings',{}))
        config['quantum_experiments']=settings
        if profile!='full' and settings.get('overnight_v4'):
            settings['kernel_landmarks']=min(settings['kernel_landmarks'],16)
        settings['input'] = {**job['input'], 'max_dense_mb':512}
        if settings['input']['kind'] in ('clamp','embedding'):
            settings['input'].update(specification['embedding'])
        if profile == 'smoke':
            settings['input'] = {'kind':'compact','compression':'none','components':8}
        settings['reference']['representation'] = settings['input']
        config['artifact_dir'] = str(root/'runs'/job['name'])
        validate(config)
        jobs.append({'name':job['name'], 'config':config})
    if len({j['name'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate jobs')
    return root, jobs


def summarize(root, jobs):
    tables, contrasts = [], []
    for job in jobs:
        path = Path(job['config']['artifact_dir'])/'results.csv'
        if path.exists():
            table = pd.read_csv(path)
            table.insert(0, 'experiment', job['name'])
            table['input_kind'] = job['config']['quantum_experiments']['input']['kind']
            tables.append(table)
        paired = Path(job['config']['artifact_dir'])/'matched_contrasts.csv'
        if paired.exists():
            table = pd.read_csv(paired)
            table.insert(0, 'experiment', job['name'])
            contrasts.append(table)
    if not tables:
        return
    result = pd.concat(tables, ignore_index=True)
    atomic_csv(root/'results.csv', result)
    means = result.groupby(['experiment','strategy','model'], as_index=False).agg(
        AP=('AP_mean','mean'), **{f'hits@{k}':(f'hits@{k}_mean','mean') for k in jobs[0]['config']['quantum_experiments']['top_k']},
        seeds=('seed','nunique'), completed_folds=('folds','sum'))
    atomic_csv(root/'model_means.csv', means)
    if contrasts:
        atomic_csv(root/'matched_contrasts.csv', pd.concat(contrasts, ignore_index=True))
    settings = jobs[0]['config']['quantum_experiments']
    primary = settings['primary_k']
    version = settings.get('experiment_version', 'v2')
    lines = [f'# Esperimenti quantum {version}', '', f'Aggiornato: {timestamp()}', '',
             'Punteggi grezzi per modelli e selezione. Fusione con scala affine OOF continua.',
             'Ogni riferimento interno è stimato solo su A; nessun dato di B entra nello scaling.',
             'matched_contrasts.csv confronta quantum/product/RBF su ciascuno stesso fold.',
             'Medie entro fold e seed correlati, 39 positivi. Confronto esplorativo.',
             'CLAMP/PMATCH/USRCAT/ELECTRO/SPECTRAL hanno provenienza upstream non verificata.',
             'QAOA resta disponibile nel runner originale; questa matrice approfondisce i metodi predittivi.', '',
             f"Guardia di selezione interna: {settings.get('selection_guard')}. Nessuna garanzia sui test esterni.",
             'Le procedure select_* scelgono il metodo sui soli fold interni; la scelta tra input differenti resta esplorativa.', '',
             f'| Input | Split | Metodo | AP media | Hit@{primary} medi | Seed presenti | Fold completi |',
             '|---|---|---|---:|---:|---:|---:|']
    for _, row in means.iterrows():
        lines.append(f"| {row.experiment} | {row.strategy} | {row.model} | {row.AP:.5f} | {row[f'hits@{primary}']:.2f} | {int(row.seeds)} | {int(row.completed_folds)} |")
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if settings.get('overnight_v4'):
        from .evidence import summarize as summarize_evidence
        summarize_evidence(root,jobs)


def execute(path, profile='full', output=None, check=False, max_hours=None):
    root, jobs = build(path, profile, output)
    root.mkdir(parents=True, exist_ok=True)
    package = Path(__file__).parents[1]
    frozen = {'jobs':jobs, 'inputs':input_hashes(jobs), 'sources':{str(p.relative_to(package)):file_digest(p)
                                    for p in sorted(package.rglob('*.py'))}, 'versions':versions()}
    signature = digest(frozen)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = root/'plan.json'
        if target.exists() and json.loads(target.read_text())['signature'] != signature:
            raise ValueError('Suite differs from frozen plan; use a new output directory')
        if not target.exists():
            atomic_json(target, {'signature':signature, 'created_at':timestamp(), **frozen})
        if completed(root):
            for job in jobs:
                if not completed(job['config']['artifact_dir']):
                    raise ValueError('Suite completion requires every child checkpoint')
            return
        status = {'status':'checking' if check else 'running', 'started_at':timestamp(), 'jobs':{}}
        start = time.monotonic()
        for job in jobs:
            LOG.info('JOB %s', job['name'])
            status['current_job'] = job['name']
            status['jobs'][job['name']] = {'status':'running'}
            atomic_json(root/'status.json', status)
            remaining = None if max_hours is None else max_hours-(time.monotonic()-start)/3600
            if remaining is not None and remaining <= 0:
                status['status'] = 'budget_stopped'
                atomic_json(root/'status.json', status)
                return
            try:
                def progress():
                    summarize(root,jobs)
                    child=json.loads((Path(job['config']['artifact_dir'])/'status.json').read_text())
                    status['jobs'][job['name']]['completed_folds']=sum(v['status']=='complete' for v in child['jobs'].values())
                    status['updated_at']=timestamp()
                    atomic_json(root/'status.json',status)
                run(job['config'], check=check, max_hours=remaining,on_progress=progress)
                done = bool(completed(job['config']['artifact_dir']))
                status['jobs'][job['name']] = {'status':'ready' if check else 'complete' if done else 'budget_stopped'}
                summarize(root, jobs)
                if not check and not done:
                    child=json.loads((Path(job['config']['artifact_dir'])/'status.json').read_text())
                    status['status'] = child.get('status','budget_stopped')
                    status['jobs'][job['name']]['status']=status['status']
                    atomic_json(root/'status.json', status)
                    return
            except BaseException as error:
                status.update(status='failed', reason=str(error), ended_at=timestamp())
                atomic_json(root/'status.json', status)
                raise
            atomic_json(root/'status.json', status)
        status.update(status='ready' if check else 'complete', ended_at=timestamp())
        atomic_json(root/'status.json', status)
        if not check:
            extra=['quantum_evidence.csv','QUANTUM_EVIDENCE.md'] if jobs[0]['config']['quantum_experiments'].get('overnight_v4') else []
            mark_complete(root, extra+['plan.json','status.json','results.csv','model_means.csv','matched_contrasts.csv','REPORT.md']+
                          [f"runs/{j['name']}/complete.json" for j in jobs], jobs=len(jobs), finished_at=timestamp())
        LOG.info('SUITE %s %s', status['status'], root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/quantum_experiments_v2_suite.yaml')
    parser.add_argument('--profile', choices=['full','smoke','real-smoke'], default='full')
    parser.add_argument('--output')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--max-hours', type=float)
    args = parser.parse_args()
    if args.max_hours is not None and (not np.isfinite(args.max_hours) or args.max_hours <= 0):
        parser.error('--max-hours must be positive and finite')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.plan:
        root, jobs = build(args.config, args.profile, args.output)
        print(json.dumps({'output':str(root), 'jobs':[{'name':j['name'], **plan(j['config'])} for j in jobs]}, indent=2))
    else:
        execute(args.config, args.profile, args.output, args.check, args.max_hours)


if __name__ == '__main__':
    main()
