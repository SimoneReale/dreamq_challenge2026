"""Execute four quantum experiment families with nested, group-safe validation."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import fcntl
import json
import logging
import os
import time
import uuid
import shutil
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dreamq.utils import digest, file_digest, seed_all, versions
from dreamq.residual_quantum_kernel.checkpoints import atomic_json, atomic_csv, completed, mark_complete
from dreamq.residual_quantum_kernel.data import load_labeled, synthetic_frame
from dreamq.residual_quantum_kernel.descriptors import molecular_inputs
from dreamq.residual_quantum_kernel.representations import make_transformer
from dreamq.residual_quantum_kernel.run_experiment import development_subset
from dreamq.residual_quantum_kernel.splits import fold_assignments, groups_for, make_splits
from dreamq.residual_quantum_kernel.tanimoto import tanimoto_kernel
from .config import load_config
from .features import graph_inputs, FrozenBank
from .models import configured_models, subset
from .inputs import representation
from .portfolio import select_portfolios, qaoa_distribution
from .reporting import summarize, export_pooled
from .validation import train_fold, ranking_metrics, policies

LOG = logging.getLogger(__name__)


@lru_cache(maxsize=1024)
def _feasible_splits(labels, groups, folds, seed, attempts):
    return make_splits(np.asarray(labels), np.asarray(groups), folds, seed, attempts)


def checked_splits(labels, groups, folds, seed, attempts=30):
    # Validation-only memoization, keyed by the entire labeled grouping. Useful
    # across representations of precisely the same population, never across labels.
    return _feasible_splits(tuple(labels), tuple(groups), folds, seed, attempts)


def timestamp():
    return datetime.now(ZoneInfo('Europe/Zagreb')).isoformat(timespec='seconds')


def plan(config):
    s = config['quantum_experiments']
    from .new_models import NEW_METHODS
    newer = bool(set(configured_models(s)) & set(NEW_METHODS))
    families = (['shortlist_reranking', 'fidelity_kernels', 'pairwise_ranking',
                 'additive_residuals', 'full_input_controls'] if newer else
                ['shortlist_reranking', 'frozen_circuit_banks', 'molecular_graph_walks', 'local_qaoa_portfolios'])
    portfolio = s['portfolio'].get('enabled', True)
    if s.get('encoding_v3'):
        families += ['matched_linear_angle_inputs', 'anchored_amplitude_encodings', 'inner_method_selection']
    if s.get('overnight_v4'):
        families += ['weak_phase_controls','projected_pauli_kernels','residual_alignment_learning','kernel_mixtures']
    return {'profile':s['profile'], 'output':config['artifact_dir'], 'seeds':s['seeds'],
            'strategies':config['cv']['strategies'], 'requested_outer_folds':config['cv']['folds'],
            'models':list(configured_models(s))+list(policies(s))+list(s.get('selectors', {})),
            'selection_guard':s.get('selection_guard'), 'selectors':s.get('selectors', {}),
            'encoding_v3':s.get('encoding_v3'),
            'overnight_v4':s.get('overnight_v4'), 'selector_rules':s.get('selector_rules',{}),
            'score_protocol':s['score_protocol'], 'input':s['input'],
            'families':families,
            'portfolio_solvers':['score', 'greedy', 'annealing', 'exact', 'qaoa'] if portfolio else [],
            'portfolio_max_variables':2*s['portfolio']['swap_size'],
            'backend':'CPU exact statevector simulations; finite shots for QAOA; no QPU',
            'primary_metric':f'within-fold hits@{s["primary_k"]}',
            'development':s['synthetic'] or s['max_samples'] is not None}


def freeze(root, config):
    package = Path(__file__).parents[1]
    sources = {str(path.relative_to(package)):file_digest(path) for path in sorted(package.rglob('*.py'))}
    s = config['quantum_experiments']
    source = Path(config['data_dir'])/config['data']['labeled']['file']
    signature_data = {'config':config, 'sources':sources, 'versions':versions(),
                      'labeled_sha256':None if s['synthetic'] else file_digest(source)}
    if s['input']['kind'] in ('clamp', 'embedding'):
        embedding = Path(s['input']['input'])
        if not embedding.is_absolute():
            embedding = Path(config['data_dir']).parent/embedding
        embedding_hash = file_digest(embedding)
        if embedding_hash != s['input']['trusted_sha256']:
            raise ValueError('CLAMP input differs from the provenance-confirmed SHA256')
        signature_data['embedding_sha256'] = embedding_hash
    signature = digest(signature_data)
    target = root/'plan.json'
    if target.exists():
        if json.loads(target.read_text())['signature'] != signature:
            raise ValueError('Source/config/data/version differs from frozen plan; choose a new output directory')
    else:
        atomic_json(target, {'signature':signature, 'created_at':timestamp(),
                             'plan':plan(config), **signature_data})
    return signature


def load_inputs(config):
    settings = config['quantum_experiments']
    frame = synthetic_frame() if settings['synthetic'] else load_labeled(config)
    # Fixed population across all seeds, so seed sensitivity is not subset sensitivity.
    frame = development_subset(frame, settings['max_samples'], settings['seeds'][0])
    fingerprints, compact = molecular_inputs(frame, config)
    raw, info = representation(frame, config, fingerprints, compact)
    graphs = graph_inputs(frame, settings['graph'], config['cache_dir']) if any(
        name.startswith('walk_') for name in configured_models(settings)) else {}
    return frame, {'fingerprints':fingerprints, 'compact':compact, 'input':raw,
                   **{f'walk_{key}':value for key, value in graphs.items()}}, info


def preflight(root, config, frame, data, info):
    settings = config['quantum_experiments']
    y = frame.label.to_numpy()
    report = {'created_at':timestamp(), 'rows':len(frame), 'positives':int(y.sum()),
              'representation':info, 'splits':[], 'status':'ready'}
    for seed in settings['seeds']:
        current = deepcopy(config); current['seed'] = seed
        for strategy in config['cv']['strategies']:
            LOG.info('PREFLIGHT seed=%d split=%s input=%s compression=%s', seed, strategy,
                     settings['input']['kind'], settings['input']['compression'])
            assignments, split_info, signature = fold_assignments(frame, strategy, current,
                                                                   root/f'seed_{seed}'/'folds')
            groups = groups_for(frame, strategy)
            def check_teacher(indices, teacher_seed):
                count = settings['teacher']['calibration_folds']
                splits, _ = checked_splits(y[indices], groups[indices], count, teacher_seed)
                for number, (t, _) in enumerate(splits):
                    checked_splits(y[indices[t]], groups[indices[t]], count, teacher_seed+number)
            for fold, part in assignments.groupby('fold'):
                valid = part.row_index.to_numpy()
                train = np.setdiff1d(np.arange(len(frame)), valid)
                fseed = seed+97*int(fold)
                inner, inner_info = checked_splits(y[train], groups[train], config['cv']['inner_folds'],
                                                fseed, config['cv']['split_attempts'])
                check_teacher(train, fseed)
                for number, (a, _) in enumerate(inner):
                    inner_seed = fseed+97*number
                    check_teacher(train[a], inner_seed)
                    normalization, _ = checked_splits(y[train[a]], groups[train[a]], settings['normalization_folds'], inner_seed+7919)
                    if settings['input']['compression'] != 'none' and settings['input']['components'] >= min(
                            min(len(t) for t,_ in normalization), data['input'].shape[1]):
                        raise ValueError('Compression exceeds the smallest training-only normalization partition')
                    # Test actual smallest preprocessing fits, including CLAMP PCA.
                    transform = make_transformer({'representation':settings['input']}, fseed).fit(data['input'][train[a]])
                    if settings.get('encoding_v3'):
                        required = max(1, int(np.ceil(np.log2(transform.output_dimensions_+1))))
                        if settings.get('overnight_v4') and required<3:
                            raise ValueError('Overnight learned maps require at least three qubits')
                        if required > settings['encoding_v3']['max_qubits']:
                            raise ValueError(f'Amplitude encoding requires {required} qubits; increase budget or reduce input')
                    if not np.isfinite(transform.transform(data['input'][train[a[:3]]])).all():
                        raise ValueError('Nonfinite training-fitted transform')
                report['splits'].append({'seed':seed, 'strategy':strategy, 'fold':int(fold),
                                         'train':len(train), 'test':len(valid), 'signature':signature,
                                         'outer_split_info':split_info, 'inner_split_info':inner_info})
    bank = FrozenBank('quantum', 3, {**settings['bank'], 'qubits':3, 'feature_budget':12}, settings['seeds'][0])
    if not np.isfinite(bank.transform(np.zeros((2, 3)))).all():
        raise ValueError('Nonfinite frozen circuit preflight')
    _, probabilities = qaoa_distribution(np.array([.2, .4]), np.zeros((2, 2)), 1, .4, .3)
    report['qaoa_probability_sum'] = float(probabilities.sum())
    from .fidelity import QuantumStates, fidelity
    state_map = QuantumStates(3, qubits=3, layers=2, seed=settings['seeds'][0])
    states = state_map.transform(np.array([[.1,.2,.3], [.4,.2,.5]]))
    if not np.allclose(np.sum(abs(states)**2, axis=1), 1.) or not np.allclose(np.diag(fidelity(states,states)),1.):
        raise ValueError('Fidelity statevector preflight failed')
    report['fidelity_state_norm'] = np.sum(abs(states)**2, axis=1).tolist()
    atomic_json(root/'preflight.json', report)
    return report


def portfolio_outputs(bundle_scores, fingerprints, frame, settings, seed):
    p = settings['portfolio']
    if not p.get('enabled', True):
        return [], [], []
    similarity = tanimoto_kernel(fingerprints, fingerprints)
    ids, entities = frame.compound_id.to_numpy(), frame.structure_id.to_numpy()
    y = frame.label.to_numpy()
    metrics, selections, audits = [], [], []
    for base in p['bases']:
        for budget in p['budgets']:
            for diversity in p['diversity_weights']:
                chosen, audit = select_portfolios(bundle_scores[base], similarity, ids, entities,
                                                   budget, diversity, p, seed)
                audits.append({'base':base, 'budget':budget, 'diversity':diversity, **audit})
                for solver, indices in chosen.items():
                    pairwise = similarity[np.ix_(indices, indices)]
                    count = len(indices)
                    hits = int(y[indices].sum())
                    metrics.append({'base':base, 'budget':budget, 'diversity':diversity,
                                    'solver':solver, 'effective_budget':count,
                                    'budget_reduced':count < budget, 'hits':hits,
                                    'precision':hits/count if count else None,
                                    'recall':hits/int(y.sum()) if y.sum() else None,
                                    'unique_scaffolds':frame.iloc[indices].scaffold.nunique(),
                                    'mean_pairwise_tanimoto':float(np.triu(pairwise, 1).sum()/(count*(count-1)/2)) if count > 1 else 0.,
                                    **audit['solver_audit'].get(solver, {'reward':None, 'optimality_gap':None})})
                    selections.extend({'base':base, 'budget':budget, 'diversity':diversity,
                                       'solver':solver, 'compound_id':str(ids[i]),
                                       'structure_id':str(entities[i])} for i in indices)
    return metrics, selections, audits


def run(config, check=False, max_hours=None, on_progress=None):
    root = Path(config['artifact_dir']); root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    settings = config['quantum_experiments']
    with threadpool_limits(limits=config['threads']), (root/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another experiment suite holds this output lock') from error
        signature = freeze(root, config)
        if completed(root):
            LOG.info('Suite already complete: %s', root)
            return pd.read_csv(root/'results.csv')
        seed_all(settings['seeds'][0], config['threads'])
        LOG.info('Loading molecular inputs and frozen graph dynamics')
        frame, data, info = load_inputs(config)
        preflight(root, config, frame, data, info)
        if check:
            return None
        y = frame.label.to_numpy()
        status = {'started_at':timestamp(), 'signature':signature, 'jobs':{}, 'status':'running'}
        for seed in settings['seeds']:
            current = deepcopy(config); current['seed'] = seed
            for strategy in config['cv']['strategies']:
                assignments, _, _ = fold_assignments(frame, strategy, current, root/f'seed_{seed}'/'folds')
                groups = groups_for(frame, strategy)
                for fold, part in assignments.groupby('fold'):
                    key = f'{seed}/{strategy}/{fold}'
                    directory = root/f'seed_{seed}'/strategy/f'fold_{fold}'
                    directory.mkdir(parents=True, exist_ok=True)
                    if completed(directory):
                        status['jobs'][key] = {'status':'complete', 'reused':True}
                        continue
                    minimum=settings.get('minimum_free_gb',0)*1024**3
                    if shutil.disk_usage(root).free < minimum:
                        status.update(status='storage_stopped',reason='free disk space below configured floor',updated_at=timestamp())
                        atomic_json(root/'status.json',status)
                        summarize(root,config)
                        return None
                    if max_hours is not None and time.monotonic()-started >= max_hours*3600:
                        status.update(status='budget_stopped', updated_at=timestamp())
                        atomic_json(root/'status.json', status)
                        summarize(root, config)
                        return None
                    status['jobs'][key] = {'status':'running', 'started_at':timestamp()}
                    atomic_json(root/'status.json', status)
                    try:
                        test = part.row_index.to_numpy()
                        train = np.setdiff1d(np.arange(len(frame)), test)
                        fold_seed = seed+97*int(fold)
                        freeze(root, config)
                        LOG.info('START %s train=%d test=%d', key, len(train), len(test))
                        seed_all(fold_seed, config['threads'])
                        bundle, audit = train_fold(subset(data, train), y[train], groups[train], train,
                                                   frame.iloc[train].compound_id.to_numpy(), config, fold_seed)
                        scores = bundle.score(subset(data, test), frame.iloc[test].compound_id.to_numpy())
                        predictions, metrics = [], []
                        for name, values in scores.items():
                            if not np.isfinite(values).all():
                                raise ValueError(f'Nonfinite predictions: {name}')
                            metrics.append({'seed':seed, 'strategy':strategy, 'fold':int(fold), 'model':name,
                                            **ranking_metrics(y[test], values, frame.iloc[test].compound_id.to_numpy(), settings['top_k'])})
                            predictions.extend({'row_index':int(row), 'compound_id':str(frame.iloc[row].compound_id),
                                                'structure_id':frame.iloc[row].structure_id,
                                                'scaffold':frame.iloc[row].scaffold, 'label':int(y[row]),
                                                'model':name, 'score':float(values[i]), 'seed':seed,
                                                'strategy':strategy, 'fold':int(fold)} for i, row in enumerate(test))
                        pmetrics, selections, paudits = portfolio_outputs(scores, data['fingerprints'][test],
                                                                           frame.iloc[test], settings, fold_seed)
                        for row in pmetrics:
                            row.update(seed=seed, strategy=strategy, fold=int(fold))
                        compressed=settings.get('compress_predictions',False)
                        prediction_file='predictions.csv.gz' if compressed else 'predictions.csv'
                        atomic_csv(directory/prediction_file,pd.DataFrame(predictions),compression='gzip' if compressed else None)
                        atomic_csv(directory/'metrics.csv', pd.DataFrame(metrics))
                        atomic_csv(directory/'portfolio_metrics.csv', pd.DataFrame(pmetrics) if pmetrics else pd.DataFrame(columns=['base','solver','seed','strategy','fold']))
                        atomic_csv(directory/'portfolio_selections.csv', pd.DataFrame(selections) if selections else pd.DataFrame(columns=['base','solver','compound_id']))
                        atomic_json(directory/'selection_audit.json', {**audit, 'outer_test':test})
                        atomic_json(directory/'selection_summary.json', {
                            'selectors':{name:record['selected']['model'] for name,record in audit.get('selectors', {}).items()},
                            'selector_active_ZZ':{name:record['selected']['active_ZZ'] for name,record in audit.get('selectors', {}).items()},
                            'quantum_activity':audit.get('quantum_activity',{}),
                            'C':{name:record['selected']['C'] for name,record in audit['primitive_selection'].items()},
                            'weights':{name:record['selected']['weight'] for name,record in audit['reranking_selection'].items()},
                            'guard':settings.get('selection_guard')})
                        atomic_json(directory/'portfolio_audit.json', paudits)
                        temporary = directory/f'models.{os.getpid()}.{uuid.uuid4().hex}.tmp'
                        joblib.dump(bundle, temporary, compress=3)
                        temporary.replace(directory/'models.joblib')
                        freeze(root, config)
                        mark_complete(directory, [prediction_file, 'metrics.csv', 'portfolio_metrics.csv',
                                                  'portfolio_selections.csv', 'selection_audit.json',
                                                  'portfolio_audit.json', 'selection_summary.json', 'models.joblib'], rows=len(test))
                        status['jobs'][key].update(status='complete', ended_at=timestamp())
                        atomic_json(root/'status.json', status)
                        summarize(root, config)
                        if on_progress is not None:
                            on_progress()
                        LOG.info('COMPLETE %s', key)
                    except BaseException as error:
                        status['jobs'][key].update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                                                   reason=str(error), ended_at=timestamp())
                        status.update(status=status['jobs'][key]['status'], updated_at=timestamp())
                        atomic_json(root/'status.json', status)
                        raise
                export_pooled(root, config, seed, strategy, len(frame))
        summarize(root, config)
        freeze(root, config)
        status.update(status='complete', ended_at=timestamp())
        atomic_json(root/'status.json', status)
        files = ['results.csv', 'fold_metrics.csv', 'pooled_metrics.csv', 'contrasts.csv', 'matched_contrasts.csv', 'selector_choices.csv', 'quantum_activity.csv',
                 'portfolio_metrics.csv', 'REPORT.md', 'status.json', 'plan.json', 'preflight.json']
        # Root resume checks all persisted models, predictions and fold markers too.
        files += [str(p.relative_to(root)) for p in sorted(root.glob('seed_*/**/*'))
                  if p.is_file() and (p.suffix in ('.csv', '.json', '.joblib') or p.name.endswith('.csv.gz'))]
        mark_complete(root, files, finished_at=timestamp(), jobs=len(status['jobs']))
        LOG.info('ALL EXPERIMENTS COMPLETE %s', root)
        return pd.read_csv(root/'results.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/quantum_experiments.yaml')
    parser.add_argument('--profile', choices=['full', 'smoke', 'real-smoke'], default='full')
    parser.add_argument('--output', help='Isolated output directory (also used for resume)')
    parser.add_argument('--plan', action='store_true', help='Print plan without writing/training')
    parser.add_argument('--check', action='store_true', help='Validate inputs, nested splits and simulators')
    parser.add_argument('--max-hours', type=float, help='Stop between completed folds after this budget')
    args = parser.parse_args()
    if args.max_hours is not None and (not np.isfinite(args.max_hours) or args.max_hours <= 0):
        parser.error('--max-hours must be positive and finite')
    config = load_config(args.config, args.profile, args.output)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.plan:
        print(json.dumps(plan(config), indent=2))
    else:
        run(config, args.check, args.max_hours)


if __name__ == '__main__':
    main()
