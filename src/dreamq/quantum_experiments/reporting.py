"""Paired conditional uncertainty, fold summaries and separate portfolio metrics."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from dreamq.residual_quantum_kernel.checkpoints import atomic_csv, completed
from .validation import ranking_metrics

MATCHED_PAIRS = [('quantum_fidelity','product_fidelity'), ('quantum_fidelity','nystrom_rbf'),
                 ('quantum_rank','product_rank'), ('quantum_rank','rbf_rank'),
                 ('residual_quantum_fidelity','residual_nystrom_rbf')]
MATCHED_PAIRS += [('quantum_phase','amplitude_control'), ('quantum_phase','local_phase'),
                  ('quantum_phase','coordinate_rbf'), ('residual_quantum_phase','residual_amplitude_control'),
                  ('residual_quantum_phase','residual_local_phase'), ('residual_quantum_phase','residual_coordinate_rbf'),
                  ('angle_coordinates','linear_coordinates'), ('coordinate_rbf','nystrom_rbf'),
                  ('select_quantum','select_classical'), ('select_all','teacher')]
for strength in ('000','003','010','030'):
    MATCHED_PAIRS += [(f'residual_weak_zz_{strength}',f'residual_weak_local_{strength}'),
                      (f'residual_weak_zz_{strength}','residual_amplitude_control')]
MATCHED_PAIRS += [('residual_projected_zz','residual_projected_local'),
                 ('residual_projected_zz','residual_projected_amp'),
                 ('residual_projected_zz','residual_amplitude_control'),
                 ('residual_mix_zz','residual_mix_local'), ('residual_mix_zz','residual_mix_rbf'),
                 ('residual_mix_zz','residual_amplitude_control'),
                 ('residual_learned_zz','residual_learned_local'),
                 ('residual_learned_zz','residual_learned_metric'),
                 ('residual_learned_zz','residual_amplitude_control'),
                 ('residual_learned_projected_zz','residual_learned_projected_metric'),
                 ('residual_learned_projected_zz','residual_learned_projected_local'),
                 ('residual_learned_projected_zz','residual_amplitude_control'),
                 ('select_weak_zz','select_weak_local'), ('select_weak_zz','residual_amplitude_control'),
                 ('select_learned_zz','select_learned_control'),
                 ('select_learned_zz','residual_amplitude_control')]
for model in [*[f'residual_weak_zz_{s}' for s in ('000','003','010','030')],
              'residual_projected_zz','residual_mix_zz','residual_learned_zz',
              'residual_learned_projected_zz','select_weak_zz','select_learned_zz']:
    MATCHED_PAIRS.append((model,'teacher'))


def paired_intervals(predictions, strategy, reference, samples, seed):
    baseline = predictions[predictions.model == reference].sort_values('row_index')
    column = 'scaffold' if strategy == 'scaffold' else 'structure_id'
    groups = baseline[column].to_numpy()
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == group) for group in unique]
    y = baseline.label.to_numpy()
    scores = {name:part.sort_values('row_index').score.to_numpy()
              for name, part in predictions.groupby('model')}
    deltas = {name:[] for name in scores}
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        indices = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[indices])) != 2:
            continue
        value = average_precision_score(y[indices], scores[reference][indices])
        for name in scores:
            deltas[name].append(average_precision_score(y[indices], scores[name][indices])-value)
    return {name:{'delta_AP_low':float(np.quantile(values, .025)) if values else None,
                  'delta_AP_high':float(np.quantile(values, .975)) if values else None,
                  'valid_replicates':len(values)} for name, values in deltas.items()}


def summarize(root, config):
    paths = [p for p in sorted(root.glob('seed_*/**/fold_*/metrics.csv')) if completed(p.parent)]
    if not paths:
        return
    folds = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    atomic_csv(root/'fold_metrics.csv', folds)
    choices, activity = [], []
    for path in paths:
        summary = path.parent/'selection_summary.json'
        if summary.exists():
            selection = json.loads(summary.read_text())
            for name,active in selection.get('quantum_activity',{}).items():
                activity.append({'seed':int(path.parents[2].name.split('_')[1]),
                    'strategy':path.parents[1].name,'fold':int(path.parent.name.split('_')[1]),
                    'model':name,'active_ZZ':active})
            for name, chosen in selection.get('selectors', {}).items():
                choices.append({'seed':int(path.parents[2].name.split('_')[1]),
                                'strategy':path.parents[1].name, 'fold':int(path.parent.name.split('_')[1]),
                                'selector':name, 'selected_model':chosen,
                                'active_ZZ':selection.get('selector_active_ZZ', {}).get(name,False)})
    atomic_csv(root/'selector_choices.csv', pd.DataFrame(choices, columns=[
        'seed','strategy','fold','selector','selected_model','active_ZZ']))
    atomic_csv(root/'quantum_activity.csv',pd.DataFrame(activity,columns=['seed','strategy','fold','model','active_ZZ']))
    # Each row compares equal folds/seed/strategy, never independent repetitions.
    paired = []
    for (seed, strategy, fold), part in folds.groupby(['seed', 'strategy', 'fold']):
        for reference in ('teacher', 'residual_rbf'):
            base = part[part.model == reference].iloc[0]
            for _, row in part.iterrows():
                paired.append({'seed':seed, 'strategy':strategy, 'fold':fold, 'model':row.model,
                               'reference':reference, 'delta_AP':row.AP-base.AP,
                               **{f'delta_hits@{k}':row[f'hits@{k}']-base[f'hits@{k}']
                                  for k in config['quantum_experiments']['top_k']}})
    atomic_csv(root/'contrasts.csv', pd.DataFrame(paired))
    matched = []
    for (seed, strategy, fold), part in folds.groupby(['seed', 'strategy', 'fold']):
        scores = part.set_index('model')
        for model, reference in MATCHED_PAIRS:
            if model in scores.index and reference in scores.index:
                matched.append({'seed':seed, 'strategy':strategy, 'fold':fold,
                                'model':model, 'reference':reference,
                                'delta_AP':scores.loc[model, 'AP']-scores.loc[reference, 'AP'],
                                **{f'delta_hits@{k}':scores.loc[model, f'hits@{k}']-scores.loc[reference, f'hits@{k}']
                                   for k in config['quantum_experiments']['top_k']}})
    atomic_csv(root/'matched_contrasts.csv', pd.DataFrame(matched, columns=[
        'seed','strategy','fold','model','reference','delta_AP',
        *[f'delta_hits@{k}' for k in config['quantum_experiments']['top_k']]]))
    summary = folds.groupby(['seed', 'strategy', 'model'], as_index=False).agg(
        AP_mean=('AP', 'mean'), AP_sd=('AP', 'std'), folds=('fold', 'count'),
        **{f'hits@{k}_mean':(f'hits@{k}', 'mean') for k in config['quantum_experiments']['top_k']})
    atomic_csv(root/'results.csv', summary)
    portfolio_paths = [p for p in sorted(root.glob('seed_*/**/fold_*/portfolio_metrics.csv'))
                       if completed(p.parent)]
    if portfolio_paths:
        atomic_csv(root/'portfolio_metrics.csv', pd.concat([pd.read_csv(p) for p in portfolio_paths], ignore_index=True))
    primary = config['quantum_experiments']['primary_k']
    lines = ['# Quantum screening experiments', '',
             f"Profile: {config['quantum_experiments']['profile']}. Primary metric: within-fold hits@{primary}.", '',
             'Exploratory protocol motivated by previous test results. Seeds/folds are correlated.',
             'All quantum computations are classical exact simulations; no QPU or speedup claim.',
             'External vector provenance upstream is unresolved: those experiments remain exploratory.',
             'Primitive scores are raw margins. Fusion alone uses continuous affine OOF references.',
             'Inner fusion references are cross-fitted inside A, excluding its validation B.',
             'Pooled AP is diagnostic: raw margins and batch ranks have different between-fold scales.',
             'Method selectors use inner OOF scores only; selector_choices.csv records their actual choices.',
             f"Training-only selection guard: {config['quantum_experiments'].get('selection_guard')}. This is not an outer-test guarantee.",
             'Reranking is a batch policy: pool composition affects shortlist membership.',
             'Budget reductions in development runs do not estimate full-budget screening performance.',
             'Portfolio solvers share the same local feasible set; exact is a local optimum reference.', '',
             '| Seed | Split | Model | Mean fold AP | Mean fold hit@'+str(primary)+' | Completed folds |',
             '|---|---|---|---:|---:|---:|']
    # primary_k is included in top_k by config validation.
    for _, row in summary.iterrows():
        lines.append(f"| {int(row.seed)} | {row.strategy} | {row.model} | {row.AP_mean:.6f} | {row[f'hits@{primary}_mean']:.2f} | {int(row.folds)} |")
    lines += ['', 'Pooled OOF AP is exported separately in pooled_metrics.csv only after each seed/split is complete.',
              'Bootstrap intervals condition on fixed fitted predictions; scaffold runs resample whole scaffold groups.',
              'These intervals exclude training/selection uncertainty and multiplicity correction.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')


def export_pooled(root, config, seed, strategy, expected_rows):
    s = config['quantum_experiments']
    filename='predictions.csv.gz' if s.get('compress_predictions',False) else 'predictions.csv'
    paths = [p for p in sorted((root/f'seed_{seed}'/strategy).glob('fold_*/'+filename)) if completed(p.parent)]
    data = pd.concat([pd.read_csv(p, dtype={'compound_id':str, 'structure_id':str, 'scaffold':str},
                                  keep_default_na=False) for p in paths], ignore_index=True)
    counts = data.groupby('model').row_index.agg(['count', 'nunique'])
    if not ((counts['count'] == expected_rows) & (counts['nunique'] == expected_rows)).all():
        raise ValueError('Incomplete or duplicate OOF coverage')
    s = config['quantum_experiments']
    intervals = paired_intervals(data, strategy, 'residual_rbf', s['bootstrap_samples'], seed)
    rows = []
    for name, part in data.groupby('model'):
        rows.append({'seed':seed, 'strategy':strategy, 'model':name,
                     **ranking_metrics(part.label, part.score, part.compound_id.to_numpy(), s['top_k']),
                     'reference':'residual_rbf', **intervals[name],
                     'bootstrap_unit':'scaffold' if strategy == 'scaffold' else 'structure_id'})
    directory = root/f'seed_{seed}'/strategy
    atomic_csv(directory/'pooled_metrics.csv', pd.DataFrame(rows))
    compressed=s.get('compress_predictions',False)
    atomic_csv(directory/('oof_predictions.csv.gz' if compressed else 'oof_predictions.csv'),data,
               compression='gzip' if compressed else None)
    all_paths = sorted(root.glob('seed_*/*/pooled_metrics.csv'))
    atomic_csv(root/'pooled_metrics.csv', pd.concat([pd.read_csv(p) for p in all_paths], ignore_index=True))
