"""Separate full, synthetic and real development profiles; no implicit QPU use."""
from copy import deepcopy
from pathlib import Path
import math

from dreamq.utils import read_config


def load_config(path, profile='full', output=None):
    config = read_config(path)
    settings = config['quantum_experiments']
    settings.setdefault('score_protocol', 'raw_v2')
    settings.setdefault('normalization_folds', 2)
    settings.setdefault('kernel_landmarks', 64)
    settings.setdefault('ranking_pairs', 4096)
    if profile not in ('full', 'smoke', 'real-smoke'):
        raise ValueError('Unknown experiment profile')
    settings['profile'] = profile
    if profile != 'full':
        config = deepcopy(config)
        settings = config['quantum_experiments']
        settings.update(seeds=settings['seeds'][:1], bootstrap_samples=10, primary_k=10,
                        C_candidates=[1.], synthetic=profile == 'smoke',
                        max_samples=None if profile == 'smoke' else (600 if settings.get('encoding_v3') else 240))
        if profile == 'smoke':
            settings['input'] = {'kind':'compact', 'compression':'none', 'components':8}
        settings['bank'].update(qubits=3, layers=1, feature_budget=24)
        settings['graph']['times'] = [.5, 1.]
        settings['teacher']['calibration_folds'] = 2
        settings['kernel_landmarks'] = 8
        settings['ranking_pairs'] = 128
        if settings.get('overnight_v4'):
            settings['overnight_v4'].update(steps=5,alignment_points=8)
        settings['portfolio'].update(budgets=[10], swap_size=3, annealing_steps=50)
        settings['portfolio']['qaoa'].update(shots=64, gammas=[.4], betas=[.3], layers=1)
        config['cv'].update(folds=2, inner_folds=2, repetitions=1,
                            strategies=['stratified'] if profile == 'smoke' else ['stratified', 'scaffold'])
        config['threads'] = 1
    if output:
        config['artifact_dir'] = str(Path(output).resolve())
    elif profile != 'full':
        config['artifact_dir'] += '_'+profile.replace('-', '_')
    settings['reference'] = {
        'device':'cpu', 'inner_solver':'newton', 'inner_lr':.1, 'class_weight':'none',
        'landmarks':8 if profile != 'full' else 64, 'landmark_strategy':'class_aware',
        'landmark_positive_fraction':.25, 'refit_steps':20, 'gamma':.1,
        'alpha_regularization':.001, 'prediction_block_size':256, 'quantum_block_size':64,
        'representation':settings['input'], 'teacher_C':settings['teacher']['C'],
        'teacher_folds':settings['teacher']['calibration_folds'],
        'calibration_folds':settings['teacher']['calibration_folds'],
        'calibration_strategy':'sigmoid', 'calibration_C':settings['teacher']['calibration_C'],
        'teacher_cache_dir':str(Path(config['cache_dir'])/'quantum_experiments'/'teachers')}
    validate(config)
    return config


def validate(config):
    s = config['quantum_experiments']
    positive = lambda values: bool(values) and all(math.isfinite(v) and v > 0 for v in values)
    if not s['seeds'] or len(set(s['seeds'])) != len(s['seeds']):
        raise ValueError('Distinct seeds required')
    if any(not isinstance(seed, int) or seed < 0 for seed in s['seeds']):
        raise ValueError('Seeds must be nonnegative integers')
    if not positive(s['C_candidates']) or not positive(s['graph']['times']):
        raise ValueError('C candidates and graph times must be positive and finite')
    if not 1 <= s['bank']['qubits'] <= 12 or s['bank']['layers'] < 1 or s['bank']['feature_budget'] < 1:
        raise ValueError('Invalid frozen circuit bank budget')
    if s['reranking']['shortlist'] < 1 or 0 not in s['reranking']['weights'] or any(
            not math.isfinite(w) or not 0 <= w <= 1 for w in s['reranking']['weights']):
        raise ValueError('Reranking weights must include zero and lie in [0, 1]')
    p = s['portfolio']
    if not 1 <= p['swap_size'] <= 8 or not positive(p['budgets']) or not positive(s['top_k']):
        raise ValueError('Portfolio swap_size must be 1..8, budgets positive')
    if not p['diversity_weights'] or any(not math.isfinite(w) or w < 0 for w in p['diversity_weights']):
        raise ValueError('Diversity policies must be finite and nonnegative')
    q = p['qaoa']
    if q['shots'] < 1 or q['layers'] < 1 or not positive(q['gammas']) or not positive(q['betas']):
        raise ValueError('Invalid QAOA measurement/angle budget')
    if p['annealing_steps'] < 1 or config['cv']['repetitions'] != 1:
        raise ValueError('Positive annealing steps and one repetition per seed required')
    integers = [*p['budgets'], *s['top_k'], s['primary_k'], s['bank']['qubits'],
                s['bank']['layers'], s['bank']['feature_budget'], p['swap_size'],
                p['annealing_steps'], q['shots'], q['layers'], s['reranking']['shortlist'],
                config['cv']['folds'], config['cv']['inner_folds'], s['teacher']['calibration_folds'],
                s['normalization_folds'], s['kernel_landmarks'], s['ranking_pairs'], s['input']['components']]
    if any(not isinstance(v, int) or v < 1 for v in integers):
        raise ValueError('Discrete budgets/fold counts must be positive integers')
    if s['primary_k'] not in s['top_k']:
        raise ValueError('Primary budget must also appear in top_k')
    if not isinstance(s['bootstrap_samples'], int) or s['bootstrap_samples'] < 0:
        raise ValueError('bootstrap_samples must be a nonnegative integer')
    for bases in (s['reranking']['bases'], p['bases']):
        if not bases or len(set(bases)) != len(bases) or set(bases)-{'teacher', 'residual_rbf'}:
            raise ValueError('Bases must be distinct teacher/residual_rbf names')
    if s['input']['kind'] not in ('compact', 'extended', 'pharm2d', 'clamp', 'embedding', 'morgan', 'maccs'):
        raise ValueError('Unknown experiment input')
    if s['input']['compression'] not in ('none', 'pca', 'svd'):
        raise ValueError('Unknown experiment input compression')
    if config['cv']['folds'] < 2 or config['cv']['inner_folds'] < 2 or s['teacher']['calibration_folds'] < 2:
        raise ValueError('Nested validation requires at least two folds')
    if set(config['cv']['strategies']) - {'stratified', 'scaffold'}:
        raise ValueError('Unknown split strategy')
    from .models import PRIMITIVES
    from .new_models import NEW_METHODS
    from .models_v3 import V3_MODELS
    from .models_v4 import V4_MODELS
    names = s.get('models', list(PRIMITIVES))
    if len(set(names)) != len(names) or not {'teacher', 'residual_rbf'} <= set(names) or set(names)-set(PRIMITIVES+NEW_METHODS+V3_MODELS+V4_MODELS):
        raise ValueError('Model list must be known, unique, and include teacher/residual_rbf')
    components = s['reranking'].get('components', ['compact_quantum_rbf','compact_rbf','bank_quantum','bank_rff','walk_quantum','walk_diffusion'])
    if set(components)-set(names) or len(set(components)) != len(components):
        raise ValueError('Reranking components must be unique enabled models')
    if s['score_protocol'] != 'raw_v2' or s['normalization_folds'] < 2 or s['kernel_landmarks'] < 2 or s['ranking_pairs'] < 1:
        raise ValueError('New runs require raw_v2, valid OOF folds, landmarks and pair budget')
    if s['input']['kind'] == 'embedding':
        from .inputs import EXTERNAL
        if s['input'].get('name') not in EXTERNAL:
            raise ValueError('Unsupported external representation')
    if set(names) & set(V3_MODELS):
        options = s.get('encoding_v3', {})
        for key in ('max_qubits','block_size'):
            if not isinstance(options.get(key), int) or options[key] < 1:
                raise ValueError('V3 requires integer qubit and block budgets')
        if options['max_qubits'] > 12 or not math.isfinite(options.get('phase_strength', float('nan'))) or options['phase_strength'] <= 0:
            raise ValueError('V3 phase strength must be positive; max_qubits <= 12')
    guard = s.get('selection_guard')
    if guard is not None and (not isinstance(guard,dict) or any(not isinstance(guard.get(k),(float,int)) or not math.isfinite(guard[k]) or guard[k] < 0
                                 for k in ('max_AP_drop','max_hits10_drop'))):
        raise ValueError('Selection guard tolerances must be finite and nonnegative')
    from .validation import policies
    outputs = set(names) | set(policies(s))
    selectors = s.get('selectors', {})
    if not isinstance(selectors,dict):
        raise ValueError('Selectors must be a mapping')
    for name, alternatives in selectors.items():
        if name in outputs or not isinstance(alternatives,list) or not alternatives or len(set(alternatives)) != len(alternatives) or 'teacher' not in alternatives or set(alternatives)-outputs:
            raise ValueError('Selectors require unique enabled alternatives and a teacher fallback')
    if set(names)&set(V4_MODELS):
        options=s.get('overnight_v4',{})
        for key in ('max_qubits','block_size','steps','alignment_points'):
            if not isinstance(options.get(key),int) or options[key]<1:
                raise ValueError('Overnight budgets must be positive integers')
        if not 3<=options['max_qubits']<=12 or options['alignment_points']<2:
            raise ValueError('Overnight maps require 3..12 qubits and at least two alignment points')
        if any(not math.isfinite(options.get(k,float('nan'))) or options[k]<=0
               for k in ('learning_rate','parameter_bound','shrinkage')):
            raise ValueError('Overnight optimization parameters must be positive and finite')
    for name,rule in s.get('selector_rules',{}).items():
        if name not in selectors or rule.get('reference') not in selectors[name] or not 0<rule.get('positive_fold_fraction',0)<=1 or not math.isfinite(rule.get('minimum_delta_AP',float('nan'))) or rule['minimum_delta_AP']<0:
            raise ValueError('Invalid stability rule or missing reference')
    if not isinstance(s.get('compress_predictions',False),bool) or not math.isfinite(s.get('minimum_free_gb',0)) or s.get('minimum_free_gb',0)<0:
        raise ValueError('Invalid prediction compression or disk-space budget')
