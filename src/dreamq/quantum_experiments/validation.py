"""Raw-margin selection and strictly training-only OOF fusion references."""
from dataclasses import dataclass, field
import logging
import numpy as np
from sklearn.metrics import average_precision_score

from dreamq.residual_quantum_kernel.splits import make_splits
from dreamq.residual_quantum_kernel.teacher import cross_fit, clipped_logit
from .models import candidates, subset, configured_models, score_cached
from .reranking import rerank, stable_order, OOFScoreScale
from .selection import details, choose, uses_zz, stable_choice

LOG = logging.getLogger(__name__)


def ranking_metrics(y, scores, ids, top_k):
    y, scores = np.asarray(y), np.asarray(scores)
    if len(y) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('Ranking requires aligned finite scores')
    order = stable_order(scores, ids)
    result = {'n':len(y), 'positives':int(y.sum()),
              'AP':float(average_precision_score(y, scores)) if y.sum() else None}
    for k in top_k:
        effective = min(k, len(y))
        hits = int(y[order[:effective]].sum())
        result.update({f'hits@{k}':hits, f'effective_k@{k}':effective,
                       f'precision@{k}':hits/effective if effective else None})
    return result


def selection_value(tasks, y, predictions, ids, settings):
    values = [ranking_metrics(y[valid], predictions[valid], ids[valid],
                              [settings['primary_k']]) for _, valid in tasks]
    return (float(np.mean([v[f'hits@{settings["primary_k"]}'] for v in values])),
            float(np.mean([v['AP'] for v in values])))


def policies(settings):
    components = settings['reranking'].get('components', ('compact_quantum_rbf', 'compact_rbf',
                    'bank_quantum', 'bank_rff', 'walk_quantum', 'walk_diffusion'))
    return {f'rerank_{base}__{component}':(base, component)
            for base in settings['reranking']['bases'] for component in components}


def teacher_anchor(name):
    return name == 'teacher' or name.startswith('residual_')


def fit_selected(name, C, data, y, groups, rows, settings, seed, cache):
    s = {**settings, 'C_candidates':[C]}
    return next(model for value, model in candidates(name, data, y, groups, rows, s, seed, cache)
                if value == C)


def training_references(data, y, groups, rows, selected, needed, settings, seed):
    """Build references inside A only, excluding the held-out B partition.

    Teacher and additive residuals share a cross-fitted teacher-logit anchor.
    Other components have their own extra cross-fitting loop inside A.
    """
    references, audit = {}, {'allowed_rows':rows, 'component_folds':[]}
    if any(teacher_anchor(name) for name in needed):
        fit = cross_fit(data['fingerprints'], y, groups, settings['reference'], seed, rows)
        anchor = clipped_logit(fit.probabilities)
        for name in needed:
            if teacher_anchor(name):
                references[name] = anchor
        audit['teacher_anchor_OOF'] = fit.audit
    others = [name for name in needed if not teacher_anchor(name)]
    if others:
        tasks, info = make_splits(y, groups, settings.get('normalization_folds', 2), seed+7919)
        audit['split_info'] = info
        references.update({name:np.full(len(y), np.nan) for name in others})
        for fold, (train, valid) in enumerate(tasks):
            cache, query_cache = {}, {}
            query = subset(data, valid)
            for name in others:
                model = fit_selected(name, selected[name], subset(data, train), y[train], groups[train],
                                     rows[train], settings, seed+7919+97*fold, cache)
                references[name][valid] = score_cached(model,query,query_cache)
            audit['component_folds'].append({'train':rows[train], 'valid':rows[valid]})
    scales = {name:OOFScoreScale().fit(values) for name, values in references.items()}
    audit['scales'] = {name:{'center':s.center, 'scale':s.scale, 'rows':s.rows,
                             'reference':'teacher_OOF_logit' if teacher_anchor(name) else 'component_OOF_margin'}
                       for name, s in scales.items()}
    return scales, audit


@dataclass
class FoldBundle:
    models: dict
    weights: dict
    settings: dict
    fusion_scales: dict = field(default_factory=dict)
    choices: dict = field(default_factory=dict)

    def score(self, data, ids):
        cache={}
        output = {name:score_cached(model,data,cache) for name, model in self.models.items()}
        for name, (base, component) in policies(self.settings).items():
            if self.settings.get('score_protocol', 'legacy_cdf') == 'legacy_cdf':
                output[name] = rerank(output[base], output[component], self.weights[name],
                                      self.settings['reranking']['shortlist'], ids)
            else:
                output[name] = rerank(output[base], self.fusion_scales[component].transform(output[component]),
                    self.weights[name], self.settings['reranking']['shortlist'], ids,
                    base_fusion=self.fusion_scales[base].transform(output[base]))
        for name, chosen in getattr(self, 'choices', {}).items():
            output[name] = output[chosen].copy()
        return output


def train_fold(data, y, groups, rows, ids, config, seed):
    settings = config['quantum_experiments']
    y, groups, rows, ids = map(np.asarray, (y, groups, rows, ids))
    tasks, split_info = make_splits(y, groups, config['cv']['inner_folds'], seed,
                                    config['cv']['split_attempts'])
    audit = {'train_rows':rows, 'inner_split_info':split_info, 'inner_folds':[],
             'selection':'mean within-fold hits@primary_k on raw margins; AP then smaller C/weight',
             'normalization':'Raw primitive margins; continuous affine OOF scales used only for fusion',
             'primitive_selection':{}, 'reranking_selection':{}, 'fusion_reference_folds':[]}
    names = configured_models(settings)
    internal = {name:{} for name in names}
    for fold, (train, valid) in enumerate(tasks):
        LOG.info('inner fold %d train=%d valid=%d', fold, len(train), len(valid))
        record, cache = {'train':rows[train], 'valid':rows[valid]}, {}
        query, query_cache = subset(data,valid), {}
        for name in names:
            for C, model in candidates(name, subset(data, train), y[train], groups[train],
                                       rows[train], settings, seed+97*fold, cache):
                scores = internal[name].setdefault(C, np.full(len(y), np.nan))
                scores[valid] = score_cached(model,query,query_cache)
                if name == 'teacher':
                    record['teacher_calibration'] = model.head.calibration_audit
                elif name == 'residual_rbf':
                    record['residual_teacher_OOF'] = model.crossfit.audit
                    record['residual_teacher_calibration'] = model.teacher.calibration_audit
                prepared=getattr(model,'prepared',None)
                encoder=getattr(prepared,'encoder',None)
                fitted_map=getattr(encoder,'map',None)
                if getattr(fitted_map,'audit',None) is not None:
                    indices=fitted_map.audit['alignment_indices']
                    record.setdefault('learned_alignment',{})[name]={'alignment_rows':rows[train][indices],
                        'parameters':fitted_map.audit['parameters'],'target':'training_teacher_OOF_residuals'}
        audit['inner_folds'].append(record)
    selected, internal_scores = {}, {}
    for name, by_C in internal.items():
        history = []
        for C, scores in sorted(by_C.items()):
            if not np.isfinite(scores).all():
                raise ValueError('Incomplete/nonfinite inner predictions')
            history.append({'C':C, **details(tasks, y, scores, ids, settings)})
        reference = next((r for r in history if r['C'] == 0), None)
        best = choose(history, 'C', settings.get('selection_guard'), reference)
        selected[name], internal_scores[name] = best['C'], by_C[best['C']]
        audit['primitive_selection'][name] = {'selected':best, 'candidates':history}
    needed = sorted({n for pair in policies(settings).values() for n in pair})
    inner_scales = []
    for fold, (train, _) in enumerate(tasks):
        scales, scale_audit = training_references(subset(data, train), y[train], groups[train], rows[train],
                                                   selected, needed, settings, seed+97*fold)
        inner_scales.append(scales)
        audit['fusion_reference_folds'].append(scale_audit)
    weights = {}
    for name, (base, component) in policies(settings).items():
        history = []
        for weight in sorted(settings['reranking']['weights']):
            predictions = np.empty(len(y))
            for fold, (_, valid) in enumerate(tasks):
                scales = inner_scales[fold]
                predictions[valid] = rerank(internal_scores[base][valid],
                    scales[component].transform(internal_scores[component][valid]), weight,
                    settings['reranking']['shortlist'], ids[valid],
                    base_fusion=scales[base].transform(internal_scores[base][valid]))
            history.append({'weight':weight, **details(tasks, y, predictions, ids, settings)})
        reference = next(r for r in history if r['weight'] == 0)
        winner = choose(history, 'weight', settings.get('selection_guard'), reference)
        weights[name] = winner['weight']
        audit['reranking_selection'][name] = {'selected':winner, 'candidates':history}
        predictions = np.empty(len(y))
        for fold, (_, valid) in enumerate(tasks):
            scales = inner_scales[fold]
            predictions[valid] = rerank(internal_scores[base][valid],
                scales[component].transform(internal_scores[component][valid]), winner['weight'],
                settings['reranking']['shortlist'], ids[valid],
                base_fusion=scales[base].transform(internal_scores[base][valid]))
        internal_scores[name] = predictions
    choices = {}
    for name, alternatives in settings.get('selectors', {}).items():
        history = [{'model':candidate, 'order':order, **details(tasks, y, internal_scores[candidate], ids, settings)}
                   for order, candidate in enumerate(alternatives)]
        rule=settings.get('selector_rules',{}).get(name)
        if rule:
            winner=stable_choice(history,tasks,y,internal_scores,ids,settings,rule['reference'],rule)
        else:
            reference = next(r for r in history if r['model'] == 'teacher')
            winner = choose(history, 'order', settings.get('selection_guard'), reference)
        winner['active_ZZ'] = uses_zz(winner['model'], selected, weights, policies(settings))
        choices[name] = winner['model']
        audit.setdefault('selectors', {})[name] = {'selected':winner, 'candidates':history}
    models, cache = {}, {}
    for name in names:
        models[name] = fit_selected(name, selected[name], data, y, groups, rows, settings, seed, cache)
    scales = {}
    anchor_fit = cross_fit(data['fingerprints'], y, groups, settings['reference'], seed, rows) if needed else None
    for name in needed:
        ref = clipped_logit(anchor_fit.probabilities) if teacher_anchor(name) else internal_scores[name]
        scales[name] = OOFScoreScale().fit(ref)
    audit['final_fusion_scales'] = {name:{'center':s.center,'scale':s.scale,'reference_rows':rows,
        'reference':'teacher_OOF_logit' if teacher_anchor(name) else 'component_OOF_margin'} for name,s in scales.items()}
    audit['final_teacher_calibration'] = models['teacher'].head.calibration_audit
    residual = models['residual_rbf']
    audit['final_residual_teacher_OOF'] = residual.crossfit.audit
    audit['final_residual_landmarks'] = rows[residual.landmarks]
    for name, model in models.items():
        prepared = getattr(model, 'prepared', None)
        if prepared is not None and hasattr(prepared, 'encoder'):
            audit.setdefault('kernel_diagnostics', {})[name] = {
                **prepared.encoder.diagnostics, 'landmark_rows':rows[prepared.encoder.indices]}
        if prepared is not None and hasattr(prepared, 'coordinates'):
            audit.setdefault('coordinate_diagnostics', {})[name] = prepared.coordinates.diagnostics()
        from .models_v4 import SPECS, active_zz
        if name in SPECS:
            audit.setdefault('quantum_activity',{})[name]=active_zz(name,model)
            encoder=prepared.encoder
            if getattr(encoder.map,'audit',None) is not None:
                record=dict(encoder.map.audit)
                record['alignment_rows']=rows[record.pop('alignment_indices')]
                audit.setdefault('learned_map_training',{})[name]=record
    for name,chosen in choices.items():
        if chosen in audit.get('quantum_activity',{}):
            audit['selectors'][name]['selected']['active_ZZ']=audit['quantum_activity'][chosen]
    return FoldBundle(models, weights, settings, scales, choices), audit
