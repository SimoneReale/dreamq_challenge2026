"""Training-only selection with explicit AP and early-screening tolerances."""
import numpy as np
from sklearn.metrics import average_precision_score
from .reranking import stable_order


def details(tasks, y, predictions, ids, settings):
    values = []
    for _, valid in tasks:
        scores = predictions[valid]
        if not np.isfinite(scores).all():
            raise ValueError('Selection requires complete finite OOF predictions')
        order = stable_order(scores, ids[valid])
        labels = y[valid]
        values.append({'mean_hits':int(labels[order[:settings['primary_k']]].sum()),
                       'mean_AP':float(average_precision_score(labels, scores)),
                       'mean_hits10':int(labels[order[:10]].sum())})
    return {key:float(np.mean([v[key] for v in values])) for key in values[0]}


def choose(history, parameter, guard=None, reference=None):
    """Prefer higher primary hits, AP, then the smaller parameter/order.

    A guard is conditional on an explicitly evaluated training-OOF reference.
    It does not claim to guarantee noninferiority on future/outer observations.
    """
    for row in history:
        row['eligible'] = reference is None or guard is None or (
            row['mean_AP'] >= reference['mean_AP']-guard['max_AP_drop']-1e-12 and
            row['mean_hits10'] >= reference['mean_hits10']-guard['max_hits10_drop']-1e-12)
    return max((r for r in history if r['eligible']),
               key=lambda r:(r['mean_hits'], r['mean_AP'], -r[parameter]))


def uses_zz(name, selected_C, weights, policy_map):
    if name in policy_map:
        _, component = policy_map[name]
        return weights[name] > 0 and uses_zz(component, selected_C, weights, policy_map)
    from .models_v4 import SPECS
    spec=SPECS.get(name,{})
    is_zz=spec.get('family')=='zz' or (spec.get('family')=='quantum_phase' and spec.get('strength',0)>0)
    return (name in ('quantum_phase','residual_quantum_phase') or is_zz) and selected_C[name] > 0


def stable_choice(history,tasks,y,scores,ids,settings,reference_model,rule):
    reference=next(r for r in history if r['model']==reference_model)
    required=int(np.ceil(len(tasks)*rule['positive_fold_fraction']))
    for row in history:
        deltas=[]
        for task in tasks:
            a=details([task],y,scores[row['model']],ids,settings)
            b=details([task],y,scores[reference_model],ids,settings)
            deltas.append(a['mean_AP']-b['mean_AP'])
        row['fold_delta_AP']=deltas
        row['positive_folds']=sum(d>1e-12 for d in deltas)
        row['eligible']=row['model']==reference_model or (
            row['mean_AP']>=reference['mean_AP']+rule['minimum_delta_AP'] and
            row['mean_hits']>=reference['mean_hits'] and
            row['mean_hits10']>=reference['mean_hits10'] and row['positive_folds']>=required)
    return max((r for r in history if r['eligible']),key=lambda r:(r['mean_hits'],r['mean_AP'],-r['order']))
