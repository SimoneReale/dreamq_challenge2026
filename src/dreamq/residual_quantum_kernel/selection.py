"""Training-only residual hyperparameters and shrinkage, with fixed cached features.

All candidate statistics are internal model-selection quantities. They are not
unbiased estimates of performance; the outer test is never an input here.
"""
from copy import deepcopy
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F
from .projected_kernel import rbf
from .residual_model import solve_inner


def _task_features(model, tasks, settings):
    with torch.no_grad():
        return [(task.za if model is None else model.project(task.za,settings["quantum_block_size"]),
                 task.zb if model is None else model.project(task.zb,settings["quantum_block_size"])) for task in tasks]


def _candidate_predictions(features, tasks, settings, gamma, regularization):
    predictions = []
    for (fa,fb),task in zip(features,tasks):
        fl = fa[task.landmarks]
        ka,kb,kll = [rbf(x,fl,gamma) for x in (fa,fb,fl)]
        alpha = solve_inner(ka,kll,task.offset_a,task.ya,settings["inner_steps"],settings["inner_lr"],
                            regularization,settings["class_weight"],differentiable=False,
                            solver=settings.get("inner_solver","sgd")).detach()
        predictions.append(kb@alpha)
    return predictions


def _statistics(predictions, tasks, scale):
    ap, bce = [], []
    for correction,task in zip(predictions,tasks):
        logits = task.offset_b+scale*correction
        ap.append(float(average_precision_score(task.yb.cpu().numpy(),logits.detach().cpu().numpy())))
        bce.append(float(F.binary_cross_entropy_with_logits(logits,task.yb).detach()))
    return {"mean_AP":float(np.mean(ap)),"mean_BCE":float(np.mean(bce)),"task_AP":ap,"task_BCE":bce}


def select_kernel_settings(model, tasks, settings):
    """Choose gamma and RKHS penalty using only meta B labels, with A-only fits."""
    if not tasks:
        raise ValueError("Residual selection requires internal tasks")
    features = _task_features(model,tasks,settings)
    history = []
    for gamma in settings.get("gamma_candidates",[settings["gamma"]]):
        for regularization in settings.get("alpha_regularization_candidates",[settings["alpha_regularization"]]):
            predictions = _candidate_predictions(features,tasks,settings,gamma,regularization)
            history.append({"gamma":gamma,"alpha_regularization":regularization,
                            **_statistics(predictions,tasks,1.)})
    winner = max(history,key=lambda row:(row["mean_AP"],-row["mean_BCE"]))
    selected = deepcopy(settings)
    selected.update(gamma=winner["gamma"],alpha_regularization=winner["alpha_regularization"])
    return selected,{"criterion":"Mean internal AP; mean unweighted BCE breaks ties", "selected":winner,"candidates":history}


def select_correction_scale(model, tasks, settings):
    """A scale of zero is an explicit teacher-only candidate, evaluated internally."""
    scales = settings.get("correction_scales",[1.])
    if len(scales) == 1:
        return float(scales[0]),{"selected_scale":float(scales[0]),"candidates":[],"criterion":"Fixed in config"}
    features = _task_features(model,tasks,settings)
    predictions = _candidate_predictions(features,tasks,settings,settings["gamma"],settings["alpha_regularization"])
    history = [{"scale":float(scale),**_statistics(predictions,tasks,scale)} for scale in scales]
    winner = max(history,key=lambda row:(row["mean_AP"],-row["mean_BCE"],-row["scale"]))
    return winner["scale"],{"selected_scale":winner["scale"],"candidates":history,
                            "criterion":"Mean internal AP; then unweighted BCE; then smaller scale"}
