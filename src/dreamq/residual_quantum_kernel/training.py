"""Partition-explicit alignment, meta-training, and final outer-training refit."""
from copy import deepcopy
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from .alignment import balanced_indices, cka, parameter_penalty
from .bilevel import outer_objective
from .descriptors import AngleScaler
from .representations import make_transformer
from .projected_kernel import rbf
from .quantum_feature_map import QuantumFeatureMap
from .residual_model import sample_landmarks, solve_inner, inner_objective, class_weights
from .splits import make_splits
from .teacher import cross_fit, clipped_logit
from .tanimoto import tanimoto_kernel


def tensor(values, settings):
    return torch.as_tensor(values, dtype=torch.float64, device=settings["device"])


def bounded_indices(y, maximum, seed):
    """Proportional stratified subsampling; used only within the allowed partition."""
    if maximum is None or len(y) <= maximum:
        return np.arange(len(y))
    selected, _ = train_test_split(np.arange(len(y)), train_size=maximum, stratify=y, random_state=seed)
    if len(np.unique(y[selected])) < 2:
        raise ValueError("Inner sample budget too small to retain both classes")
    return np.sort(selected)


@dataclass
class MetaTask:
    za: torch.Tensor
    zb: torch.Tensor
    ya: torch.Tensor
    yb: torch.Tensor
    offset_a: torch.Tensor
    offset_b: torch.Tensor
    landmarks: np.ndarray
    train_kernel: torch.Tensor
    scaler: AngleScaler
    audit: dict


def prepare_tasks(fingerprints, descriptors, y, groups, settings, seed, row_ids):
    splits, info = make_splits(y, groups, settings["meta_folds"], seed)
    if settings["meta_splits"] > len(splits):
        raise ValueError("meta_splits exceeds feasible internal folds")
    tasks = []
    for task_id, (a, b) in enumerate(splits[:settings["meta_splits"]]):
        teacher = cross_fit(fingerprints[a], y[a], groups[a], settings, seed+31*task_id, row_ids[a])
        scaler = make_transformer(settings,seed+task_id).fit(descriptors[a])
        sa = bounded_indices(y[a], settings["max_inner_samples"], seed+task_id)
        sb = bounded_indices(y[b], settings["max_meta_samples"], seed+task_id+1)
        ai, bi = a[sa], b[sb]
        landmarks = sample_landmarks(y[ai], settings["landmarks"], seed+task_id,
                                     settings.get("landmark_strategy","uniform"),
                                     settings.get("landmark_positive_fraction",.25))
        pb = teacher.teacher.predict_proba(fingerprints[bi])
        audit = {"A": row_ids[a], "B": row_ids[b], "inner_sample": row_ids[ai],
                 "meta_sample": row_ids[bi], "preprocessing_fit": row_ids[a],
                 "representation_transform":scaler.diagnostics() if hasattr(scaler,"diagnostics") else {"compression":"none"},
                 "landmarks": row_ids[ai[landmarks]], "teacher_crossfit": teacher.audit,
                 "teacher_final_train": teacher.teacher.row_ids, "split_info": info,
                 "teacher_oof": pd.DataFrame({"row_index": row_ids[a], "label": y[a],
                    "probability": teacher.probabilities, "residual": teacher.residuals,
                    "fold": teacher.folds}).to_dict(orient="records")}
        tasks.append(MetaTask(tensor(scaler.transform(descriptors[ai]), settings),
            tensor(scaler.transform(descriptors[bi]), settings), tensor(y[ai], settings), tensor(y[bi], settings),
            tensor(clipped_logit(teacher.probabilities[sa]), settings), tensor(clipped_logit(pb), settings),
            landmarks, tensor(tanimoto_kernel(fingerprints[ai], fingerprints[ai]), settings)
                if settings["redundancy_weight"] else torch.empty(0),
            scaler, audit))
    return tasks


def new_feature_map(dimensions, settings, seed):
    return QuantumFeatureMap(dimensions, settings["qubits"], settings["layers"], settings["entanglement"],
                             seed, settings["zz_observables"], settings["device"])


def alignment_value(model, task, indices, settings, labels=False, valid=False):
    z, y, offset = (task.zb, task.yb, task.offset_b) if valid else (task.za, task.ya, task.offset_a)
    idx = torch.as_tensor(indices, device=z.device)
    features = model(z[idx])
    kernel = rbf(features, features, settings["gamma"])
    target = y[idx] if labels else y[idx]-torch.sigmoid(offset[idx])
    value = cka(kernel, target[:, None]*target[None, :])
    return value, kernel


def train_alignment(model, tasks, settings, seed, labels=False):
    rng = np.random.default_rng(seed)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["alignment_lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=settings["scheduler_factor"],
                                                        patience=settings["scheduler_patience"])
    # Fixed balanced held-out diagnostic batches keep epoch comparisons meaningful.
    validation = [balanced_indices(t.yb.cpu().numpy(), settings["alignment_batch_size"], rng) for t in tasks]
    with torch.no_grad():
        initial_valid = float(np.mean([float(alignment_value(model,t,i,settings,labels,True)[0]) for t,i in zip(tasks,validation)]))
    history, best_state, best, stale = [], deepcopy(model.state_dict()), initial_valid, 0
    best_step, patience_best = -1, initial_valid
    for step in range(settings["alignment_steps"]):
        optimizer.zero_grad()
        train_values = []
        for task in tasks:
            idx = balanced_indices(task.ya.cpu().numpy(), settings["alignment_batch_size"], rng)
            value, kernel = alignment_value(model, task, idx, settings, labels)
            loss = -value+settings["theta_regularization"]*parameter_penalty(model, initial)
            if settings["redundancy_weight"]:
                loss = loss+settings["redundancy_weight"]*cka(kernel, task.train_kernel[idx][:, idx])
            (loss/len(tasks)).backward()
            train_values.append(float(value.detach()))
        gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True))
        optimizer.step()
        with torch.no_grad():
            valid = np.mean([float(alignment_value(model,t,i,settings,labels,True)[0]) for t,i in zip(tasks,validation)])
        scheduler.step(-valid)
        history.append({"phase": "label_alignment" if labels else "residual_alignment", "step": step,
                        "train_CKA": float(np.mean(train_values)), "valid_CKA": float(valid), "gradient_norm": gradient,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        if valid > best:
            best, best_state, best_step = valid, deepcopy(model.state_dict()), step
        if valid > patience_best+settings["min_delta"]:
            patience_best, stale = valid, 0
        else:
            stale += 1
        if stale >= settings["patience"]:
            break
    model.load_state_dict(best_state)
    model.alignment_selection = {"step":best_step,"valid_CKA":best,"initial_valid_CKA":initial_valid}
    return history


def train_bilevel(model, tasks, settings):
    initial = {name:p.detach().clone() for name,p in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(),lr=settings["bilevel_lr"])
    use_ap = settings.get('bilevel_selection_metric','BCE') == 'AP'
    delta = settings.get('bilevel_ap_min_delta',1e-4) if use_ap else settings.get('bilevel_min_delta',settings['min_delta'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,mode='max' if use_ap else 'min',factor=settings['scheduler_factor'],
        patience=settings['scheduler_patience'],threshold=delta,threshold_mode='abs')
    history, best_state = [], deepcopy(model.state_dict())
    best_key, patience_best, best_step, stale = None, -float('inf'), -1, 0
    regularization = settings.get('bilevel_theta_regularization',settings['theta_regularization'])

    def evaluate(task):
        if use_ap:
            loss,alpha,logits = outer_objective(model,task,settings,return_logits=True)
            ap = float(average_precision_score(task.yb.cpu().numpy(),logits.detach().cpu().numpy()))
            return loss,ap
        return outer_objective(model,task,settings)[0],None

    best_loss, best_ap = float('inf'), None
    for step in range(settings['bilevel_steps']):
        optimizer.zero_grad()
        losses, penalties, aps = [], [], []
        for task in tasks:
            loss,ap = evaluate(task)
            penalty = regularization*parameter_penalty(model,initial)
            ((loss+penalty)/len(tasks)).backward()
            losses.append(float(loss.detach())); penalties.append(float(penalty.detach()))
            if ap is not None:
                aps.append(ap)
        gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(),settings['gradient_clip'],error_if_nonfinite=True))
        value, ap_value = float(np.mean(losses)), float(np.mean(aps)) if aps else None
        key = (ap_value,-value) if use_ap else (-value,)
        if best_key is None or key > best_key:
            best_key,best_state,best_step,best_loss,best_ap = key,deepcopy(model.state_dict()),step,value,ap_value
        monitor = ap_value if use_ap else -value
        if monitor > patience_best+delta:
            patience_best,stale = monitor,0
        else:
            stale += 1
        row = {'phase':'bilevel','step':step,'outer_loss':value,'theta_penalty':float(np.mean(penalties)),
               'regularized_outer_loss':value+float(np.mean(penalties)),
               'gradient_norm':gradient,'learning_rate':optimizer.param_groups[0]['lr']}
        if use_ap:
            row['outer_AP'] = ap_value
        history.append(row)
        optimizer.step()
        scheduler.step(monitor if use_ap else value)
        if stale >= settings['patience'] and step+1 >= settings.get('bilevel_min_steps',0):
            break
    final_losses, final_aps = [], []
    for task in tasks:
        value, ap = evaluate(task)
        final_losses.append(float(value.detach()))
        if ap is not None:
            final_aps.append(ap)
        del value
    final_loss = float(np.mean(final_losses))
    final_ap = float(np.mean(final_aps)) if use_ap else None
    final_key = (final_ap,-final_loss) if use_ap else (-final_loss,)
    if best_key is None or final_key > best_key:
        best_state,best_step,best_loss,best_ap = deepcopy(model.state_dict()),len(history),final_loss,final_ap
    model.load_state_dict(best_state)
    parameter_delta = float(sum((p.detach()-initial[name]).square().sum() for name,p in model.named_parameters()).sqrt())
    model.bilevel_selection = {'step':best_step,'outer_loss':best_loss,'final_candidate_loss':final_loss,
                               'initial_outer_loss':history[0]['outer_loss'] if history else final_loss,
                               'parameter_delta_l2':parameter_delta,'iterations':len(history),'patience_min_delta':delta,
                               'selection_metric':'AP' if use_ap else 'BCE','selected_AP':best_ap,'final_candidate_AP':final_ap}
    return history


class FittedCorrection:
    def __init__(self, scaler, feature_map, landmark_features, alpha, settings):
        self.scaler, self.feature_map = scaler, feature_map
        self.landmark_features, self.alpha, self.settings = landmark_features, alpha, deepcopy(settings)

    def features(self, descriptors):
        z = tensor(self.scaler.transform(descriptors), self.settings)
        return z if self.feature_map is None else self.feature_map.project(z, self.settings["quantum_block_size"])

    def predict(self, descriptors):
        with torch.no_grad():
            block = self.settings["prediction_block_size"]
            return np.concatenate([(rbf(self.features(descriptors[i:i+block]), self.landmark_features,
                         self.settings["gamma"])@self.alpha).cpu().numpy() for i in range(0,descriptors.shape[0],block)])


def refit_correction(descriptors, y, probabilities, model, settings, seed):
    scaler = make_transformer(settings,seed).fit(descriptors)
    with torch.no_grad():
        z = tensor(scaler.transform(descriptors), settings)
        features = z if model is None else model.project(z, settings["quantum_block_size"])
        landmarks = sample_landmarks(y, settings["landmarks"], seed,
                                     settings.get("landmark_strategy","uniform"),
                                     settings.get("landmark_positive_fraction",.25))
        fl = features[landmarks]
        kernel, kll = rbf(features, fl, settings["gamma"]), rbf(fl, fl, settings["gamma"])
    alpha = solve_inner(kernel, kll, tensor(clipped_logit(probabilities),settings), tensor(y,settings),
                        settings["refit_steps"], settings["inner_lr"], settings["alpha_regularization"],
                        settings["class_weight"], differentiable=False,
                        solver=settings.get("inner_solver","sgd")).detach()
    offset,y_tensor = tensor(clipped_logit(probabilities),settings),tensor(y,settings)
    weights = class_weights(y_tensor,settings["class_weight"])
    check = alpha.detach().requires_grad_(True)
    final_loss = inner_objective(check,kernel,kll,offset,y_tensor,weights,settings["alpha_regularization"])
    gradient, = torch.autograd.grad(final_loss,check)
    initial_loss = inner_objective(torch.zeros_like(alpha),kernel,kll,offset,y_tensor,weights,settings["alpha_regularization"])
    learner = FittedCorrection(scaler,model,fl.detach(),alpha*settings.get("correction_scale",1.),settings)
    learner.fit_diagnostics = {"solver":settings.get("inner_solver","sgd"),"steps":settings["refit_steps"],
                               "initial_objective":float(initial_loss.detach()),"final_objective":float(final_loss.detach()),
                               "alpha_gradient_norm":float(gradient.norm()),"unscaled_alpha_norm":float(alpha.norm()),
                               "correction_scale":settings.get("correction_scale",1.)}
    return learner, landmarks
