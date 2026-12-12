"""Small LR/SVM grids and inner-OOF-selected M14 late fusion; no neural training."""
from __future__ import annotations

from copy import deepcopy
import warnings

import numpy as np
from scipy.special import logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid
from sklearn.svm import SVC

from .embedding_data import BINARY
from .embedding_kernels import component_kernel, continuous_transformer, finite_or_nan, validate_kernel
from .ensemble import EmpiricalRank


def model_catalog():
    models = {"M0": {"kind": "lr", "components": ["Morgan"]},
              "M14": {"kind": "kernel", "components": ["Morgan"]}}
    for name in ["ECFP4", "FCFP4", "CLAMP", "PMATCH", "USRCAT", "SPECTRAL", "ELECTRO", "Descriptors_030"]:
        models[f"{name}_LR"] = {"kind": "lr", "components": [name]}
        if name != "Descriptors_030":
            models[f"{name}_SVM"] = {"kind": "kernel", "components": [name]}
    models.update({
        "ECFP4_FCFP4_LR": {"kind": "lr", "components": ["ECFP4", "FCFP4"]},
        "ECFP4_FCFP4_SVM": {"kind": "kernel", "components": ["ECFP4", "FCFP4"]},
        "K1": {"kind": "kernel", "components": ["ECFP4", "USRCAT"]},
        "K2": {"kind": "kernel", "components": ["ECFP4", "PMATCH"]},
        "K3": {"kind": "kernel", "components": ["ECFP4", "FCFP4", "USRCAT"]},
        "K4": {"kind": "kernel", "components": ["ECFP4", "SPECTRAL"]},
    })
    return models


def parameters(name, spec, config):
    settings = config["embeddings"]
    if name in ("M0", "M14"):
        # Same baseline families, solver, class weights and grids as previous full runs.
        from .model_zoo import parameter_grid
        return parameter_grid(name, config)
    if name in settings.get("grids", {}):
        return list(ParameterGrid(settings["grids"][name]))
    grid = {"C": settings.get("C", [0.1, 1.0]),
            "positive_weight": settings.get("positive_weight", [1, 10])}
    if spec["kind"] == "kernel":
        if any(x not in BINARY for x in spec["components"]):
            grid["gamma_factor"] = settings.get("gamma_factors", [0.5, 1.0])
        if len(spec["components"]) == 2:
            grid["weights"] = [[a, 1-a] for a in settings.get("alphas", [0.25, 0.5, 0.75])]
        elif len(spec["components"]) == 3:
            grid["weights"] = settings.get("triple_weights", [[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]])
    return list(ParameterGrid(grid))


class RepresentationClassifier:
    def __init__(self, spec, parameters, seed=2035, batch_size=128):
        self.spec, self.parameters = deepcopy(spec), deepcopy(parameters)
        self.seed, self.batch_size = seed, batch_size

    def _matrix(self, matrices, fit=False):
        pieces = []
        if fit:
            self.transforms_ = {}
        for name in self.spec["components"]:
            values = matrices[name]
            if name not in BINARY:
                values = finite_or_nan(values)
                if fit:
                    self.transforms_[name] = continuous_transformer().fit(values)
                values = self.transforms_[name].transform(values)
            pieces.append(values)
        return np.concatenate(pieces, axis=1)

    def fit(self, bank, train, y):
        self.train_ = np.asarray(train, dtype=int).copy()
        self.signature_ = bank.signature
        self.reference_ = {name: bank.matrices[name][train].copy() for name in self.spec["components"]}
        p = self.parameters
        weight = float(p.get("positive_weight", 1))
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("positive_weight must be positive and finite")
        if self.spec["kind"] == "lr":
            matrix = self._matrix(self.reference_, fit=True)
            self.estimator_ = LogisticRegression(C=p.get("C", 0.1), solver="liblinear",
                class_weight={0: 1, 1: weight}, random_state=self.seed, max_iter=p.get("max_iter", 3000))
            self.kernel_diagnostics_ = None
        else:
            if len(train) > p.get("max_train_rows", 10000) or len(train)**2*8/1024**2 > p.get("max_kernel_mb", 768):
                raise ValueError("Training kernel exceeds max_train_rows or max_kernel_mb")
            self.weights_ = np.asarray(p.get("weights", [1] * len(self.spec["components"])), dtype=float)
            if self.weights_.shape != (len(self.spec["components"]),) or not np.isfinite(self.weights_).all() or (self.weights_ < 0).any() or self.weights_.sum() <= 0:
                raise ValueError("Invalid component weights")
            self.weights_ /= self.weights_.sum()
            matrix = bank.combined(self.spec["components"], self.weights_, train, train, p.get("gamma_factor", 1.0))
            self.kernel_diagnostics_ = validate_kernel(matrix)
            self.transforms_ = {}
            for name in self.spec["components"]:
                if name not in BINARY:
                    transform = continuous_transformer().fit(finite_or_nan(self.reference_[name]))
                    self.reference_[name] = transform.transform(finite_or_nan(self.reference_[name]))
                    self.transforms_[name] = transform
            self.estimator_ = SVC(kernel="precomputed", C=p.get("C", 1), class_weight={0: 1, 1: weight},
                                  random_state=self.seed, cache_size=128)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            self.estimator_.fit(matrix, y)
        return self

    def decision_indices(self, bank, query):
        if self.signature_ != bank.signature:
            raise ValueError("Representation signature differs")
        if self.spec["kind"] == "lr":
            return self.decision_function({name: bank.matrices[name][query] for name in self.spec["components"]})
        if not len(query):
            return np.empty(0)
        # Validation populations are bounded by the labeled collection. Cache the
        # complete validation-to-train component so C/weight trials reuse it.
        matrix = bank.combined(self.spec["components"], self.weights_, self.train_, query,
                               self.parameters.get("gamma_factor", 1.0))
        return self.estimator_.decision_function(matrix)

    def decision_function(self, matrices):
        n = len(matrices[self.spec["components"][0]])
        result = []
        for start in range(0, n, self.batch_size):
            values = {name: matrices[name][start:start+self.batch_size] for name in self.spec["components"]}
            if self.spec["kind"] == "lr":
                kernel = self._matrix(values)
            else:
                kernel = np.zeros((min(self.batch_size, n-start), len(self.train_)))
                for name, weight in zip(self.spec["components"], self.weights_):
                    query = values[name]
                    if name not in BINARY:
                        query = self.transforms_[name].transform(finite_or_nan(query))
                    kernel += weight * component_kernel(query, self.reference_[name], binary=name in BINARY,
                                                         gamma_factor=self.parameters.get("gamma_factor", 1.0))
            result.append(self.estimator_.decision_function(kernel))
        return np.concatenate(result) if result else np.empty(0)


def validate_inner_splits(train, splits, y, groups):
    counts = np.zeros(len(train), dtype=int)
    for tr, va in splits:
        tr, va = np.asarray(tr), np.asarray(va)
        if (not len(tr) or not len(va) or min(tr.min(), va.min()) < 0
                or max(tr.max(), va.max()) >= len(train)
                or len(np.unique(tr)) != len(tr) or len(np.unique(va)) != len(va)):
            raise ValueError("Invalid/repeated inner indices")
        if set(tr) & set(va) or set(groups[train[tr]]) & set(groups[train[va]]):
            raise ValueError("Group leakage in inner folds")
        if len(np.unique(y[train[tr]])) != 2 or len(np.unique(y[train[va]])) != 2:
            raise ValueError("Inner partitions need both activity classes")
        counts[va] += 1
    if not np.all(counts == 1):
        raise ValueError("Inner OOF coverage must be exactly once per molecule")


def select_representation(name, bank, train, y, splits, groups, config, seed):
    validate_inner_splits(train, splits, y, groups)
    spec = model_catalog()[name]
    best, best_oof, best_ap, history = None, None, -np.inf, []
    candidates = parameters(name, spec, config)
    if not candidates:
        raise ValueError(f"Empty grid for {name}")
    if len(candidates) > config["embeddings"].get("max_candidates", 36):
        raise ValueError(f"Grid for {name} exceeds max_candidates; use a small explicit grid")
    for p in candidates:
        oof = np.full(len(train), np.nan)
        for tr, va in splits:
            model = RepresentationClassifier(spec, p, seed, bank.batch_size).fit(bank, train[tr], y[train[tr]])
            oof[va] = model.decision_indices(bank, train[va])
        if not np.isfinite(oof).all():
            raise ValueError("Nonfinite inner OOF logits")
        ap = float(average_precision_score(y[train], oof))
        history.append({"parameters": p, "inner_oof_AP": ap})
        if ap > best_ap:
            best, best_oof, best_ap = p, oof.copy(), ap
    model = RepresentationClassifier(spec, best, seed, bank.batch_size).fit(bank, train, y[train])
    return model, best_oof, {"selected": best, "inner_oof_AP": best_ap, "search": history,
                             "kernel_diagnostics": model.kernel_diagnostics_}


class LateFusion:
    def __init__(self, baseline, candidate, reference_a, reference_b, alpha):
        self.baseline, self.candidate = baseline, candidate
        self.reference_a, self.reference_b, self.alpha = reference_a, reference_b, alpha

    def _combine(self, a, b):
        scores = self.alpha * self.reference_a.transform(a) + (1-self.alpha) * self.reference_b.transform(b)
        return logit(np.clip(scores, 1e-7, 1-1e-7))

    def decision_indices(self, bank, query):
        return self._combine(self.baseline.decision_indices(bank, query), self.candidate.decision_indices(bank, query))

    def decision_function(self, matrices):
        return self._combine(self.baseline.decision_function(matrices), self.candidate.decision_function(matrices))


def select_late_fusion(models, logits, y, candidates, alphas):
    if not candidates or any(name not in models or name not in logits or name in {"M0", "M14", "LF"} for name in candidates):
        raise ValueError("Late fusion requires fitted new-representation candidates")
    for values in logits.values():
        if np.asarray(values).shape != np.asarray(y).shape or not np.isfinite(values).all():
            raise ValueError("Late-fusion inner OOF predictions must align with labels")
    chosen = max(candidates, key=lambda name: average_precision_score(y, logits[name]))
    a, b = EmpiricalRank().fit(logits["M14"]), EmpiricalRank().fit(logits[chosen])
    history, best, value, best_logits = [], None, -np.inf, None
    for alpha in alphas:
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("Late-fusion alpha must be in [0,1]")
        scores = alpha*a.transform(logits["M14"]) + (1-alpha)*b.transform(logits[chosen])
        ap = float(average_precision_score(y, scores))
        history.append({"M14_weight": alpha, "inner_oof_AP": ap})
        if ap > value:
            best, value, best_logits = alpha, ap, logit(np.clip(scores, 1e-7, 1-1e-7))
    if best is None:
        raise ValueError("Empty late-fusion grid")
    return LateFusion(models["M14"], models[chosen], a, b, best), best_logits, {
        "selected": {"new_model": chosen, "M14_weight": best}, "search": history,
        "candidate_AP": {name: float(average_precision_score(y, logits[name])) for name in candidates}}
