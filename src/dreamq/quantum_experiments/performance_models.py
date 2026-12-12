"""Train-local classical predictors for the nested multiview performance suite.

All predictions are raw log odds.  ``residual_tanimoto`` learns a correction
against *supplied out-of-fold* log odds and requires a new offset at inference;
it never manufactures an in-sample teacher target.  The caller owns splitting,
candidate selection, and cross fitting.  No validation data enter ``fit``.
"""
from importlib.util import find_spec
from inspect import signature

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


KINDS = (
    "logistic_l2", "logistic_l1", "extra_trees", "hist_gradient_boosting",
    "lightgbm", "xgboost", "tanimoto", "residual_tanimoto",
)


def available_classical_models():
    """Return supported kinds whose optional backend is available locally."""
    return tuple(kind for kind in KINDS
                 if kind not in {"lightgbm", "xgboost"} or find_spec(kind) is not None)


def _matrix(values, max_dense_mb=1024):
    if sparse.issparse(values):
        required = values.shape[0] * values.shape[1] * np.dtype(np.float64).itemsize
        if required > float(max_dense_mb) * 1024 ** 2:
            raise MemoryError(f"Dense feature matrix needs {required / 1024 ** 2:.1f} MiB, "
                              f"exceeding max_dense_mb={max_dense_mb}")
        values = values.astype(np.float64).toarray()
    else:
        values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("X must be a two-dimensional nonempty feature matrix")
    return values


def _logit(probabilities):
    probabilities = np.clip(probabilities, 1e-8, 1 - 1e-8)
    return np.log(probabilities) - np.log1p(-probabilities)


def tanimoto_kernel(left, right, block_size=256):
    """Dot-product Tanimoto for nonnegative binary or continuous fingerprints.

    An empty fingerprint has similarity one to another empty fingerprint.
    Query blocks bound temporary matrix multiplication memory.
    """
    left, right = _matrix(left), _matrix(right)
    if left.shape[1] != right.shape[1]:
        raise ValueError("Tanimoto matrices must have the same feature count")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Tanimoto fingerprints must be finite")
    if np.any(left < 0) or np.any(right < 0):
        raise ValueError("Tanimoto fingerprints must be nonnegative")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    answer = np.empty((len(left), len(right)), dtype=np.float64)
    right_norm = np.einsum("ij,ij->i", right, right)
    for start in range(0, len(left), block_size):
        rows = left[start:start + block_size]
        dot = rows @ right.T
        denominator = np.einsum("ij,ij->i", rows, rows)[:, None] + right_norm - dot
        np.divide(dot, denominator, out=answer[start:start + len(rows)], where=denominator > 0)
        answer[start:start + len(rows)][denominator <= 0] = 1.
    return np.clip(answer, 0., 1.)


class ClassicalPredictor:
    """Small fixed-budget classifier with partition-local preprocessing.

    ``fit(X, y, offset_oof=None)`` returns self. ``score(X, offset=None)``
    accepts dense or scipy sparse matrices and returns one finite log-odds
    score per row. Sparse densification is bounded by ``max_dense_mb``
    (default 1024). ``predict_proba`` is provided
    for convenience; probability calibration belongs to the caller's OOF
    stacker.  ``options`` are passed as keyword arguments, with conservative
    defaults and a hard maximum of two native/estimator worker threads.
    """

    def __init__(self, kind, seed=0, **options):
        if kind not in KINDS:
            raise ValueError(f"Unknown classical predictor {kind!r}; choose from {KINDS}")
        self.kind, self.seed, self.options = kind, int(seed), dict(options)

    def _prepare(self, values, fit=False):
        values = _matrix(values, self.options.get("max_dense_mb", 1024))
        if fit:
            self.n_features_in_ = values.shape[1]
            # Explicit per-column fitting avoids warning-producing all-NaN
            # reductions, and preserves empty columns for query compatibility.
            self.medians_ = np.array([
                np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.
                for column in values.T
            ])
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Query feature count differs from the fitted matrix")
        values = np.where(np.isfinite(values), values, self.medians_[None, :])
        if self.kind.startswith("logistic") and (self.options.get("scale", True) or self.options.get("angle", False)):
            if fit:
                self.scaler_ = StandardScaler().fit(values)
            values = self.scaler_.transform(values)
            if self.options.get("angle", False):
                values = np.pi * np.tanh(values / 3.)
        return values

    def fit(self, X, y, offset_oof=None):
        y = np.asarray(y, dtype=np.float64)
        count = X.shape[0] if hasattr(X, "shape") else len(X)
        if y.ndim != 1 or len(y) != count or set(np.unique(y)) != {0., 1.}:
            raise ValueError("Training labels must be a one-dimensional binary array containing both classes")
        if self.kind == "residual_tanimoto":
            offset_oof = self._offset(offset_oof, len(y), "Training requires genuine offset_oof log odds")
        self.n_training_rows_ = len(y)
        with threadpool_limits(limits=2):
            values = self._prepare(X, fit=True)
            if "tanimoto" in self.kind:
                return self._fit_tanimoto(values, y, offset_oof)
            self.estimator_ = self._estimator(y)
            self.estimator_.fit(values, y)
        return self

    def _estimator(self, y):
        opts = self.options
        weight = opts.get("class_weight", None)
        if self.kind.startswith("logistic"):
            # sklearn 1.8+ expresses pure L1/L2 through l1_ratio.  Earlier
            # supported releases still need an explicit penalty for L1.
            penalty_parameter = signature(LogisticRegression).parameters.get("penalty")
            regularization = ({"l1_ratio": 1. if self.kind == "logistic_l1" else 0.}
                              if penalty_parameter is None or penalty_parameter.default == "deprecated"
                              else {"penalty": "l1" if self.kind == "logistic_l1" else "l2"})
            return LogisticRegression(
                C=float(opts.get("C", 1.)),
                **regularization,
                solver="liblinear" if self.kind == "logistic_l1" else "lbfgs",
                max_iter=int(opts.get("max_iter", 1000)), class_weight=weight,
                random_state=self.seed,
            )
        if self.kind == "extra_trees":
            return ExtraTreesClassifier(
                n_estimators=int(opts.get("n_estimators", 300)),
                max_depth=opts.get("max_depth", None),
                min_samples_leaf=int(opts.get("min_samples_leaf", 2)),
                max_features=opts.get("max_features", .5),
                class_weight=opts.get("class_weight", "balanced"),
                n_jobs=2, random_state=self.seed,
            )
        if self.kind == "hist_gradient_boosting":
            return HistGradientBoostingClassifier(
                learning_rate=float(opts.get("learning_rate", .05)),
                max_iter=int(opts.get("max_iter", opts.get("n_estimators", 180))),
                max_leaf_nodes=int(opts.get("max_leaf_nodes", 15)),
                max_depth=opts.get("max_depth", None),
                min_samples_leaf=int(opts.get("min_samples_leaf", 20)),
                l2_regularization=float(opts.get("reg_lambda", 10.)),
                class_weight=weight, early_stopping=False, random_state=self.seed,
            )
        if self.kind == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(
                n_estimators=int(opts.get("n_estimators", 300)),
                learning_rate=float(opts.get("learning_rate", .035)),
                num_leaves=int(opts.get("num_leaves", 15)),
                max_depth=int(opts.get("max_depth", -1)),
                min_child_samples=int(opts.get("min_child_samples", opts.get("min_samples_leaf", 20))),
                reg_alpha=float(opts.get("reg_alpha", .1)),
                reg_lambda=float(opts.get("reg_lambda", 10.)),
                colsample_bytree=float(opts.get("max_features", .8)),
                subsample=float(opts.get("subsample", .85)), subsample_freq=1,
                class_weight=weight, verbosity=-1, n_jobs=2, random_state=self.seed,
            )
        if self.kind == "xgboost":
            from xgboost import XGBClassifier
            ratio = np.sum(y == 0) / np.sum(y == 1)
            positive_weight = ratio if weight == "balanced" else float(opts.get("scale_pos_weight", 1.))
            return XGBClassifier(
                n_estimators=int(opts.get("n_estimators", 300)),
                learning_rate=float(opts.get("learning_rate", .035)),
                max_depth=int(opts.get("max_depth", 3)),
                min_child_weight=float(opts.get("min_child_weight", 3.)),
                reg_alpha=float(opts.get("reg_alpha", .1)),
                reg_lambda=float(opts.get("reg_lambda", 10.)),
                subsample=float(opts.get("subsample", .85)),
                colsample_bytree=float(opts.get("max_features", .8)),
                objective="binary:logistic", tree_method="hist", eval_metric="logloss",
                scale_pos_weight=positive_weight, n_jobs=2, random_state=self.seed,
            )
        raise ValueError(f"No estimator for {self.kind}")

    @staticmethod
    def _offset(offset, count, message):
        if offset is None:
            raise ValueError(message)
        offset = np.asarray(offset, dtype=np.float64)
        if offset.shape != (count,) or not np.isfinite(offset).all():
            raise ValueError("Offset must contain one finite log odds value per row")
        return offset

    def _fit_tanimoto(self, values, y, offset_oof):
        if np.any(values < 0):
            raise ValueError("Tanimoto fingerprints must be nonnegative")
        residual = self.kind == "residual_tanimoto"
        self.strength_ = float(self.options.get("strength", 1.))
        if not np.isfinite(self.strength_) or self.strength_ < 0:
            raise ValueError("strength must be finite and nonnegative")
        if residual and self.strength_ == 0:
            self.landmark_indices_ = np.empty(0, dtype=int)
            self.coefficients_ = np.empty(0)
            self.intercept_ = 0.
            return self
        count = min(int(self.options.get("landmarks", 128)), len(y))
        if count < 1:
            raise ValueError("At least one landmark is required")
        rng = np.random.default_rng(self.seed)
        positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        positive_count = min(len(positive), max(1, int(np.ceil(count * .25))))
        selected = list(rng.choice(positive, positive_count, replace=False))
        available = np.setdiff1d(np.arange(len(y)), selected)
        selected.extend(rng.choice(available, count - len(selected), replace=False))
        self.landmark_indices_ = np.array(selected, dtype=int)
        self.landmarks_ = values[self.landmark_indices_].copy()
        gram = tanimoto_kernel(self.landmarks_, self.landmarks_)
        eigenvalues, vectors = np.linalg.eigh(gram)
        self.whitening_ = (vectors / np.sqrt(np.maximum(eigenvalues, 1e-6))) @ vectors.T
        features = tanimoto_kernel(values, self.landmarks_) @ self.whitening_
        offset = offset_oof if residual else np.zeros(len(y))
        C = float(self.options.get("C", 1.))
        if C <= 0 or not np.isfinite(C):
            raise ValueError("Tanimoto readout C must be positive and finite")
        penalty = float(self.options.get("reg_lambda", .001 / C))
        if penalty <= 0 or not np.isfinite(penalty):
            raise ValueError("Tanimoto regularization must be positive and finite")

        def objective(parameters):
            coefficients, intercept = parameters[:-1], parameters[-1]
            log_odds = offset + features @ coefficients + intercept
            loss = np.mean(np.logaddexp(0., log_odds) - y * log_odds)
            # The intercept is also regularized for the residual head: with 39
            # positives it otherwise cheaply distorts teacher calibration.
            intercept_penalty = .01 if residual else 1e-8
            loss += .5 * penalty * (coefficients @ coefficients) + .5 * intercept_penalty * intercept ** 2
            error = (expit(log_odds) - y) / len(y)
            gradient = np.r_[features.T @ error + penalty * coefficients,
                             np.sum(error) + intercept_penalty * intercept]
            return loss, gradient

        initial = np.zeros(features.shape[1] + 1)
        if not residual:
            initial[-1] = _logit(np.mean(y))
        fitted = minimize(objective, initial, jac=True, method="L-BFGS-B",
                          options={"maxiter": int(self.options.get("max_iter", 150)), "ftol": 1e-10})
        self.coefficients_, self.intercept_ = fitted.x[:-1], float(fitted.x[-1])
        self.optimization_ = {"converged": bool(fitted.success), "iterations": int(fitted.nit),
                              "initial_loss": float(objective(initial)[0]), "final_loss": float(fitted.fun)}
        return self

    def score(self, X, offset=None):
        with threadpool_limits(limits=2):
            values = self._prepare(X)
            if "tanimoto" in self.kind:
                residual = self.kind == "residual_tanimoto"
                if residual:
                    offset = self._offset(offset, len(values), "Residual inference requires query offset log odds")
                    if self.strength_ == 0:
                        return offset.copy()
                features = tanimoto_kernel(values, self.landmarks_) @ self.whitening_
                scores = self.strength_ * (features @ self.coefficients_ + self.intercept_)
                return offset + scores if residual else scores
            if self.kind.startswith("logistic"):
                return self.estimator_.decision_function(values)
            return _logit(self.estimator_.predict_proba(values)[:, 1])

    def predict_proba(self, X, offset=None):
        positive = expit(self.score(X, offset))
        return np.column_stack([1 - positive, positive])


def classical_candidates(specs, X, y, seed=0, offset_oof=None):
    """Fit a named dictionary of fixed specs; never select using these labels.

    A spec is ``{'kind': 'logistic_l2', 'C': 1., ...}``.  The caller selects
    or stacks the resulting predictors exclusively on held-out OOF scores.
    """
    return {name: ClassicalPredictor(seed=seed, **spec).fit(X, y, offset_oof)
            for name, spec in specs.items()}
