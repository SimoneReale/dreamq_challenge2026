"""Classical heads with a fixed teacher offset and zero-centered corrections."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class OffsetLogistic:
    def __init__(self, regularization=.01, max_iter=500):
        self.regularization, self.max_iter = regularization, max_iter

    def fit(self, X, y, offset):
        design = np.column_stack([np.ones(len(X)), X])

        def objective(beta):
            logits = offset + design @ beta
            loss = np.mean(np.logaddexp(0, logits)-y*logits)
            loss += self.regularization * np.dot(beta, beta)/2
            gradient = design.T @ (expit(logits)-y)/len(y) + self.regularization*beta
            return loss, gradient

        result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                          options={"maxiter": self.max_iter, "ftol": 1e-10})
        if not result.success:
            raise RuntimeError(f"Offset logistic fit failed: {result.message}")
        self.coef_ = result.x
        return self

    def predict(self, X):
        return self.coef_[0] + X @ self.coef_[1:]


class Corrector:
    def __init__(self, backend, params, seed=2035, threads=2, device="cpu"):
        self.backend, self.params, self.seed, self.threads = backend, dict(params), seed, threads
        self.device = device

    def fit(self, X, y, offset, standalone=False):
        self.scaler_ = StandardScaler().fit(X)
        z = self.scaler_.transform(X)
        offset, y = np.asarray(offset), np.asarray(y)
        if self.backend == "logistic":
            self.model_ = OffsetLogistic(**self.params).fit(z, y, offset)
        elif self.backend == "ridge":
            probabilities = expit(offset)
            curvature = np.maximum(probabilities*(1-probabilities), 1e-4)
            # One regularized Newton step for logistic loss around the teacher.
            pseudo_residual = (y-probabilities)/curvature
            self.model_ = Ridge(solver="lsqr", **self.params).fit(z, pseudo_residual, sample_weight=curvature)
        elif self.backend == "xgboost":
            from xgboost import XGBClassifier
            self.model_ = XGBClassifier(objective="binary:logistic", base_score=.5,
                random_state=self.seed, n_jobs=self.threads, tree_method="hist", device=self.device, **self.params)
            self.model_.fit(z, y, base_margin=offset)
            if self.device != "cpu":
                import json
                actual = json.loads(self.model_.get_booster().save_config())["learner"]["generic_param"]["device"]
                if not actual.startswith("cuda"):
                    raise RuntimeError(f"XGBoost silently switched to {actual}; CUDA was requested")
        elif self.backend == "lightgbm":
            from lightgbm import LGBMClassifier
            self.model_ = LGBMClassifier(objective="binary", random_state=self.seed,
                n_jobs=self.threads, verbosity=-1, deterministic=True, force_col_wise=True, **self.params)
            if standalone:
                # Let LightGBM initialize from training prevalence. A zero
                # init_score can leave highly imbalanced heads at a single leaf.
                self.model_.fit(z, y)
            else:
                self.model_.fit(z, y, init_score=offset)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")
        return self

    def correction(self, X):
        z = self.scaler_.transform(X)
        if self.backend == "xgboost":
            # Explicit zero base margin returns only the learned tree correction.
            if getattr(self, "device", "cpu") != "cpu":
                from xgboost import DMatrix
                return self.model_.get_booster().predict(DMatrix(z, base_margin=np.zeros(len(z))), output_margin=True)
            return self.model_.predict(z, output_margin=True, base_margin=np.zeros(len(z)))
        if self.backend == "lightgbm":
            # LightGBM does not add training init_score at prediction time.
            return self.model_.booster_.predict(z, raw_score=True)
        return self.model_.predict(z)


class ResidualPredictor:
    """Serialized, refitted outer-fold model; accepts fingerprints and raw inputs."""
    def __init__(self, teacher, transformer=None, corrector=None, scale=0., mode="residual"):
        self.teacher, self.transformer, self.corrector = teacher, transformer, corrector
        self.scale, self.mode = scale, mode

    def predict_proba(self, fingerprints, inputs=None):
        from dreamq.residual_quantum_kernel.teacher import clipped_logit
        offset = clipped_logit(self.teacher.predict_proba(fingerprints))
        if self.mode == "standalone":
            offset = np.zeros(len(offset))
        if self.corrector is not None and self.scale != 0:
            offset = offset + self.scale * self.corrector.correction(self.transformer.transform(inputs))
        probabilities = expit(offset)
        return np.column_stack([1-probabilities, probabilities])
