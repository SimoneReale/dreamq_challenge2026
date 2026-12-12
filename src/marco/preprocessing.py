"""Fold-local PCA / supervised PLS coordinates and explicit feature names."""
import re
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from dreamq.residual_quantum_kernel.descriptors import AngleScaler
from dreamq.residual_quantum_kernel.representations import RepresentationTransformer, dense


def feature_spec(name):
    if name == "raw":
        return {"quantum": False, "reduction": "raw", "components": None}
    if name.startswith("quantum_"):
        match = re.fullmatch(r"quantum_(?:(pca|pls_y|pls_residual)(8|12)_)?(fixed|residual)_(z|rich)(_concat)?", name)
        if not match:
            raise ValueError(f"Unknown feature variant: {name}")
        reduction, components, training, observables, concatenate = match.groups()
        return {"quantum": True, "reduction": reduction or "pca", "components": int(components or 8),
                "trained": training == "residual", "observables": "rich" if observables == "rich" else "z_zz",
                "concatenate": bool(concatenate)}
    match = re.fullmatch(r"(pca|pls_y|pls_residual)(8|12)(_scores)?", name)
    if not match:
        raise ValueError(f"Unknown feature variant: {name}")
    return {"quantum": False, "reduction": match[1], "components": int(match[2]),
            "unbounded_scores": bool(match[3])}


def reduced_scores(preprocessor, X):
    """Use a fitted PCA/PLS to return components before bounded angle encoding.

    The quantum branch uses this same reducer through its angle-transform path.
    The downstream Corrector fits the final feature standardization on training.
    """
    if X.shape[0] == 0:
        return np.empty((0, preprocessor.output_dimensions_))
    maximum_mb = (preprocessor.settings.get("max_dense_mb", 1024)
                  if isinstance(preprocessor, RepresentationTransformer) else preprocessor.max_dense_mb)
    clean = preprocessor.imputer.transform(AngleScaler._clean(dense(X, maximum_mb)))
    return preprocessor.reducer.transform(preprocessor.input_scaler.transform(clean))


class PLSPreprocessor:
    """PLSRegression scores, standardized and bounded exactly like PCA inputs.

    The caller supplies training labels or training OOF teacher residuals only.
    The regression output is not the final molecular classifier.
    """
    def __init__(self, components=8, target="y", max_dense_mb=1024):
        self.components, self.target, self.max_dense_mb = components, target, max_dense_mb

    def fit(self, X, y):
        if self.components > min(X.shape):
            raise ValueError("Compression needs components <= min(training rows,input dimensions)")
        target = np.asarray(y, dtype=float)
        if target.shape != (X.shape[0],) or not np.isfinite(target).all() or np.std(target) < 1e-12:
            raise ValueError("PLS needs one finite, nonconstant training target per row")
        clean = AngleScaler._clean(dense(X, self.max_dense_mb))
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(clean)
        imputed = self.imputer.transform(clean)
        self.input_scaler = StandardScaler().fit(imputed)
        standardized = self.input_scaler.transform(imputed)
        self.reducer = PLSRegression(n_components=self.components, scale=False, max_iter=1000)
        self.reducer.fit(standardized, target)
        reduced = self.reducer.transform(standardized)
        if not np.isfinite(reduced).all():
            raise ValueError("PLS produced nonfinite training coordinates")
        self.angles = AngleScaler().fit(reduced)
        self.input_dimensions_, self.output_dimensions_ = X.shape[1], self.components
        self.fit_rows_ = X.shape[0]
        # Descriptive reconstruction of X, not PCA explained variance or evidence of prediction.
        reconstructed = self.reducer.inverse_transform(reduced)
        total = np.sum((standardized-standardized.mean(0))**2)
        self.reconstruction_fraction_ = float(1-np.sum((standardized-reconstructed)**2)/max(total, 1e-12))
        self.effective_components_ = int(np.sum(np.std(reduced, axis=0) > 1e-12))
        return self

    def transform(self, X):
        clean = self.imputer.transform(AngleScaler._clean(dense(X, self.max_dense_mb)))
        return self.angles.transform(self.reducer.transform(self.input_scaler.transform(clean)))

    def diagnostics(self):
        return {"input_dimensions": self.input_dimensions_, "output_dimensions": self.output_dimensions_,
                "fit_rows": self.fit_rows_, "compression": "pls", "supervision_target": self.target,
                "explained_variance_ratio_sum": None, "X_reconstruction_fraction": self.reconstruction_fraction_,
                "effective_components": self.effective_components_}


def make_preprocessor(reduction="pca", components=8, seed=2035, max_dense_mb=1024):
    if reduction == "pca":
        return RepresentationTransformer({"compression": "pca", "components": components,
                                          "max_dense_mb": max_dense_mb}, seed)
    if reduction not in ("pls_y", "pls_residual"):
        raise ValueError(f"Unknown reduction: {reduction}")
    return PLSPreprocessor(components, "y" if reduction == "pls_y" else "teacher_oof_residual", max_dense_mb)


def fit_preprocessor(preprocessor, X, reduction, y=None, residuals=None):
    if reduction == "pca":
        return preprocessor.fit(X)
    target = y if reduction == "pls_y" else residuals
    if target is None:
        raise ValueError(f"{reduction} requires its training supervision target")
    return preprocessor.fit(X, target)
