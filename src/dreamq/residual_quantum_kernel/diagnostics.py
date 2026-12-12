"""Small-matrix quantum kernel diagnostics; never allocate population Gram matrices."""
import numpy as np


def kernel_diagnostics(kernel):
    k = np.asarray(kernel, dtype=float)
    symmetric = (k+k.T)/2
    eigenvalues = np.linalg.eigvalsh(symmetric)
    positive = eigenvalues.clip(0)
    p = positive/max(positive.sum(), 1e-15)
    nonzero = p[p > 0]
    off = k[~np.eye(len(k), dtype=bool)]
    return {"symmetry_error": float(np.max(np.abs(k-k.T))), "min_eigenvalue": float(eigenvalues.min()),
            "effective_rank": float(np.exp(-(nonzero*np.log(nonzero)).sum())),
            "condition_number_jitter_1e_8": float((positive.max()+1e-8)/(positive.min()+1e-8)),
            "kernel_variance": float(k.var()), "off_diagonal_quantiles": np.quantile(off, [0,.25,.5,.75,1]).tolist(),
            "nearly_constant": bool(off.std() < 1e-5)}
