"""Training-only representation diagnostics, independent of downstream learners."""
import numpy as np


def centered_alignment(kernel, target):
    a, b = [m - m.mean(0, keepdims=True) - m.mean(1, keepdims=True) + m.mean()
            for m in (np.asarray(kernel, dtype=float), np.asarray(target, dtype=float))]
    return float(np.sum(a*b) / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-15))


def feature_kernel(values):
    """Linear kernel after centering and standardizing nonconstant coordinates."""
    z = np.asarray(values, dtype=float)
    centered = z - z.mean(0)
    scale = z.std(0)
    z = centered / np.where(scale > 1e-10, scale, 1.)
    return z @ z.T


def feature_diagnostics(values, residuals, teacher_kernel, seed, permutations=20):
    z = np.asarray(values, dtype=float)
    variance = z.var(0)
    active = variance > 1e-10
    singular = np.linalg.svd(z-z.mean(0), compute_uv=False)
    energy = singular**2
    weights = energy / max(energy.sum(), 1e-15)
    weights = weights[weights > 0]
    effective_rank = float(np.exp(-np.sum(weights*np.log(weights)))) if len(weights) else 0.
    correlation = np.corrcoef(z[:, active], rowvar=False) if active.sum() > 1 else np.eye(1)
    off_diagonal = np.abs(correlation[np.triu_indices(len(correlation), k=1)])
    kernel = feature_kernel(z)
    target = np.outer(residuals, residuals)
    alignment = centered_alignment(kernel, target)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        permuted = rng.permutation(residuals)
        null.append(centered_alignment(kernel, np.outer(permuted, permuted)))
    return {"samples": len(z), "features": z.shape[1], "variance_mean": float(variance.mean()),
        "near_constant_fraction": float((~active).mean()), "effective_rank": effective_rank,
        "high_correlation_fraction": float((off_diagonal > .95).mean()) if len(off_diagonal) else 0.,
        "residual_CKA": alignment, "tanimoto_CKA": centered_alignment(kernel, teacher_kernel),
        "permutation_CKA_mean": float(np.mean(null)) if null else None,
        "permutation_CKA_sd": float(np.std(null)) if null else None,
        "feature_array_mib": float(z.nbytes/1024**2),
        "usage": "Training-only diagnostics; not an unbiased estimate of predictive gain"}


def shot_diagnostics(values, shots, seed, repeats=5):
    """Independent Pauli sampling; no hardware noise or joint measurement model."""
    rng = np.random.default_rng(seed)
    expectation = np.clip(np.asarray(values, dtype=float), -1, 1)
    rows = []
    kernel = feature_kernel(expectation)
    for count in shots:
        errors, alignments = [], []
        for _ in range(repeats):
            sampled = 2*rng.binomial(count, (expectation+1)/2)/count-1
            errors.append(float(np.sqrt(np.mean((sampled-expectation)**2))))
            alignments.append(centered_alignment(feature_kernel(sampled), kernel))
        rows.append({"shots_per_observable": int(count), "rmse_mean": float(np.mean(errors)),
                     "kernel_CKA_mean": float(np.mean(alignments)), "repeats": repeats})
    return {"method": "Independent binomial Pauli measurements; ideal state, no device noise", "results": rows}
