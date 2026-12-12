"""Bounded reusable kernel components with training-fitted continuous transforms."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel

from .embedding_data import BINARY
from .model_zoo import tanimoto_kernel
from .utils import digest


def continuous_transformer():
    # Indicators and empty columns are learned from this training partition only.
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
                         StandardScaler())


def finite_or_nan(values):
    result = np.asarray(values, dtype=np.float64).copy()
    result[~np.isfinite(result)] = np.nan
    return result


def component_kernel(query, reference, *, binary: bool, gamma_factor: float = 1.0):
    if binary:
        if not np.isin(query, [0, 1]).all() or not np.isin(reference, [0, 1]).all():
            raise ValueError("Tanimoto components require finite binary vectors")
        return tanimoto_kernel(sparse.csr_matrix(query), sparse.csr_matrix(reference))
    if not np.isfinite(gamma_factor) or gamma_factor <= 0:
        raise ValueError("RBF gamma_factor must be finite and positive")
    return rbf_kernel(query, reference, gamma=gamma_factor / reference.shape[1])


def validate_kernel(matrix, *, square=True, psd_sample=128, tolerance=2e-5):
    values = np.asarray(matrix)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Kernel must be a finite matrix")
    result = {"shape": list(values.shape), "finite": True}
    if square:
        if values.shape[0] != values.shape[1]:
            raise ValueError("Training kernel must be square")
        # Check the whole matrix in bounded blocks, rather than copying its transpose.
        for start in range(0, len(values), 128):
            if not np.allclose(values[start:start+128], values[:, start:start+128].T, atol=tolerance):
                raise ValueError("Kernel is not symmetric")
        if not np.allclose(np.diag(values), 1, atol=tolerance):
            raise ValueError("Normalized kernel must have unit diagonal")
        idx = np.linspace(0, len(values)-1, min(len(values), psd_sample), dtype=int)
        minimum = float(np.linalg.eigvalsh(values[np.ix_(idx, idx)].astype(float)).min())
        if minimum < -tolerance:
            raise ValueError("Kernel PSD diagnostic failed")
        result.update(psd_sample=len(idx), minimum_sample_eigenvalue=minimum,
                      psd_basis="nonnegative sum of binary Tanimoto and RBF PSD kernels")
    return result


class KernelBank:
    """Disk LRU, scoped to a representation digest; never builds query x query.

    Keys include the exact training indices because imputation, indicators and
    standardization change with the training fold. No globally scaled RBF cache.
    """
    def __init__(self, matrices, signature, directory, *, cache_mb=2048, memory_mb=2048,
                 batch_size=128):
        self.matrices, self.signature = matrices, signature
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cache_bytes, self.memory_mb = int(cache_mb * 1024**2), float(memory_mb)
        self.batch_size = int(batch_size)
        if self.batch_size < 1 or self.cache_bytes <= 0 or self.memory_mb <= 0:
            raise ValueError("Kernel cache, memory budget and batch size must be positive")
        self.hits = self.misses = 0

    def guard(self, train_rows, query_rows):
        # Destination float64 + float32 component + libsvm working copy, plus a query block.
        estimated_mb = (20 * train_rows**2 + 16 * query_rows * train_rows) / 1024**2
        if estimated_mb > self.memory_mb:
            raise ValueError(f"Kernel working-set estimate {estimated_mb:.1f} MiB exceeds memory_mb={self.memory_mb}")
        return estimated_mb

    def component(self, name, train, query, gamma_factor=1.0):
        # Independent runs can share components. Serialize cache maintenance so
        # another run cannot evict a path between existence-check and mmap open.
        import fcntl
        with (self.directory / ".cache.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._component(name, train, query, gamma_factor)

    def _component(self, name, train, query, gamma_factor=1.0):
        train, query = np.asarray(train, dtype=int), np.asarray(query, dtype=int)
        self.guard(len(train), len(query))
        if len(train)*len(query)*4 > self.cache_bytes:
            raise ValueError("One kernel component exceeds kernel_cache_mb; increase the explicit cache budget")
        # Binary components do not depend on an RBF bandwidth.
        gamma_factor = 1.0 if name in BINARY else gamma_factor
        key = digest({"version": 1, "data": self.signature, "name": name,
                      "train": train.tolist(), "query": query.tolist(), "gamma": gamma_factor})
        path = self.directory / f"{key}.npy"
        if path.exists():
            self.hits += 1
            path.touch()
            return np.load(path, mmap_mode="r", allow_pickle=False)
        self.misses += 1
        binary = name in BINARY
        values = self.matrices[name]
        reference, queries = values[train], values[query]
        if not binary:
            transform = continuous_transformer().fit(finite_or_nan(reference))
            reference = transform.transform(finite_or_nan(reference))
            queries = transform.transform(finite_or_nan(queries))
        temporary = self.directory / f".{uuid4().hex}.npy"
        result = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                          shape=(len(query), len(train)))
        for start in range(0, len(query), self.batch_size):
            result[start:start+self.batch_size] = component_kernel(
                queries[start:start+self.batch_size], reference, binary=binary, gamma_factor=gamma_factor)
        result.flush()
        del result
        temporary.replace(path)
        self.prune(keep=path)
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def prune(self, keep=None):
        files = sorted(self.directory.glob("*.npy"), key=lambda p: p.stat().st_mtime_ns)
        size = sum(p.stat().st_size for p in files)
        for path in files:
            if size <= self.cache_bytes:
                break
            if path != keep:
                size -= path.stat().st_size
                path.unlink()

    def combined(self, components, weights, train, query, gamma_factor=1.0):
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(components),) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("Kernel weights must be finite, nonnegative and have positive sum")
        weights = weights / weights.sum()
        self.guard(len(train), len(query))
        result = np.zeros((len(query), len(train)), dtype=np.float64)
        for name, weight in zip(components, weights):
            if weight:
                component = self.component(name, train, query, gamma_factor)
                for start in range(0, len(query), self.batch_size):
                    result[start:start+self.batch_size] += weight * component[start:start+self.batch_size]
                del component
        return result
