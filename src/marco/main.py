"""Marco's feature extractor with fold-local PCA/PLS to 8 or 12 inputs.

Fit a separate instance inside each training fold, then call ``transform`` on
validation or inference inputs. Qiskit is only required by the quantum stage.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from dreamq.residual_quantum_kernel.representations import RepresentationTransformer
from marco.preprocessing import make_preprocessor, fit_preprocessor


def make_pca8_preprocessor(seed=2035, max_dense_mb=1024):
    """Median imputation, standardization, PCA(8), then bounded circuit angles.

    Dense and sparse molecular inputs share the same PCA path. The fitted
    transformer reports retained variance through ``diagnostics()``.
    """
    return RepresentationTransformer(
        {"compression": "pca", "components": 8, "max_dense_mb": max_dense_mb}, seed
    )


class QuantumFeatureExtractor(TransformerMixin, BaseEstimator):
    """One reduced coordinate per qubit; 2*n or 5*n measured observables."""

    def __init__(self, seed=2035, observables="z_zz", block_size=64,
                 alignment_scales=None, alignment_samples=64, alignment_penalty=1e-4,
                 max_dense_mb=1024, reduction="pca", components=8, device="cpu",
                 alignment_sampling="uniform"):
        self.seed = seed
        self.observables = observables
        self.block_size = block_size
        self.alignment_scales = alignment_scales
        self.alignment_samples = alignment_samples
        self.alignment_penalty = alignment_penalty
        self.max_dense_mb = max_dense_mb
        self.reduction, self.components, self.device = reduction, components, device
        self.alignment_sampling = alignment_sampling

    def fit(self, X, y=None, residuals=None):
        # Optional quantum dependencies do not prevent using/testing PCA alone.
        from marco import qfe_circuit as qf

        if self.observables not in ("z_zz", "rich") or self.block_size < 1:
            raise ValueError("Invalid observable set or block size")
        if getattr(self, "device", "cpu") != "cpu":
            from marco.simulation import cuda_info
            self.execution_ = cuda_info(self.device)
        else:
            self.execution_ = {"device": "cpu", "name": "NumPy real statevectors"}
        self.preprocessor_ = make_preprocessor(self.reduction, self.components, self.seed, self.max_dense_mb)
        fit_preprocessor(self.preprocessor_, X, self.reduction, y, residuals)
        inputs = self.preprocessor_.transform(X)
        self.n_features_in_ = X.shape[1]
        self.n_qubits_ = inputs.shape[1]
        correlation = qf.mi_matrix(inputs, random_state=self.seed)

        edges = qf.maximum_information_ring(correlation)
        self.coupling_map_ = [tuple(sorted(map(int, edge))) for edge in edges]
        self.strengths_ = np.asarray([correlation[i, j] for i, j in self.coupling_map_])
        # Alpha and circuit must use the same selected interactions.
        self.correlation_ = np.zeros_like(correlation)
        for (i, j), strength in zip(self.coupling_map_, self.strengths_):
            self.correlation_[i, j] = self.correlation_[j, i] = strength

        self.base_correlation_ = self.correlation_.copy()
        self.angle_scale_ = 1.
        self._build_circuit(1.)
        self.alignment_history_ = []
        if self.alignment_scales is not None:
            from marco.diagnostics import centered_alignment, feature_kernel
            if residuals is None or np.asarray(residuals).shape != (len(inputs),):
                raise ValueError("Residual alignment requires one training OOF residual per row")
            if not self.alignment_scales:
                raise ValueError("Residual alignment needs at least one scale candidate")
            indices = alignment_indices(y, residuals, self.alignment_samples, self.seed,
                                        self.alignment_sampling)
            self.alignment_indices_ = indices
            target = np.outer(np.asarray(residuals)[indices], np.asarray(residuals)[indices])
            best = None
            for angle_scale, coupling_scale in self.alignment_scales:
                if angle_scale <= 0 or coupling_scale <= 0:
                    raise ValueError("Circuit scales must be positive")
                self.angle_scale_ = float(angle_scale)
                self._build_circuit(float(coupling_scale))
                projected = self._project_angles(inputs[indices])
                alignment = centered_alignment(feature_kernel(projected), target)
                penalty = self.alignment_penalty * (np.log(angle_scale)**2 + np.log(coupling_scale)**2)
                objective = alignment - penalty
                self.alignment_history_.append({"angle_scale": float(angle_scale),
                    "coupling_scale": float(coupling_scale), "residual_CKA": alignment,
                    "objective": float(objective)})
                if best is None or objective > best[0]:
                    best = (objective, float(angle_scale), float(coupling_scale))
            self.angle_scale_ = best[1]
            self._build_circuit(best[2])
        return self

    def _build_circuit(self, coupling_scale):
        from qiskit.quantum_info import SparsePauliOp
        from marco import qfe_circuit as qf

        self.coupling_scale_ = coupling_scale
        self.correlation_ = self.base_correlation_ * coupling_scale
        self.circuit_, self.input_parameters_, _, self.alpha_parameter_ = (
            qf.feature_extraction_circuit(
                self.n_qubits_, coupling_map=self.coupling_map_, couplings=self.strengths_ * coupling_scale
            )
        )
        # Construct observables by wire index, including Qiskit's endianness.
        terms = [("Z", (i,)) for i in range(self.n_qubits_)]
        terms += [("ZZ", edge) for edge in self.coupling_map_]
        if self.observables == "rich":
            terms += [("X", (i,)) for i in range(self.n_qubits_)]
            terms += [("XX", edge) for edge in self.coupling_map_]
            terms += [("XZ", edge) for edge in self.coupling_map_]
        self.observable_terms_ = terms
        self.observables_ = []
        for operators, support in terms:
            label = ["I"] * self.n_qubits_
            for operator, wire in zip(operators, support):
                label[self.n_qubits_ - 1 - wire] = operator
            self.observables_.append(SparsePauliOp("".join(label)))

    def transform(self, X):
        check_is_fitted(self, "circuit_")
        inputs = self.preprocessor_.transform(X)
        if len(inputs) == 0:
            return np.empty((0, len(self.observables_)))
        return np.concatenate([self._project_angles(inputs[start:start+self.block_size])
                               for start in range(0, len(inputs), self.block_size)])

    def _project_angles(self, inputs):
        from marco import qfe_circuit as qf

        inputs = inputs * self.angle_scale_
        alphas = qf.get_alphas_list(inputs, self.correlation_)
        if getattr(self, "device", "cpu") != "cpu":
            from marco.simulation import project_cuda
            return project_cuda(inputs, alphas, self.n_qubits_, self.coupling_map_,
                                self.strengths_*self.coupling_scale_, self.observable_terms_, self.device)
        # H, RY and the ZY/YZ rotations preserve real amplitudes. Simulate the
        # actual Pauli rotations in batches, retaining Qiskit as the reference
        # circuit. Tests compare all observables against independent Qiskit runs.
        indices = np.arange(2**self.n_qubits_)
        signs = [1.-2*((indices >> wire)&1) for wire in range(self.n_qubits_)]
        state = np.full((len(inputs), len(indices)), 1/np.sqrt(len(indices)))

        def rotate(y_wire, theta, z_wire=None):
            nonlocal state
            sign = signs[y_wire] if z_wire is None else signs[y_wire]*signs[z_wire]
            flipped = state[:, indices ^ (1 << y_wire)]
            state = np.cos(theta[:, None]/2)*state - np.sin(theta[:, None]/2)*sign[None, :]*flipped

        for wire in range(self.n_qubits_):
            rotate(wire, -4*inputs[:, wire]*alphas)
        strengths = self.strengths_*self.coupling_scale_
        for (i, j), strength in zip(self.coupling_map_, strengths):
            rotate(j, -4*strength*alphas, z_wire=i)
        for (i, j), strength in zip(self.coupling_map_, strengths):
            rotate(i, -4*strength*alphas, z_wire=j)
        result = []
        for operators, support in self.observable_terms_:
            mask, sign = 0, np.ones(len(indices))
            for operator, wire in zip(operators, support):
                if operator == "X":
                    mask ^= 1 << wire
                else:
                    sign *= signs[wire]
            result.append(np.einsum("bi,bi,i->b", state, state[:, indices ^ mask], sign))
        return np.column_stack(result)


def alignment_indices(y, residuals, samples, seed, sampling):
    rng = np.random.default_rng(seed)
    size = min(samples, len(residuals))
    if sampling == "uniform":
        return rng.choice(len(residuals), size, replace=False)
    if sampling != "active_hard_random" or y is None:
        raise ValueError("Active alignment sampling requires training labels")
    labels = np.asarray(y)
    active = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if len(active) >= size:
        raise ValueError("Increase alignment_samples to include all training positives and negatives")
    # All actives, then half hard false positives and half random remaining negatives.
    remaining = size-len(active)
    hard = negative[np.argsort(-np.abs(np.asarray(residuals)[negative]), kind="stable")[:remaining//2]]
    candidates = np.setdiff1d(negative, hard)
    random = rng.choice(candidates, remaining-len(hard), replace=False)
    return np.concatenate([active, hard, random])
