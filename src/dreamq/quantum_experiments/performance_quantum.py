"""Matched, training-only kernel corrections to cross-fitted ensemble logits.

The caller supplies genuine out-of-fold logits for *this training partition*.
No test labels, full-fit training logits, or global representation transforms
belong in this API. Quantum terms are numerical state-vector simulations; their
matched controls establish predictive contribution, not computational speedup.
"""
from copy import deepcopy

import numpy as np
import torch
from scipy.linalg import solve_triangular

from dreamq.residual_quantum_kernel.residual_model import sample_landmarks, solve_inner
from .encoding_v3 import Coordinates
from .overnight_maps import OvernightKernel, pauli_features


SPECS = {
    'amplitude': {'kind': 'fidelity', 'family': 'amplitude', 'strength': 0.},
    'projected_amplitude': {'kind': 'projected', 'family': 'amplitude', 'strength': 0., 'projected': True},
    'rbf': {'kind': 'rbf', 'bandwidth': 1.},
}
for suffix, strength in [('010', .1), ('030', .3)]:
    for name, family in [('local', 'local_phase'), ('zz', 'quantum_phase')]:
        SPECS[f'{name}_{suffix}'] = {'kind': 'fidelity', 'family': family, 'strength': strength}
        if suffix == '030':
            SPECS[f'projected_{name}_{suffix}'] = {
                'kind': 'projected', 'family': family, 'strength': strength, 'projected': True}
DEFAULT_KINDS = (*SPECS, 'reupload_product', 'reupload_zz')


def candidate_name(kind, C):
    return f'{kind}__C{float(C):g}'


class ReuploadStates:
    """Fixed RY/RZ data reuploading with a matched product-state control.

    Each layer re-encodes random projections of the original fitted coordinates.
    Optional input-dependent ZZ gates occur between noncommuting RY layers.
    Product and entangling maps share every single-qubit angle and random draw.
    """
    def __init__(self, seed, qubits=6, layers=2, strength=.3):
        if not 2 <= qubits <= 8 or not 1 <= layers <= 4:
            raise ValueError('Reupload circuits require 2..8 qubits and 1..4 layers')
        if not np.isfinite(strength) or strength < 0:
            raise ValueError('Reupload entangling strength must be finite and nonnegative')
        self.seed, self.qubits, self.layers, self.strength = seed, qubits, layers, strength

    def fit(self, values):
        self.dimensions = values.shape[1]
        self.weights = np.random.default_rng(self.seed).normal(
            0, 1/np.sqrt(self.dimensions), (self.layers, 2, self.dimensions, self.qubits))
        basis = np.arange(2**self.qubits)
        self.signs = np.array([1.-2*((basis >> i) & 1) for i in range(self.qubits)])
        self.zero_indices = [basis[(basis & (1 << i)) == 0] for i in range(self.qubits)]
        self.edges = sorted({tuple(sorted((i, (i+1) % self.qubits))) for i in range(self.qubits)})
        return self

    def transform(self, values):
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.dimensions or not np.isfinite(values).all():
            raise ValueError('Reupload maps require aligned finite coordinates')
        states = np.zeros((len(values), 2**self.qubits), dtype=np.complex128)
        states[:, 0] = 1.
        for layer in range(self.layers):
            ry = np.pi*np.tanh(values@self.weights[layer, 0]/3)
            rz = np.pi*np.tanh(values@self.weights[layer, 1]/3)
            for bit, zero in enumerate(self.zero_indices):
                one = zero | (1 << bit)
                a, b = states[:, zero].copy(), states[:, one].copy()
                c, s = np.cos(ry[:, bit, None]/2), np.sin(ry[:, bit, None]/2)
                states[:, zero], states[:, one] = c*a-s*b, s*a+c*b
            phase = .5*rz@self.signs
            if self.strength:
                for i, j in self.edges:
                    phase += (.2*self.strength*ry[:, i]*ry[:, j])[:, None]*(self.signs[i]*self.signs[j])
            states *= np.exp(-1j*phase)
        return states

    def observables(self, values):
        states = self.transform(values)
        singles = pauli_features(states, self.qubits)
        pairs = np.stack([(abs(states)**2*(self.signs[i]*self.signs[j])).sum(1)
                          for i, j in self.edges], axis=1)
        return np.concatenate([singles, pairs], axis=1)


class ReuploadProjectedKernel:
    """Median-bandwidth RBF on bounded circuit observables, with Nyström heads."""
    def __init__(self, seed, indices, options, strength):
        self.seed, self.indices, self.options, self.strength = seed, indices, options, strength

    @staticmethod
    def distance(a, b):
        return np.maximum((a*a).sum(1)[:, None]+(b*b).sum(1)[None, :]-2*a@b.T, 0.)

    def fit_transform(self, values):
        self.map = ReuploadStates(self.seed, self.options['reupload_qubits'],
                                  self.options['reupload_layers'], self.strength).fit(values)
        self.landmarks = self.map.observables(values[self.indices])
        sampled = np.random.default_rng(self.seed).choice(len(values), min(len(values), 256), replace=False)
        reference = self.map.observables(values[sampled])
        distances = self.distance(reference, reference)[np.triu_indices(len(reference), 1)]
        distances = distances[distances > 1e-12]
        self.gamma = 1/(float(np.median(distances)) if len(distances) else 1.)
        gram = np.exp(-self.gamma*self.distance(self.landmarks, self.landmarks))
        self.cholesky = np.linalg.cholesky((gram+gram.T)/2+1e-6*np.eye(len(gram)))
        self.diagnostics = {'kind': 'reupload_projected', 'qubits': self.map.qubits,
                            'layers': self.map.layers, 'strength': self.strength,
                            'observable_dimensions': self.landmarks.shape[1],
                            'gamma': self.gamma, 'landmarks': len(self.landmarks),
                            'effective_rank': float(np.trace(gram)**2/np.sum(gram**2))}
        return self.transform(values)

    def transform(self, values):
        blocks = []
        for start in range(0, len(values), self.options['block_size']):
            observables = self.map.observables(values[start:start+self.options['block_size']])
            gram = np.exp(-self.gamma*self.distance(observables, self.landmarks))
            blocks.append(solve_triangular(self.cholesky, gram.T, lower=True).T)
        return np.concatenate(blocks) if blocks else np.empty((0, len(self.indices)))


class ResidualKernelBank:
    """Equal-capacity classical/quantum residual heads on train-fitted views.

    ``fit(X, y, offset_oof, seed, options)`` accepts exactly one raw view. Build
    separate banks for independent molecular representations. ``correction``
    returns a logit increment, so deployment adds it to the fitted ensemble's
    query logits. C=0 returns exact zeros without evaluating a kernel.
    """
    def fit(self, X, y, offset_oof, seed=0, options=None):
        self.options = deepcopy(options or {})
        self.seed = int(seed)
        y, offset_oof = np.asarray(y, dtype=float), np.asarray(offset_oof, dtype=float)
        n = X.shape[0]
        if y.shape != (n,) or offset_oof.shape != (n,):
            raise ValueError('Training labels and OOF offsets must align exactly with X')
        if not np.isfinite(y).all() or set(np.unique(y)) != {0., 1.}:
            raise ValueError('Residual fitting requires both finite binary classes')
        if not np.isfinite(offset_oof).all():
            raise ValueError('True OOF ensemble logits must be finite')
        self.kinds = tuple(self.options.get('kinds', DEFAULT_KINDS))
        if not self.kinds or len(set(self.kinds)) != len(self.kinds) or set(self.kinds)-set(DEFAULT_KINDS):
            raise ValueError('Kernel kinds must be unique supported names')
        self.C_candidates = tuple(sorted({0., *map(float, self.options.get('C_candidates', [.1, 1., 10.]))}))
        if any(not np.isfinite(C) or C < 0 for C in self.C_candidates):
            raise ValueError('C candidates must be finite and nonnegative')
        budget = int(self.options.get('kernel_landmarks', 64))
        if budget < 2:
            raise ValueError('At least two landmarks are required')
        input_settings = deepcopy(self.options.get('input', {
            'compression': 'none', 'components': X.shape[1], 'max_dense_mb': 512}))
        self.coordinates = Coordinates(input_settings, self.seed).fit(X)
        values = self.coordinates.transform(X)
        self.indices = sample_landmarks(y, budget, self.seed, 'class_aware', .25)
        map_options = {
            'max_qubits': int(self.options.get('max_qubits', 12)),
            'block_size': int(self.options.get('block_size', 128)),
            'reupload_qubits': int(self.options.get('reupload_qubits', 6)),
            'reupload_layers': int(self.options.get('reupload_layers', 2)),
        }
        if map_options['block_size'] < 1:
            raise ValueError('Kernel block size must be positive')
        if int(self.options.get('newton_steps', 30)) < 1:
            raise ValueError('Residual Newton steps must be positive')
        tensor = lambda value: torch.as_tensor(value, dtype=torch.float64)
        self.kernels, self.coefficients = {}, {}
        for kind in self.kinds:
            if kind.startswith('reupload_'):
                strength = 0. if kind == 'reupload_product' else float(self.options.get('reupload_strength', .3))
                kernel = ReuploadProjectedKernel(self.seed, self.indices, map_options, strength)
            else:
                spec = deepcopy(SPECS[kind])
                # A zero-strength configuration provides an exact attribution null.
                if 'phase_strength' in self.options and 'strength' in spec and spec['family'] != 'amplitude':
                    spec['strength'] = float(self.options['phase_strength'])
                kernel = OvernightKernel(spec, {'overnight_v4': map_options}, self.seed, self.indices)
            features = kernel.fit_transform(values)
            self.kernels[kind] = kernel
            identity = tensor(np.eye(features.shape[1]))
            for C in self.C_candidates:
                coefficients = np.zeros(features.shape[1])
                if C:
                    coefficients = solve_inner(tensor(features), identity, tensor(offset_oof), tensor(y),
                                               steps=int(self.options.get('newton_steps', 30)),
                                               regularization=.001/C, differentiable=False,
                                               solver='newton').detach().numpy()
                self.coefficients[kind, C] = coefficients
        self.candidate_names = tuple(candidate_name(kind, C) for kind in self.kinds for C in self.C_candidates)
        self.candidates = {candidate_name(kind, C): {'kind': kind, 'C': C,
                                                    'active_quantum': self.active_quantum(kind, C)}
                           for kind in self.kinds for C in self.C_candidates}
        self.audit = {
            'fit_rows': n, 'offset_source': 'caller_supplied_training_partition_OOF_ensemble_logits',
            'coordinates': self.coordinates.diagnostics(), 'landmark_indices': self.indices.tolist(),
            'C_candidates': list(self.C_candidates), 'kinds': list(self.kinds),
            'candidates': deepcopy(self.candidates),
            'kernels': {kind: kernel.diagnostics for kind, kernel in self.kernels.items()},
            'coefficient_norms': {candidate_name(kind, C): float(np.linalg.norm(coefficients))
                                  for (kind, C), coefficients in self.coefficients.items()},
        }
        return self

    def correction(self, X, kind, C):
        C = float(C)
        coefficients = self.coefficients[kind, C]
        if C == 0:
            return np.zeros(X.shape[0])
        values = self.coordinates.transform(X)
        return self.kernels[kind].transform(values)@coefficients

    def corrections(self, X):
        if X.shape[0] == 0:
            return {name: np.empty(0) for name in self.candidate_names}
        values = self.coordinates.transform(X)
        result = {}
        for kind in self.kinds:
            features = self.kernels[kind].transform(values)
            for C in self.C_candidates:
                result[candidate_name(kind, C)] = (features@self.coefficients[kind, C]
                                                    if C else np.zeros(X.shape[0]))
        return result

    correction_map = corrections

    def active_quantum(self, kind, C):
        if float(C) == 0 or np.linalg.norm(self.coefficients[kind, float(C)]) <= 1e-12:
            return False
        if kind.startswith('reupload_'):
            return kind == 'reupload_zz' and self.kernels[kind].strength > 0
        return self.kernels[kind].specification.get('family') == 'quantum_phase' and \
            self.kernels[kind].specification.get('strength', 0.) > 0
