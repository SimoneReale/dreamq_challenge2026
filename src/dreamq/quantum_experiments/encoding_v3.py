"""Matched linear/angle coordinates and anchored amplitude state encodings.

The full-input jobs preserve every coordinate in the initial amplitudes. Local
and ZZ phases depend on the molecule: a fixed common unitary alone would leave
all fidelity kernels unchanged. These custom encodings are CPU simulations.
"""
import numpy as np
from scipy.linalg import solve_triangular

from dreamq.residual_quantum_kernel.descriptors import AngleScaler
from dreamq.residual_quantum_kernel.representations import RepresentationTransformer, dense
from dreamq.residual_quantum_kernel.residual_model import sample_landmarks


class Coordinates:
    """Expose the exact training-fitted coordinates immediately before tanh."""
    def __init__(self, settings, seed):
        self.settings, self.seed = dict(settings), seed

    def fit(self, values):
        self.transformer = RepresentationTransformer(self.settings, self.seed).fit(values)
        return self

    def transform(self, values):
        t = self.transformer
        method = self.settings['compression']
        if method == 'none':
            values = dense(values, self.settings.get('max_dense_mb', 512))
        else:
            if method == 'pca':
                values = t.input_scaler.transform(t.imputer.transform(AngleScaler._clean(
                    dense(values, self.settings.get('max_dense_mb', 512)))))
            values = t.reducer.transform(values)
        return t.angles.scaler.transform(t.angles.imputer.transform(AngleScaler._clean(values)))

    def diagnostics(self):
        return self.transformer.diagnostics()


class AmplitudeStates:
    def __init__(self, family, seed, max_qubits=12, phase_strength=1.):
        if family not in ('amplitude','local_phase','quantum_phase'):
            raise ValueError('Unknown amplitude encoding family')
        self.family, self.seed = family, seed
        self.max_qubits, self.phase_strength = max_qubits, phase_strength

    def fit(self, values):
        self.dimensions = values.shape[1]
        self.qubits = max(1, int(np.ceil(np.log2(self.dimensions+1))))
        if self.qubits > self.max_qubits:
            raise ValueError(f'Amplitude encoding requires {self.qubits} qubits; budget is {self.max_qubits}')
        self.anchor = max(float(np.sqrt(np.mean(np.sum(values**2, axis=1)))), 1e-8)
        rng = np.random.default_rng(self.seed)
        self.weights = rng.normal(0, 1/np.sqrt(self.dimensions), (self.dimensions, self.qubits))
        basis = np.arange(2**self.qubits)
        self.signs = np.array([1.-2*((basis >> i) & 1) for i in range(self.qubits)])
        self.edges = sorted({tuple(sorted((i,(i+1) % self.qubits))) for i in range(self.qubits)
                             if i != (i+1) % self.qubits})
        return self

    def transform(self, values):
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.dimensions or not np.isfinite(values).all():
            raise ValueError('Amplitude encoding requires aligned finite coordinates')
        state = np.zeros((len(values), 2**self.qubits), dtype=complex)
        state[:, :self.dimensions] = values
        state[:, self.dimensions] = self.anchor
        state /= np.linalg.norm(state, axis=1)[:, None]
        if self.family != 'amplitude':
            angles = self.phase_strength*np.pi*np.tanh((values @ self.weights)/3)
            phase = angles @ self.signs
            if self.family == 'quantum_phase':
                for i,j in self.edges:
                    phase += .2*(angles[:,i]*angles[:,j])[:,None]*(self.signs[i]*self.signs[j])
            state *= np.exp(-1j*phase)
        return state


class EncodingKernel:
    def __init__(self, family, settings, seed):
        self.family, self.settings, self.seed = family, settings, seed

    def fit_transform(self, values, y):
        self.indices = sample_landmarks(y, self.settings['kernel_landmarks'], self.seed, 'class_aware', .25)
        options = self.settings['encoding_v3']
        self.state_map = None
        if self.family != 'rbf':
            self.state_map = AmplitudeStates(self.family, self.seed, options['max_qubits'],
                                            options['phase_strength']).fit(values)
        # Store only landmark states. Query states are materialized in bounded blocks.
        self.landmarks = self.encode(values[self.indices])
        gram = self.kernel(self.landmarks, self.landmarks)
        self.cholesky = np.linalg.cholesky((gram+gram.T)/2+1e-6*np.eye(len(gram)))
        off = gram[~np.eye(len(gram), dtype=bool)]
        self.diagnostics = {'family':self.family, 'landmarks':len(gram),
                            'input_dimensions':values.shape[1],
                            'qubits':None if self.state_map is None else self.state_map.qubits,
                            'effective_rank':float(np.trace(gram)**2/np.sum(gram**2)),
                            'mean_off_diagonal':float(off.mean()),
                            'std_off_diagonal':float(off.std()),
                            'kernel_eigen_min':float(np.linalg.eigvalsh(gram).min())}
        return self.transform(values)

    def encode(self, values):
        return values if self.state_map is None else self.state_map.transform(values)

    def kernel(self, a, b):
        if self.state_map is not None:
            return np.abs(a.conj() @ b.T)**2
        distance = np.maximum(np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]-2*a@b.T,0)
        return np.exp(-distance/a.shape[1])

    def transform(self, values):
        blocks = []
        size = self.settings['encoding_v3']['block_size']
        for start in range(0, len(values), size):
            gram = self.kernel(self.encode(values[start:start+size]), self.landmarks)
            blocks.append(solve_triangular(self.cholesky, gram.T, lower=True).T)
        return np.concatenate(blocks) if blocks else np.empty((0,len(self.landmarks)))
