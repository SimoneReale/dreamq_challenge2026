"""Exact frozen statevector fidelity kernels and matched Nyström features.

The circuits are a new fixed re-uploading ansatz, not a reproduction of any
paper's benchmark. Product-state and classical RBF controls use equal landmarks.
"""
import numpy as np
from scipy.linalg import solve_triangular

from dreamq.residual_quantum_kernel.residual_model import sample_landmarks


class QuantumStates:
    def __init__(self, dimensions, qubits=8, layers=2, seed=2035, entangled=True):
        if not 1 <= qubits <= 12 or layers < 1:
            raise ValueError('Statevector budget must be 1..12 qubits and positive layers')
        self.qubits, self.layers, self.entangled = qubits, layers, entangled
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0, .5/np.sqrt(dimensions), (layers, dimensions, qubits))
        self.mix = rng.uniform(-.8, .8, (layers, qubits, 2))
        basis = np.arange(2**qubits)
        self.signs = np.stack([1.-2*((basis >> i) & 1) for i in range(qubits)])
        self.flips = np.stack([basis ^ (1 << i) for i in range(qubits)])
        self.edges = sorted({tuple(sorted((i, (i+1) % qubits))) for i in range(qubits)
                             if i != (i+1) % qubits})

    def transform(self, values, block_size=256):
        results = []
        for start in range(0, len(values), block_size):
            x = np.asarray(values[start:start+block_size])
            state = np.ones((len(x), 2**self.qubits), dtype=complex)/np.sqrt(2**self.qubits)
            for layer in range(self.layers):
                angles = x @ self.weights[layer]
                for i in range(self.qubits):
                    state *= np.exp(-1j*angles[:, i, None]*self.signs[i])
                if self.entangled:
                    for i, j in self.edges:
                        phase = .2*angles[:, i]*angles[:, j]
                        state *= np.exp(-1j*phase[:, None]*self.signs[i]*self.signs[j])
                for i in range(self.qubits):
                    t = self.mix[layer, i, 0]/2
                    state = np.cos(t)*state-1j*np.sin(t)*state[:, self.flips[i]]
                    t = self.mix[layer, i, 1]/2
                    state = np.cos(t)*state-np.sin(t)*self.signs[i]*state[:, self.flips[i]]
            results.append(state)
        return np.concatenate(results)


def fidelity(left, right):
    return np.abs(left.conj() @ right.T)**2


class KernelFeatures:
    def __init__(self, family, settings, seed):
        self.family, self.settings, self.seed = family, settings, seed

    def fit_transform(self, angles, y):
        self.indices = sample_landmarks(y, self.settings.get('kernel_landmarks', 64), self.seed,
                                        'class_aware', .25)
        self.state_map = None
        if self.family != 'rbf':
            bank = self.settings['bank']
            self.state_map = QuantumStates(angles.shape[1], bank['qubits'], bank['layers'],
                                            self.seed, entangled=self.family == 'quantum')
        encoded = self.encode(angles)
        self.landmarks = encoded[self.indices].copy()
        kll = self.kernel(self.landmarks, self.landmarks)
        self.cholesky = np.linalg.cholesky((kll+kll.T)/2+1e-6*np.eye(len(kll)))
        self.diagnostics = {'family':self.family, 'landmarks':len(kll),
                            'mean_off_diagonal':float((kll.sum()-np.trace(kll))/max(1,len(kll)*(len(kll)-1))),
                            'kernel_eigen_min':float(np.linalg.eigvalsh(kll).min())}
        return self.project(encoded)

    def encode(self, angles):
        return angles if self.state_map is None else self.state_map.transform(angles)

    def kernel(self, a, b):
        if self.state_map is not None:
            return fidelity(a, b)
        d = np.maximum((a*a).sum(1)[:, None]+(b*b).sum(1)[None, :]-2*a@b.T, 0)
        return np.exp(-d/a.shape[1])

    def project(self, encoded):
        return solve_triangular(self.cholesky, self.kernel(encoded, self.landmarks).T, lower=True).T

    def transform(self, angles):
        return self.project(self.encode(angles))
