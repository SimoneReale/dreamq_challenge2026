"""Views of identical QFE coordinates and a training-only nonlinear control."""
import numpy as np
from sklearn.preprocessing import StandardScaler


class QuantumOnlyView:
    """Use exactly the quantum block of a fitted concatenated transformer."""
    def __init__(self, transformer, components=12):
        self.transformer, self.components = transformer, components

    def transform(self, X):
        return self.transformer.transform(X)[:, self.components:]


class FourierAugmentation:
    """12 classical scores plus 24 fixed-seed RBF random Fourier features.

    The bandwidth is the median positive squared distance between up to 256
    training rows after training-only standardization. No validation labels or
    coordinates participate. This is a capacity control, not an exhaustive RBF
    model search.
    """
    def __init__(self, classical, seed=8201, dimensions=24, sample_size=256):
        self.classical, self.seed = classical, seed
        self.dimensions, self.sample_size = dimensions, sample_size

    def fit(self, X):
        scores = self.classical.transform(X)
        self.scaler_ = StandardScaler().fit(scores)
        z = self.scaler_.transform(scores)
        rng = np.random.default_rng(self.seed)
        rows = rng.choice(len(z), min(len(z), self.sample_size), replace=False)
        sample = z[rows]
        distances = np.sum((sample[:, None, :]-sample[None, :, :])**2, axis=2)
        distances = distances[np.triu_indices(len(sample), k=1)]
        positive = distances[distances > 1e-12]
        self.median_squared_distance_ = float(np.median(positive)) if len(positive) else 1.
        self.gamma_ = 1/self.median_squared_distance_
        # A separate generator makes the random basis independent of sample size.
        basis = np.random.default_rng(self.seed)
        self.weights_ = basis.normal(size=(z.shape[1], self.dimensions))*np.sqrt(2*self.gamma_)
        self.phase_ = basis.uniform(0, 2*np.pi, size=self.dimensions)
        return self

    def transform(self, X):
        scores = self.classical.transform(X)
        z = self.scaler_.transform(scores)
        nonlinear = np.sqrt(2/self.dimensions)*np.cos(z@self.weights_+self.phase_)
        return np.column_stack([scores, nonlinear])
