"""Frozen circuit banks and permutation-invariant single-particle graph walks.

These are exact classical simulations of quantum transformations. In particular,
the graph walk is not a many-body quantum evolution kernel or a speedup claim.
"""
from pathlib import Path
import os
import uuid

import joblib
import numpy as np
import torch
from rdkit import Chem, rdBase
from scipy.linalg import eigh
from sklearn.kernel_approximation import RBFSampler

from dreamq.residual_quantum_kernel.quantum_feature_map import QuantumFeatureMap
from dreamq.utils import digest, file_digest


class FrozenBank:
    """Equal output budgets for entangled, product-state and Fourier features."""

    def __init__(self, kind, dimensions, settings, seed):
        self.kind, self.width = kind, settings['feature_budget']
        self.seed = seed
        if kind == 'rff':
            self.fourier = RBFSampler(gamma=1 / dimensions, n_components=self.width,
                                     random_state=seed)
            # RBFSampler learns only input width, not the input population.
            self.fourier.fit(np.zeros((1, dimensions)))
            return
        if kind not in ('quantum', 'product'):
            raise ValueError(f'Unknown bank {kind}')
        q = settings['qubits']
        per_circuit = 3*q + len(QuantumFeatureMap(dimensions, q, 1).edges)
        self.maps = []
        for circuit in range(int(np.ceil(self.width / per_circuit))):
            model = QuantumFeatureMap(dimensions, q, settings['layers'], seed=seed+1009*circuit)
            rng = torch.Generator().manual_seed(seed+1009*circuit)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.copy_(2*np.pi*torch.rand(parameter.shape, generator=rng,
                                                      dtype=torch.float64)-np.pi)
                if kind == 'product':
                    # Identical observables/parameter draws, but every ZZ gate is identity.
                    model.b.zero_()
            model.requires_grad_(False)
            self.maps.append(model)

    def transform(self, values):
        if self.kind == 'rff':
            return self.fourier.transform(values)
        with torch.no_grad():
            z = torch.as_tensor(values, dtype=torch.float64)
            features = [model.project(z, block_size=128).numpy() for model in self.maps]
        return np.concatenate(features, axis=1)[:, :self.width]


def atom_channels(mol):
    """Permutation-equivariant element channels: C, N, O, S/P, halogens, other."""
    category = {6:0, 7:1, 8:2, 15:3, 16:3, 9:4, 17:4, 35:4, 53:4}
    return np.eye(6)[[category.get(a.GetAtomicNum(), 5) for a in mol.GetAtoms()]]


def graph_features(mol, times, kind):
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('Graph features require a nonempty valid molecule')
    n = mol.GetNumAtoms()
    adjacency = np.zeros((n, n))
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adjacency[i, j] = adjacency[j, i] = bond.GetBondTypeAsDouble()
    degrees = adjacency.sum(axis=1)
    inverse = 1 / np.sqrt(np.maximum(degrees, 1))
    normalized = inverse[:, None]*adjacency*inverse[None, :]
    potential = np.array([a.GetAtomicNum()/20 + .1*a.GetFormalCharge()
                          + .05*a.GetIsAromatic() for a in mol.GetAtoms()])
    hamiltonian = normalized + np.diag(potential)
    channels = atom_channels(mol)
    counts = channels.sum(axis=0)
    features = [np.log1p(n), *list(counts/n)]
    if kind == 'spectral':
        # Same chemically weighted operator as the quantum walk.
        eigenvalues = eigh(hamiltonian, eigvals_only=True)
        features.extend(np.histogram(eigenvalues, bins=np.linspace(-2, 8, 33))[0]/n)
        features.extend(float(np.mean(eigenvalues**power)) for power in range(1, 5))
        return np.asarray(features)
    if kind == 'quantum':
        eigenvalues, vectors = eigh(hamiltonian)
    elif kind == 'diffusion':
        # Symmetric heat diffusion, with matching atom potential and readout.
        eigenvalues, vectors = eigh(np.diag((degrees > 0).astype(float))-normalized
                                    + np.diag(potential))
    else:
        raise ValueError(f'Unknown graph dynamics {kind}')
    for time in times:
        phase = np.exp((-1j if kind == 'quantum' else -1)*time*eigenvalues)
        propagator = (vectors*phase) @ vectors.T
        probabilities = np.abs(propagator)**2 if kind == 'quantum' else propagator
        # Sums/averages, never vertex-position features: invariant to atom numbering.
        returns = np.diag(probabilities) @ channels / np.maximum(counts, 1)
        transitions = channels.T @ probabilities @ channels / max(n, 1)
        features.extend(returns)
        features.extend(transitions[np.triu_indices(6)])
    return np.asarray(features, dtype=float)


def graph_inputs(frame, settings, cache_dir):
    cache = Path(cache_dir)/'quantum_experiments'/'graphs'
    cache.mkdir(parents=True, exist_ok=True)
    output = {kind:[] for kind in ('quantum', 'diffusion', 'spectral')}
    source_hash = file_digest(__file__)
    for smiles in frame.canonical_smiles:
        key = digest({'smiles':smiles, 'times':settings['times'],
                      'rdkit':rdBase.rdkitVersion, 'source_hash':source_hash, 'version':1})
        path = cache/f'{key}.joblib'
        if path.exists():
            values = joblib.load(path)
        else:
            mol = Chem.MolFromSmiles(smiles)
            values = {kind:graph_features(mol, settings['times'], kind) for kind in output}
            temporary = path.with_name(f'{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
            joblib.dump(values, temporary)
            temporary.replace(path)
        for kind in output:
            if not np.isfinite(values[kind]).all():
                raise ValueError(f'Nonfinite cached graph feature for {smiles}')
            output[kind].append(values[kind])
    return {kind:np.stack(rows) for kind, rows in output.items()}
