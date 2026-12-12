"""Batched exact complex statevectors using native differentiable Torch gates.

Wire i is bit i (little endian). R_P(t)=exp(-i t P/2), hence Hamiltonian
terms a*z*Z and b*z*z*ZZ use gate angles 2*a*z and 2*b*z*z.
All input coordinates are reuploaded; no descriptor is silently discarded.
"""
import math
import torch
from torch import nn


def interaction_edges(qubits, pattern):
    if pattern == "linear":
        return [(i, i+1) for i in range(qubits-1)]
    if pattern == "ring":
        return sorted({tuple(sorted((i, (i+1) % qubits))) for i in range(qubits)} - {(0, 0)})
    if pattern == "full":
        return [(i, j) for i in range(qubits) for j in range(i+1, qubits)]
    if isinstance(pattern, list):
        edges = [tuple(e) for e in pattern]
        if any(len(e) != 2 or min(e) < 0 or max(e) >= qubits or e[0] == e[1] for e in edges):
            raise ValueError("Invalid interaction edges")
        return sorted({tuple(sorted(e)) for e in edges})
    raise ValueError(f"Unknown entanglement pattern {pattern}")


class QuantumFeatureMap(nn.Module):
    def __init__(self, dimensions, qubits=8, layers=2, pattern="ring", seed=2035,
                 zz_observables=True, device="cpu"):
        super().__init__()
        if qubits < 1 or qubits > 16 or layers < 1 or dimensions < 1:
            raise ValueError("Need 1..16 qubits and positive layers/input dimensions")
        self.dimensions, self.qubits, self.layers = dimensions, qubits, layers
        self.edges = interaction_edges(qubits, pattern)
        self.zz_observables = zz_observables
        rng = torch.Generator().manual_seed(seed)
        self.a = nn.Parameter(.4 + .05*torch.randn(qubits, generator=rng, dtype=torch.float64))
        self.b = nn.Parameter(.2 + .03*torch.randn(len(self.edges), generator=rng, dtype=torch.float64))
        self.mix = nn.Parameter(.3 + .05*torch.randn(layers, qubits, 2, generator=rng, dtype=torch.float64))
        basis = torch.arange(2**qubits)
        self.register_buffer("signs", torch.stack([1.-2.*((basis >> i) & 1) for i in range(qubits)]).double())
        self.register_buffer("flips", torch.stack([basis ^ (1 << i) for i in range(qubits)]))
        self.to(device)

    def forward(self, z):
        if z.ndim != 2 or z.shape[1] != self.dimensions:
            raise ValueError("Quantum inputs must have the configured descriptor width")
        state = torch.ones((len(z), 2**self.qubits), dtype=torch.complex128, device=z.device) / math.sqrt(2**self.qubits)
        for layer in range(self.layers):
            # Commuting diagonal gates implement exp(-i H(z)); every descriptor participates.
            for feature in range(self.dimensions):
                wire = feature % self.qubits
                angle = self.a[wire]*z[:, feature]
                state = state*torch.exp(-1j*angle[:, None]*self.signs[wire])
            for edge, (i, j) in enumerate(self.edges):
                angle = self.b[edge]*z[:, (i+layer) % self.dimensions]*z[:, (j+layer) % self.dimensions]
                state = state*torch.exp(-1j*angle[:, None]*(self.signs[i]*self.signs[j]))
            for i in range(self.qubits):
                # Noncommuting RX followed by RY, each with learned angle.
                t = self.mix[layer, i, 0]/2
                state = torch.cos(t)*state-1j*torch.sin(t)*state[:, self.flips[i]]
                t = self.mix[layer, i, 1]/2
                state = torch.cos(t)*state-torch.sin(t)*self.signs[i]*state[:, self.flips[i]]
        result = []
        for i in range(self.qubits):
            flipped = state[:, self.flips[i]]
            result += [(state.conj()*flipped).sum(1).real,
                       (state.conj()*(-1j*self.signs[i])*flipped).sum(1).real,
                       (state.abs().square()*self.signs[i]).sum(1)]
        if self.zz_observables:
            result += [(state.abs().square()*self.signs[i]*self.signs[j]).sum(1) for i, j in self.edges]
        return torch.stack(result, dim=1)

    def project(self, z, block_size=128):
        return torch.cat([self(z[i:i+block_size]) for i in range(0, len(z), block_size)])
