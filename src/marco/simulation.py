"""Exact batched real statevectors on CUDA; no silent CPU fallback."""
from functools import lru_cache
import numpy as np


def cuda_info(device="cuda"):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; launch with GPU access and a CUDA PyTorch build")
    target = torch.device(device)
    probe = torch.ones(8, device=target, dtype=torch.float64)
    probe.square().sum().item()
    return {"device": str(target), "name": torch.cuda.get_device_name(target),
            "torch": torch.__version__, "cuda": torch.version.cuda}


@lru_cache(maxsize=8)
def _layout(qubits, device):
    import torch
    indices = torch.arange(2**qubits, device=device)
    signs = [1.-2*((indices >> wire)&1).to(torch.float64) for wire in range(qubits)]
    flips = [indices ^ (1 << wire) for wire in range(qubits)]
    return indices, signs, flips


def project_cuda(inputs, alphas, qubits, edges, strengths, terms, device):
    import torch
    indices, signs, flips = _layout(qubits, device)
    with torch.inference_mode():
        values = torch.as_tensor(inputs, dtype=torch.float64, device=device)
        alpha = torch.as_tensor(alphas, dtype=torch.float64, device=device)
        state = torch.full((len(inputs), 2**qubits), 1/np.sqrt(2**qubits),
                           dtype=torch.float64, device=device)

        def rotate(y_wire, theta, z_wire=None):
            nonlocal state
            sign = signs[y_wire] if z_wire is None else signs[y_wire]*signs[z_wire]
            state = (torch.cos(theta[:, None]/2)*state -
                     torch.sin(theta[:, None]/2)*sign[None, :]*state[:, flips[y_wire]])

        for wire in range(qubits):
            rotate(wire, -4*values[:, wire]*alpha)
        for (i, j), strength in zip(edges, strengths):
            rotate(j, -4*float(strength)*alpha, i)
        for (i, j), strength in zip(edges, strengths):
            rotate(i, -4*float(strength)*alpha, j)
        outputs = []
        for operators, support in terms:
            mask, sign = 0, torch.ones_like(signs[0])
            for operator, wire in zip(operators, support):
                if operator == "X":
                    mask ^= 1 << wire
                else:
                    sign = sign*signs[wire]
            outputs.append((state*state[:, indices ^ mask]*sign[None, :]).sum(dim=1))
        return torch.stack(outputs, dim=1).cpu().numpy()
