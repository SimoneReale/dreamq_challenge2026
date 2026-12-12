"""PSD Gaussian kernel on projected observables, with differentiable blocks."""
import torch


def rbf(x, y, gamma):
    # Avoid cdist: higher derivatives of cdist are not supported on all Torch backends.
    distances = (x.square().sum(1)[:, None] + y.square().sum(1)[None, :] - 2*x@y.T).clamp_min(0)
    return torch.exp(-gamma*distances)


def kernel_blocks(x, y, gamma, block_size=256):
    return torch.cat([rbf(x[i:i+block_size], y, gamma) for i in range(0, len(x), block_size)])
