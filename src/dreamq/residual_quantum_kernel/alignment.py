"""Centered alignment and balanced batches (a sampled, not population, objective)."""
import numpy as np
import torch


def center(kernel):
    return kernel-kernel.mean(0, keepdim=True)-kernel.mean(1, keepdim=True)+kernel.mean()


def cka(kernel, target, epsilon=1e-12):
    a, b = center(kernel), center(target)
    return (a*b).sum() / (torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b) + epsilon)


def balanced_indices(y, size, rng):
    classes = [np.flatnonzero(y == label) for label in [0, 1]]
    if any(len(c) == 0 for c in classes):
        raise ValueError("Alignment requires both classes")
    size = max(2, min(size, len(y)))
    # Minority may repeat. Reported CKA is therefore class-balanced sampled CKA.
    result = np.concatenate([rng.choice(classes[0], size//2, replace=len(classes[0]) < size//2),
                             rng.choice(classes[1], size-size//2, replace=len(classes[1]) < size-size//2)])
    rng.shuffle(result)
    return result


def parameter_penalty(model, initial):
    return sum((p-initial[name]).square().sum() for name, p in model.named_parameters())
