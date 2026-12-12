"""Landmark logit correction, RKHS regularization and functional SGD."""
import numpy as np
import torch
from torch.nn import functional as F


def sample_landmarks(y, maximum, seed, strategy="uniform", positive_fraction=.25):
    """Unique training-only landmarks, optionally reserving capacity for rare hits."""
    y = np.asarray(y)
    count = min(maximum, len(y))
    rng = np.random.default_rng(seed)
    if strategy == "uniform":
        return np.sort(rng.choice(len(y), count, replace=False))
    if strategy != "class_aware" or not 0 < positive_fraction < 1:
        raise ValueError("Invalid landmark strategy or positive fraction")
    if count < 2 or len(np.unique(y)) != 2:
        raise ValueError("Class-aware landmarks require both classes and a budget >= 2")
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_positive = min(len(positives), max(1, int(np.ceil(count*positive_fraction))), count-1)
    n_negative = min(len(negatives), count-n_positive)
    n_positive = count-n_negative
    return np.sort(np.concatenate([rng.choice(positives,n_positive,replace=False),
                                   rng.choice(negatives,n_negative,replace=False)]))


def class_weights(y, mode):
    if mode == "none":
        return torch.ones_like(y)
    counts = torch.stack([(y == c).sum() for c in [0, 1]])
    if torch.any(counts == 0):
        raise ValueError("Class weighting requires both classes in the inner partition")
    return len(y)/(2*counts[y.long()].to(y.dtype))


def inner_objective(alpha, kernel, landmark_kernel, offset, y, weights, regularization, jitter=1e-6):
    bce = (F.binary_cross_entropy_with_logits(offset+kernel@alpha, y, reduction="none")*weights).mean()
    return bce + regularization*(alpha@landmark_kernel@alpha + jitter*alpha.square().sum())


def solve_inner(kernel, landmark_kernel, offset, y, steps=20, learning_rate=.1,
                regularization=.1, weight_mode="none", differentiable=True, solver="sgd"):
    if solver == "newton":
        return _solve_newton(kernel, landmark_kernel, offset, y, steps,
                             regularization, weight_mode, differentiable)
    if solver != "sgd":
        raise ValueError("Unknown residual solver")
    # Zero starts recover the teacher exactly. Functional updates retain the hypergradient.
    alpha = torch.zeros(kernel.shape[1], dtype=kernel.dtype, device=kernel.device, requires_grad=True)
    weights = class_weights(y, weight_mode)
    # A differentiable conservative Hessian bound keeps dense landmark expansions
    # stable as M grows. The effective step size remains inside the hypergraph.
    bound = .25*(weights[:,None]*kernel.square()).sum()/len(y)
    bound = bound+2*regularization*(landmark_kernel.abs().sum(1).max()+1e-6)
    step_size = torch.minimum(kernel.new_tensor(learning_rate), 1/(bound+1e-12))
    if not differentiable:
        step_size = step_size.detach()
    for _ in range(steps):
        loss = inner_objective(alpha, kernel, landmark_kernel, offset, y, weights, regularization)
        grad, = torch.autograd.grad(loss, alpha, create_graph=differentiable)
        alpha = alpha-step_size*grad
        if not differentiable:
            alpha = alpha.detach().requires_grad_(True)
    return alpha


def _solve_newton(kernel, landmark_kernel, offset, y, steps, regularization,
                  weight_mode, differentiable, jitter=1e-6):
    """Damped Newton in whitened RKHS coordinates, retaining hypergradients.

    K_LL+jitter I = LL^T, design=K_AL L^{-T}, alpha=L^{-T} beta.
    The penalty is exactly regularization*||beta||^2. Armijo backtracking
    chooses a piecewise-constant step length; derivatives follow the accepted
    branch. This is finite unrolling, not an implicit/exact argmin derivative.
    """
    identity = torch.eye(landmark_kernel.shape[0],dtype=kernel.dtype,device=kernel.device)
    chol = torch.linalg.cholesky((landmark_kernel+landmark_kernel.T)/2+jitter*identity)
    design = torch.linalg.solve_triangular(chol,kernel.T,upper=False).T
    weights = class_weights(y,weight_mode)
    beta = torch.zeros(kernel.shape[1],dtype=kernel.dtype,device=kernel.device)

    def objective(coefficients):
        return (F.binary_cross_entropy_with_logits(offset+design@coefficients,y,reduction="none")*weights).mean()+regularization*coefficients.square().sum()

    for _ in range(steps):
        probabilities = torch.sigmoid(offset+design@beta)
        gradient = design.T@(weights*(probabilities-y))/len(y)+2*regularization*beta
        curvature = weights*probabilities*(1-probabilities)
        hessian = design.T@(curvature[:,None]*design)/len(y)+(2*regularization+1e-10)*identity
        direction = torch.linalg.solve(hessian,gradient)
        step = 1.
        # Check detached scalars only to choose the step; accepted beta stays connected.
        current = objective(beta).detach()
        decrease = (gradient@direction).detach()
        for _ in range(20):
            proposal = beta-step*direction
            if bool(objective(proposal).detach() <= current-1e-4*step*decrease+1e-15):
                break
            step *= .5
        else:
            proposal = beta  # Reject an unsafe step rather than increase the objective.
        beta = proposal if differentiable else proposal.detach()
    return torch.linalg.solve_triangular(chol.T,beta[:,None],upper=True).squeeze(1)
