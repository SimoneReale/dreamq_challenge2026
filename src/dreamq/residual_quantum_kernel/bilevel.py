"""Truncated unrolled bilevel hypergradients, not an exact argmin solver."""
from torch.nn import functional as F
from .projected_kernel import rbf
from .residual_model import solve_inner
from .ranking import pairwise_loss


def outer_objective(model, task, settings, return_logits=False):
    fa = model.project(task.za, settings["quantum_block_size"])
    fb = model.project(task.zb, settings["quantum_block_size"])
    fl = fa[task.landmarks]
    ka, kb, kll = [rbf(x, fl, settings["gamma"]) for x in (fa, fb, fl)]
    alpha = solve_inner(ka, kll, task.offset_a, task.ya, settings["inner_steps"],
                        settings["inner_lr"], settings["alpha_regularization"], settings["class_weight"],
                        solver=settings.get("inner_solver", "sgd"))
    logits = task.offset_b+kb@alpha
    loss = F.binary_cross_entropy_with_logits(logits, task.yb)
    if settings["ranking_weight"]:
        loss = loss+settings["ranking_weight"]*pairwise_loss(logits, task.yb, task.offset_b)
    return (loss, alpha, logits) if return_logits else (loss, alpha)
