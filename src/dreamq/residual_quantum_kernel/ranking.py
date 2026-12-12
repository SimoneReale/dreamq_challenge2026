"""Optional ranking term restricted to current meta-validation labels."""
import torch
from torch.nn import functional as F


def pairwise_loss(scores, y, teacher_scores, maximum=256):
    pos, neg = torch.where(y == 1)[0], torch.where(y == 0)[0]
    if not len(pos) or not len(neg):
        return scores.sum()*0
    # Worst teacher orderings first; all these labels belong to the outer objective.
    gaps = teacher_scores[pos, None]-teacher_scores[neg][None, :]
    indices = torch.argsort(gaps.flatten(), stable=True)[:maximum]
    i, j = pos[indices//len(neg)], neg[indices % len(neg)]
    return F.softplus(-(scores[i]-scores[j])).mean()
