"""Reuse identity/scaffold group-safe repository splitting; never fall back."""
from dreamq.cross_validation import make_splits, fold_assignments


def groups_for(frame, strategy):
    if strategy not in ("stratified", "scaffold"):
        raise ValueError(strategy)
    return frame["scaffold" if strategy == "scaffold" else "structure_id"].to_numpy()
