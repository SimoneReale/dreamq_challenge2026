"""Shortlist policies consume scores and stable IDs, never query labels."""
import numpy as np


class TrainingCDF:
    """Legacy checkpoint compatibility only. New fits never use this step map."""
    def fit(self, scores):
        self.reference = np.sort(np.asarray(scores, dtype=float))
        if not len(self.reference) or not np.isfinite(self.reference).all():
            raise ValueError('CDF requires finite training scores')
        return self

    def transform(self, scores):
        scores = np.asarray(scores)
        left = np.searchsorted(self.reference, scores, side='left')
        right = np.searchsorted(self.reference, scores, side='right')
        return (left+right+1)/(2*(len(self.reference)+1))


class OOFScoreScale:
    """Continuous affine scaling on a training-only OOF reference.

    No clipping, binning, ranks or query-population normalization. The transform
    is strictly increasing for ordinary finite margins, including both tails.
    """
    def fit(self, scores):
        values = np.asarray(scores, dtype=float)
        if not values.size or not np.isfinite(values).all():
            raise ValueError('OOF scaling requires finite reference scores')
        self.center = float(np.median(values))
        self.scale = float(np.std(values))
        if self.scale < 1e-8:
            self.scale = 1.
        self.rows = len(values)
        return self

    def transform(self, scores):
        return (np.asarray(scores, dtype=float)-self.center)/self.scale


def stable_order(scores, ids):
    return np.lexsort((np.asarray(ids).astype(str), -np.asarray(scores)))


def rerank(base, component, weight, shortlist, ids, base_fusion=None):
    """Batch selection policy; outsiders stay below all shortlisted candidates.

    At weight zero recover the baseline exactly, including ties. The shortlist
    is formed separately for each validation/inference batch, never from labels.
    """
    base, component = np.asarray(base), np.asarray(component)
    if not 0 <= weight <= 1 or shortlist < 1:
        raise ValueError('Invalid reranking policy')
    if weight == 0:
        return base.copy()
    order = stable_order(base, ids)
    selected = order[:min(shortlist, len(order))]
    fusion = base if base_fusion is None else np.asarray(base_fusion)
    inside = (1-weight)*fusion[selected]+weight*component[selected]
    inner_order = selected[stable_order(inside, np.asarray(ids)[selected])]
    final_order = np.concatenate([inner_order, order[len(selected):]])
    result = np.empty(len(base))
    result[final_order] = np.arange(len(base), 0, -1)/(len(base)+1)
    return result
