"""Reloadable inference models for incremental residual experiments."""
import numpy as np
from scipy.special import expit
from dreamq.residual_quantum_kernel.teacher import clipped_logit


class IncrementalPredictor:
    def __init__(self, baseline, transformer, head, scale):
        self.baseline, self.transformer, self.head, self.scale = baseline, transformer, head, scale

    def predict_proba(self, fingerprints, inputs):
        baseline = self.baseline.predict_proba(fingerprints, inputs)
        if self.scale == 0:
            return baseline
        correction = self.head.correction(self.transformer.transform(inputs))
        p = expit(clipped_logit(baseline[:, 1])+self.scale*correction)
        return np.column_stack([1-p, p])
