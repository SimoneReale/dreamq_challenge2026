"""Partition-local preprocessing, frozen representations and simple readouts."""
from copy import copy
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dreamq.residual_quantum_kernel.representations import RepresentationTransformer
from dreamq.residual_quantum_kernel.descriptors import AngleScaler
from dreamq.residual_quantum_kernel.quantum_feature_map import QuantumFeatureMap
from dreamq.residual_quantum_kernel.teacher import Teacher, cross_fit, clipped_logit
from dreamq.residual_quantum_kernel.training import refit_correction
from .features import FrozenBank
from .reranking import TrainingCDF


PRIMITIVES = ('teacher', 'residual_rbf', 'input_lr', 'input_rbf', 'compact_rbf', 'compact_quantum_rbf',
              'bank_quantum', 'bank_product', 'bank_rff',
              'walk_quantum', 'walk_diffusion', 'walk_spectral')


def configured_models(settings):
    return tuple(settings.get('models', PRIMITIVES))


def subset(data, indices):
    return {name:values[indices] for name, values in data.items()}


def score_cached(model, data, cache):
    method = getattr(model,'score_cached',None)
    return model.score(data) if method is None else method(data,cache)


class Primitive:
    def __init__(self, name, settings, seed):
        self.name, self.settings, self.seed = name, settings, seed
        self.score_protocol = settings.get('score_protocol', 'raw_v2')

    def prepare(self, data, y=None, groups=None, rows=None):
        if self.name == 'teacher':
            return None
        if self.name == 'residual_rbf':
            self.crossfit = cross_fit(data['fingerprints'], y, groups,
                                      self.settings['reference'], self.seed, rows)
            return None
        if self.name.startswith('walk_'):
            key = self.name
            self.source = key
            self.scaler = StandardScaler().fit(data[key])
            return self.scaler.transform(data[key])
        self.source = 'compact' if self.name.startswith('compact_') else 'input'
        if self.source == 'compact':
            self.transformer = AngleScaler().fit(data[self.source])
        else:
            self.transformer = RepresentationTransformer(self.settings['input'], self.seed).fit(data[self.source])
        z = self.transformer.transform(data[self.source])
        self.feature_map = None
        if self.name == 'compact_quantum_rbf':
            self.feature_map = QuantumFeatureMap(z.shape[1], self.settings['bank']['qubits'],
                                                 self.settings['bank']['layers'], seed=self.seed)
            self.feature_map.requires_grad_(False)
        elif self.name.startswith('bank_'):
            self.feature_map = FrozenBank(self.name.removeprefix('bank_'), z.shape[1],
                                          self.settings['bank'], self.seed)
        features = self._map(z)
        self.scaler = StandardScaler().fit(features)
        return self.scaler.transform(features)

    def _map(self, z):
        if self.feature_map is None:
            return z
        if isinstance(self.feature_map, QuantumFeatureMap):
            with torch.no_grad():
                return self.feature_map.project(torch.as_tensor(z, dtype=torch.float64)).numpy()
        return self.feature_map.transform(z)

    def transform(self, data):
        if self.name.startswith('walk_'):
            return self.scaler.transform(data[self.source])
        return self.scaler.transform(self._map(self.transformer.transform(data[self.source])))

    def fit_head(self, data, prepared, y, groups, rows, C):
        self.C = C
        if self.name == 'residual_rbf':
            self.teacher = self.crossfit.teacher
            self.head = None
            self.landmarks = np.array([], dtype=int)
            if C > 0:
                q = {**self.settings['reference'], 'alpha_regularization':.001/C}
                self.head, self.landmarks = refit_correction(data['input'], y, self.crossfit.probabilities,
                                                            None, q, self.seed)
        elif self.name == 'teacher':
            teacher = self.settings['teacher']
            self.head = Teacher(teacher['C'], teacher['calibration_folds'], self.seed,
                                'sigmoid', teacher['calibration_C']).fit(data['fingerprints'], y, groups, rows)
        elif self.name.endswith('_rbf'):
            self.head = SVC(C=C, kernel='rbf', gamma=1/prepared.shape[1], random_state=self.seed)
            self.head.fit(prepared, y)
        else:
            self.head = LogisticRegression(C=C, solver='lbfgs', max_iter=2000,
                                           random_state=self.seed).fit(prepared, y)
        if self.name == 'residual_rbf':
            raw = clipped_logit(self.teacher.predict_proba(data['fingerprints']))
            if self.head is not None:
                raw += self.head.predict(data['input'])
        elif self.name == 'teacher':
            raw = self.head.predict_proba(data['fingerprints'])
        else:
            raw = self.head.decision_function(prepared)
        if self.score_protocol == 'legacy_cdf':
            self.normalizer = TrainingCDF().fit(raw)
        return self

    def score(self, data):
        if self.name == 'residual_rbf':
            raw = clipped_logit(self.teacher.predict_proba(data['fingerprints']))
            if self.head is not None:
                raw += self.head.predict(data['input'])
            return self.normalizer.transform(raw) if getattr(self, 'score_protocol', 'legacy_cdf') == 'legacy_cdf' else raw
        raw = (self.head.predict_proba(data['fingerprints']) if self.name == 'teacher'
               else self.head.decision_function(self.transform(data)))
        if getattr(self, 'score_protocol', 'legacy_cdf') == 'legacy_cdf':
            return self.normalizer.transform(raw)
        return clipped_logit(raw) if self.name == 'teacher' else raw


def candidates(name, data, y, groups, rows, settings, seed, cache=None):
    from .models_v4 import V4_MODELS, candidates as v4_candidates
    if name in V4_MODELS:
        yield from v4_candidates(name,data,y,groups,rows,settings,seed,cache)
        return
    from .models_v3 import V3_MODELS, candidates as v3_candidates
    if name in V3_MODELS:
        yield from v3_candidates(name, data, y, groups, rows, settings, seed, cache)
        return
    from .new_models import NEW_METHODS, candidates as new_candidates
    if name in NEW_METHODS:
        yield from new_candidates(name, data, y, groups, rows, settings, seed, cache)
        return
    prepared_model = Primitive(name, settings, seed)
    prepared = prepared_model.prepare(data, y, groups, rows)
    grid = [settings['teacher']['C']] if name == 'teacher' else settings['C_candidates']
    if name == 'residual_rbf':
        grid = sorted(set([0., *grid]))  # Exact teacher-only candidate, selected internally.
    for C in grid:
        model = copy(prepared_model)
        yield C, model.fit_head(data, prepared, y, groups, rows, C)
