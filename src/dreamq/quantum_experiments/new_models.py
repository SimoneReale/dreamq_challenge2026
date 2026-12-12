"""Fidelity, ranking and residual readouts, with equal classical controls."""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC

from dreamq.residual_quantum_kernel.representations import RepresentationTransformer, dense
from dreamq.residual_quantum_kernel.teacher import cross_fit, clipped_logit
from dreamq.residual_quantum_kernel.residual_model import solve_inner
from .fidelity import KernelFeatures

NEW_METHODS = ('full_input_lr','full_input_rbf','nystrom_rbf','quantum_fidelity','product_fidelity',
               'rbf_rank','quantum_rank','product_rank','residual_nystrom_rbf','residual_quantum_fidelity')


def family(name):
    if name.startswith('full_input'):
        return 'full'
    if 'quantum' in name:
        return 'quantum'
    if 'product' in name:
        return 'product'
    return 'rbf'


class Prepared:
    def __init__(self, name, settings, seed):
        self.family, self.settings, self.seed = family(name), settings, seed

    def fit_transform(self, values, y):
        if self.family == 'full':
            values = dense(values, self.settings['input'].get('max_dense_mb', 1024))
            self.imputer = SimpleImputer(strategy='median', keep_empty_features=True)
            values = self.imputer.fit_transform(np.where(np.isfinite(values), values, np.nan))
            self.scaler = StandardScaler().fit(values)
            return self.scaler.transform(values)
        self.transformer = RepresentationTransformer(self.settings['input'], self.seed).fit(values)
        angles = self.transformer.transform(values)
        self.encoder = KernelFeatures(self.family, self.settings, self.seed)
        return self.encoder.fit_transform(angles, y)

    def transform(self, values):
        if self.family == 'full':
            values = dense(values, self.settings['input'].get('max_dense_mb', 1024))
            return self.scaler.transform(self.imputer.transform(np.where(np.isfinite(values), values, np.nan)))
        return self.encoder.transform(self.transformer.transform(values))


class NewModel:
    def __init__(self, name, prepared, settings, seed):
        self.name, self.prepared, self.settings, self.seed = name, prepared, settings, seed

    def fit(self, data, features, y, groups, rows, C, teacher_fit=None):
        self.C = C
        if self.name.startswith('residual_'):
            self.crossfit = teacher_fit or cross_fit(data['fingerprints'], y, groups,
                                                    self.settings['reference'], self.seed, rows)
            self.teacher = self.crossfit.teacher
            self.coefficients = np.zeros(features.shape[1])
            if C > 0:
                tensor = lambda x:torch.as_tensor(x, dtype=torch.float64)
                self.coefficients = solve_inner(tensor(features), tensor(np.eye(features.shape[1])),
                    tensor(clipped_logit(self.crossfit.probabilities)), tensor(y), steps=30,
                    regularization=.001/C, differentiable=False, solver='newton').detach().numpy()
            return self
        if self.name.endswith('_rank'):
            rng = np.random.default_rng(self.seed)
            positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            count = min(self.settings.get('ranking_pairs', 4096), len(positive)*len(negative))
            if count < 1:
                raise ValueError('Pairwise ranking needs both classes')
            # Uniform unique pairs, shared by controls at the same seed/partition.
            codes = rng.choice(len(positive)*len(negative), count, replace=False)
            pairs = features[positive[codes//len(negative)]]-features[negative[codes % len(negative)]]
            design = np.concatenate([pairs, -pairs])
            target = np.r_[np.ones(count), np.zeros(count)]
            self.head = LogisticRegression(C=C, fit_intercept=False, max_iter=1000,
                                           random_state=self.seed).fit(design, target)
            self.training_pairs = count
        elif self.name == 'full_input_rbf':
            self.head = SVC(C=C, gamma=1/features.shape[1], random_state=self.seed).fit(features, y)
        else:
            self.head = LogisticRegression(C=C, max_iter=1500, random_state=self.seed).fit(features, y)
        return self

    def score(self, data):
        return self.score_cached(data,{})

    def score_cached(self,data,cache):
        # Cache is scoped by the caller to one immutable query partition.
        # Nothing is retained on the fitted model or across inference calls.
        if self.name.startswith('residual_'):
            key=('teacher',id(self.teacher))
            if key not in cache:
                cache[key]=clipped_logit(self.teacher.predict_proba(data['fingerprints']))
            offset=cache[key]
            if self.C==0:
                return offset.copy()
        key=('features',id(self.prepared))
        if key not in cache:
            cache[key]=self.prepared.transform(data['input'])
        values=cache[key]
        if self.name.startswith('residual_'):
            return offset+values@self.coefficients
        return self.head.decision_function(values)


def candidates(name, data, y, groups, rows, settings, seed, cache=None):
    cache = {} if cache is None else cache
    key = family(name)
    if key not in cache:
        prepared = Prepared(name, settings, seed)
        features = prepared.fit_transform(data['input'], y)
        cache[key] = prepared, features
    prepared, features = cache[key]
    teacher_fit = None
    if name.startswith('residual_'):
        if 'teacher_fit' not in cache:
            cache['teacher_fit'] = cross_fit(data['fingerprints'], y, groups, settings['reference'], seed, rows)
        teacher_fit = cache['teacher_fit']
    grid = settings['C_candidates']
    if name.startswith('residual_'):
        grid = sorted(set([0., *grid]))
    for C in grid:
        yield C, NewModel(name, prepared, settings, seed).fit(data, features, y, groups, rows, C, teacher_fit)
