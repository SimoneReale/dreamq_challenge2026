"""Input ablations and full-coordinate amplitude/phase kernel readouts."""
import numpy as np

from dreamq.residual_quantum_kernel.teacher import cross_fit
from .encoding_v3 import Coordinates, EncodingKernel
from .new_models import NewModel

V3_MODELS = ('linear_coordinates','angle_coordinates','coordinate_rbf','amplitude_control',
             'local_phase','quantum_phase','residual_coordinate_rbf','residual_amplitude_control',
             'residual_local_phase','residual_quantum_phase')


def family(name):
    name = name.removeprefix('residual_')
    return 'rbf' if name == 'coordinate_rbf' else 'amplitude' if name == 'amplitude_control' else name


class Prepared:
    def __init__(self, coordinates, settings, seed, kind):
        self.coordinates, self.settings, self.seed, self.kind = coordinates, settings, seed, kind

    def fit_transform(self, values, y):
        if self.kind == 'linear_coordinates':
            return values
        if self.kind == 'angle_coordinates':
            return np.pi*np.tanh(values/3)
        self.encoder = EncodingKernel(self.kind, self.settings, self.seed)
        return self.encoder.fit_transform(values, y)

    def transform(self, raw):
        values = self.coordinates.transform(raw)
        if self.kind == 'linear_coordinates':
            return values
        if self.kind == 'angle_coordinates':
            return np.pi*np.tanh(values/3)
        return self.encoder.transform(values)


def candidates(name, data, y, groups, rows, settings, seed, cache=None):
    cache = {} if cache is None else cache
    if 'v3_coordinates' not in cache:
        coordinates = Coordinates(settings['input'], seed).fit(data['input'])
        cache['v3_coordinates'] = coordinates, coordinates.transform(data['input'])
    coordinates, values = cache['v3_coordinates']
    key = ('v3', family(name))
    if key not in cache:
        prepared = Prepared(coordinates, settings, seed, key[1])
        cache[key] = prepared, prepared.fit_transform(values, y)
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
