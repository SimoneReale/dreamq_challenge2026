"""Predeclared overnight hypotheses; C remains a genuine readout penalty."""
import numpy as np
from dreamq.residual_quantum_kernel.residual_model import sample_landmarks
from dreamq.residual_quantum_kernel.teacher import cross_fit
from .encoding_v3 import Coordinates
from .new_models import NewModel
from .overnight_maps import OvernightKernel, ResidualAlignedMap


SPECS = {}
for suffix,strength in [('000',0.),('003',.03),('010',.1),('030',.3)]:
    for family,label in [('local_phase','local'),('quantum_phase','zz')]:
        SPECS[f'residual_weak_{label}_{suffix}']={'kind':'fidelity','family':family,'strength':strength}
for family,label in [('amplitude','amp'),('local_phase','local'),('quantum_phase','zz')]:
    SPECS[f'residual_projected_{label}']={'kind':'projected','family':family,'strength':.1,'projected':True}
for family,label in [('local_phase','local'),('quantum_phase','zz')]:
    SPECS[f'residual_mix_{label}']={'kind':'fidelity','family':family,'strength':.1,'mixture':.25}
for width,label in [(.5,'wide'),(1.,'median'),(2.,'narrow')]:
    SPECS[f'residual_median_rbf_{label}']={'kind':'rbf','bandwidth':width}
SPECS['residual_laplacian']={'kind':'laplacian'}
SPECS['residual_mix_rbf']={'kind':'rbf','mixture':.25}
for family in ['metric','local','zz']:
    SPECS[f'residual_learned_{family}']={'kind':'learned','family':family}
for family in ['metric','local','zz']:
    SPECS[f'residual_learned_projected_{family}']={'kind':'learned','family':family,'projected':True}
V4_MODELS = tuple(SPECS)


class Prepared:
    def __init__(self,coordinates,encoder):
        self.coordinates,self.encoder=coordinates,encoder

    def transform(self,raw):
        return self.encoder.transform(self.coordinates.transform(raw))


def candidates(name,data,y,groups,rows,settings,seed,cache=None):
    cache={} if cache is None else cache
    if 'v3_coordinates' not in cache:
        coordinates=Coordinates(settings['input'],seed).fit(data['input'])
        cache['v3_coordinates']=coordinates,coordinates.transform(data['input'])
    coordinates,values=cache['v3_coordinates']
    if 'teacher_fit' not in cache:
        cache['teacher_fit']=cross_fit(data['fingerprints'],y,groups,settings['reference'],seed,rows)
    teacher_fit=cache['teacher_fit']
    if 'v4_landmarks' not in cache:
        cache['v4_landmarks']=sample_landmarks(y,settings['kernel_landmarks'],seed,'class_aware',.25)
    key=('v4',name)
    if key not in cache:
        spec=SPECS[name]
        map_key=('v4map',spec.get('family')) if spec['kind']=='learned' else None
        options=settings['overnight_v4']
        landmarks=cache['v4_landmarks']
        if map_key is not None and map_key not in cache:
            local=sample_landmarks(y[landmarks],options['alignment_points'],seed,'class_aware',.25)
            cache[map_key]=ResidualAlignedMap(spec['family'],seed,options).fit(values,landmarks[local],teacher_fit.residuals)
        encoder=OvernightKernel(spec,settings,seed,landmarks,teacher_fit.residuals,cache.get(map_key))
        features=encoder.fit_transform(values)
        if map_key is not None:
            cache[map_key]=encoder.map
        cache[key]=Prepared(coordinates,encoder),features
    prepared,features=cache[key]
    for C in sorted(set([0.,*settings['C_candidates']])):
        yield C,NewModel(name,prepared,settings,seed).fit(data,features,y,groups,rows,C,teacher_fit)


def active_zz(name,model):
    spec=SPECS.get(name)
    if not spec or model.C==0:
        return False
    encoder=model.prepared.encoder
    if spec.get('family')=='zz':
        return bool(np.linalg.norm(encoder.map.weights)>1e-10)
    return spec.get('family')=='quantum_phase' and spec.get('strength',0)>0
