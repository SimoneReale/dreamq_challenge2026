"""Reloadable fixed C10/ErG probability mixtures."""
import numpy as np
from scipy.special import expit
from marco.inputs import input_banks
from dreamq.pgk2_v2.engine import folded_ap
from dreamq.night_branches_features import inputs as chemical_inputs
from dreamq.residual_quantum_kernel.teacher import clipped_logit

# Fixed before evaluating the new folds; weights are baseline, C10, ErG.
MIXES={'baseline':(1.,0.,0.),'c10_p30':(.7,.3,0.),'erg_p15':(.85,0.,.15),
       'c10_erg_15_15':(.7,.15,.15),'c10_erg_30_15':(.55,.3,.15),
       'c10_erg_20_10':(.7,.2,.1)}


def mix(base,c10,erg,weights):
    a,b,c=weights
    if min(weights)<0 or not np.isclose(sum(weights),1):raise ValueError('Invalid mixture weights')
    if b==c==0:return np.asarray(base).copy()
    return clipped_logit(a*expit(base)+b*np.asarray(c10)+c*np.asarray(erg))


class Member:
    def __init__(self,base,teacher,erg,seed,weights):self.base,self.teacher,self.erg,self.seed,self.weights=base,teacher,erg,seed,weights
    def score_arrays(self,fp,pharma,ap,chemical,ablate=False):
        base=self.base.score(fp,pharma,ap,ablate)
        c10=expit(self.teacher.score(dict(morgan2=fp))) if self.weights[1] else np.zeros(len(base))
        erg=self.erg.probability(chemical['erg']) if self.weights[2] else np.zeros(len(base))
        return mix(base,c10,erg,self.weights)


class Ensemble:
    def __init__(self,members,variant):self.members,self.variant=members,variant
    def score(self,frame,config,ablate_quantum=False):
        fp,banks,_=input_banks(frame,config);ap=folded_ap(frame)
        chemical,_=chemical_inputs(frame,config['cache_dir']) if any(m.weights[2] for m in self.members) else ({},None)
        return np.mean([m.score_arrays(fp,banks['pharm2d'],ap,chemical,ablate_quantum) for m in self.members],axis=0)
