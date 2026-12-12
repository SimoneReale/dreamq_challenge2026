"""Reloadable small corrections to the complete QFE12 + AtomPair baseline."""
import numpy as np
from scipy import sparse
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.decomposition import TruncatedSVD
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator as F

from dreamq.features import DESCRIPTORS
from dreamq.pgk2_v2.maps import FeatureTransform
from dreamq.pgk2_v2.readouts import Readout,sample_pairs
from dreamq.pgk2_v2.engine import folded_ap,motif
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from marco.inputs import input_banks


VARIANTS={
    'A_base':dict(complexity=0),
    'B_linear':dict(mapping='linear',robust=False,readout='offset',scale=.25,complexity=1),
    'B_robust_linear':dict(mapping='linear',robust=True,readout='offset',scale=.25,complexity=1),
    'B_robust_rff':dict(mapping='rff',robust=True,readout='offset',scale=.25,complexity=2),
    'B_robust_qfe8':dict(mapping='qfe',robust=True,readout='offset',scale=.25,complexity=2),
    'B_robust_qfe8_L2':dict(mapping='qfe',robust=True,readout='offset',scale=.25,layers=2,complexity=3),
    'C_hard_linear':dict(mapping='linear',robust=True,readout='amide_pairwise',scale=.25,complexity=2),
    'C_hard_qfe8':dict(mapping='qfe',robust=True,readout='amide_pairwise',scale=.25,complexity=3),
}


def raw_bank(frame):
    """Fixed RDKit FCFP radius2/2048 and existing20 physicochemical descriptors."""
    generator=F.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True,atomInvariantsGenerator=F.GetMorganFeatureAtomInvGen())
    indices=[];ptr=[0];values=[]
    for smiles in frame.canonical_smiles:
        molecule=Chem.MolFromSmiles(smiles)
        indices.extend(sorted(generator.GetFingerprint(molecule).GetOnBits()));ptr.append(len(indices));row=[]
        for _,function in DESCRIPTORS:
            try:row.append(float(function(molecule)))
            except Exception:row.append(np.nan)
        values.append(row)
    return sparse.csr_matrix((np.ones(len(indices)),indices,ptr),shape=(len(frame),2048)),np.asarray(values,float)


class Preprocessor:
    def __init__(self,robust=True,seed=2055):self.robust,self.seed=robust,seed
    def fit(self,bits,descriptors):
        count=np.asarray(bits.sum(0)).ravel();minimum=3 if self.robust else 1
        self.columns=np.flatnonzero((count>=minimum)&(count<bits.shape[0]))
        self.imputer=SimpleImputer(strategy='median',keep_empty_features=True).fit(np.where(np.isfinite(descriptors),descriptors,np.nan))
        clean=self.imputer.transform(np.where(np.isfinite(descriptors),descriptors,np.nan))
        self.low=np.quantile(clean,.01,axis=0) if self.robust else np.full(clean.shape[1],-np.inf)
        self.high=np.quantile(clean,.99,axis=0) if self.robust else np.full(clean.shape[1],np.inf)
        self.svd=None
        if len(self.columns)>1:
            self.svd=TruncatedSVD(n_components=min(24,len(self.columns)-1,bits.shape[0]-1),n_iter=3,random_state=self.seed).fit(bits[:,self.columns])
        self.audit=dict(fit_rows=bits.shape[0],fingerprint='RDKit feature Morgan radius2 binary2048 chirality',
            retained_bits=len(self.columns),minimum_occurrence=minimum,constant_bits_removed=True,
            descriptors=[name for name,_ in DESCRIPTORS],descriptor_winsorization=[.01,.99] if self.robust else None,
            svd_dimensions=self.svd.n_components if self.svd is not None else 1,
            chemistry='original canonical isomeric structures; no salt removal/neutralization/tautomer transformation')
        return self
    def transform(self,bits,descriptors):
        clean=self.imputer.transform(np.where(np.isfinite(descriptors),descriptors,np.nan))
        clip=np.clip(clean,self.low,self.high)
        self.last_clipping_rate=float(np.mean(clip!=clean)) if len(clean) else 0.
        scores=self.svd.transform(bits[:,self.columns]) if self.svd is not None else np.zeros((bits.shape[0],1))
        return np.column_stack([scores,clip])


class AmidePairwise:
    """Fixed zero intercept; within-whole-baseline-fold hard/random pairs."""
    def fit(self,X,y,offset,folds,inside,groups,seed=2055):
        from sklearn.preprocessing import StandardScaler
        self.scaler=StandardScaler().fit(X);z=self.scaler.transform(X)
        pairs,w=sample_pairs(np.asarray(y),np.asarray(offset),np.asarray(folds),seed,per_positive=32,top_weight=2.)
        self.zero=len(pairs)<3
        self.audit=dict(pairs=len(pairs),intercept='zero',offset='entire QFE12 + AtomPair cross-fitted model',
            pair_scope='same whole-baseline OOF model',negative_amide_multiplier=2.,outside_positive_multiplier=2.,
            positive_ids_local=np.unique(pairs[:,0]).tolist() if len(pairs) else [])
        if self.zero:self.audit['fallback']='too few within-fold positive-negative pairs';return self
        assert np.all(np.asarray(folds)[pairs[:,0]]==np.asarray(folds)[pairs[:,1]])
        w*=np.where(np.asarray(inside)[pairs[:,1]],2.,1.)
        total=np.bincount(pairs[:,0],weights=w,minlength=len(y));w/=total[pairs[:,0]]
        positive=np.unique(pairs[:,0]);_,idx,count=np.unique(np.asarray(groups)[positive],return_inverse=True,return_counts=True)
        population=dict(zip(positive,count[idx]));w/=np.array([population[i] for i in pairs[:,0]])
        w*=np.where(np.asarray(inside)[pairs[:,0]],1.,2.);w/=w.sum()
        d=z[pairs[:,0]]-z[pairs[:,1]];base=np.asarray(offset)[pairs[:,0]]-np.asarray(offset)[pairs[:,1]]
        def loss(beta):
            score=base+d@beta
            return float(w@np.logaddexp(0,-score)+.05*beta@beta),d.T@(-w*expit(-score))+.1*beta
        result=minimize(loss,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=600,ftol=1e-10))
        if not result.success:raise RuntimeError('Pairwise correction failed: '+result.message)
        self.coef=result.x;self.audit.update(iterations=int(result.nit),positive_coverage=len(positive),max_effective_pair_weight=float(w.max()))
        return self
    def correction(self,X):return np.zeros(len(X)) if self.zero else self.scaler.transform(X)@self.coef


class Correction:
    def __init__(self,preprocessor,transform,head,kind,scale):
        self.preprocessor,self.transform,self.head,self.kind,self.scale=preprocessor,transform,head,kind,scale
    def delta(self,bits,descriptors,offset,inside,ablate_quantum=False):
        x=self.transform.transform(self.preprocessor.transform(bits,descriptors))
        if ablate_quantum and self.transform.kind.startswith('qfe'):x=np.zeros_like(x)
        if self.kind=='amide_pairwise':return self.scale*self.head.correction(x)
        return self.head.score(x,offset,inside,self.scale)-offset


class BaseBundle:
    def __init__(self,legacy,atom_pair_head,scale=.5):self.legacy,self.atom_pair_head,self.scale=legacy,atom_pair_head,scale
    def score(self,fp,pharma,atom_pair,ablate_quantum=False):
        probability=self.legacy.predict_proba(fp,pharma)[:,1]
        if ablate_quantum and self.legacy.corrector is not None and self.legacy.scale!=0:
            x=self.legacy.transformer.transform(pharma).copy();x[:,12:]=0
            probability=expit(clipped_logit(self.legacy.teacher.predict_proba(fp))+self.legacy.scale*self.legacy.corrector.correction(x))
        return clipped_logit(probability)+self.scale*self.atom_pair_head.correction(atom_pair)


class Member:
    def __init__(self,base,correction,seed):self.base,self.correction,self.seed=base,correction,seed
    def score_arrays(self,fp,pharma,ap,bits,descriptors,inside,ablate_quantum=False):
        score=self.base.score(fp,pharma,ap,ablate_quantum)
        if self.correction is not None:score+=self.correction.delta(bits,descriptors,score,inside,ablate_quantum)
        return score


class Ensemble:
    def __init__(self,members,variant):self.members,self.variant=members,variant
    def score(self,frame,config,ablate_quantum=False):
        fp,banks,_=input_banks(frame,config);ap=folded_ap(frame);bits,desc=raw_bank(frame);inside=motif(frame)
        return np.mean([m.score_arrays(fp,banks['pharm2d'],ap,bits,desc,inside,ablate_quantum) for m in self.members],axis=0)


def fit_correction(name,bits,descriptors,y,offset,folds,inside,groups,seed,device):
    if name=='A_base':return None,{}
    spec=VARIANTS[name]
    prep=Preprocessor(spec['robust'],seed).fit(bits,descriptors);raw=prep.transform(bits,descriptors)
    transform=FeatureTransform(dict(map=spec['mapping'],reduction='pls_residual',components=8,qubits=8,layers=spec.get('layers',1)),seed,device).fit(raw,y,expit(offset))
    x=transform.transform(raw)
    if spec['readout']=='amide_pairwise':head=AmidePairwise().fit(x,y,offset,folds,inside,groups,seed)
    else:head=Readout('offset',.1,seed).fit(x,y,offset,folds,inside,groups=groups)
    return Correction(prep,transform,head,spec['readout'],spec['scale']),dict(preprocessing=prep.audit,transform=transform.audit,readout=head.audit)
