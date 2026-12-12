"""Reloadable joint residual models; existing Marco encoders remain unchanged."""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator as F

from dreamq.cross_validation import make_splits
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.residual_quantum_kernel.tanimoto import tanimoto_kernel
from dreamq.pgk2_targeted_models import Preprocessor,raw_bank
from dreamq.pgk2_v2.maps import FeatureTransform
from dreamq.pgk2_v2.engine import folded_ap
from marco.inputs import input_banks


TEACHERS=[dict(view=v,C=c) for v in ['morgan2','morgan3','functional_mix'] for c in [.1,1.,10.]]
# A compact, explicit search; scales reuse fitted heads and feature maps.
HEADS=[dict(family=family,regularization=reg,weight=weight)
       for family,regs,weight in [('joint',[.001,.01,.1],1.),('linear',[.01,.1],1.),
                                 ('rff',[.01,.1],1.),('qfe1',[.01,.1],1.),
                                 ('qfe2',[.01,.1],1.),('amide_balanced',[.01,.1],5.)]
       for reg in regs]
SCALES=[.25,.5,1.]


def binary_morgan(frame,radius):
    gen=F.GetMorganGenerator(radius=radius,fpSize=2048,includeChirality=True)
    indices=[];ptr=[0]
    for smiles in frame.canonical_smiles:
        indices.extend(sorted(gen.GetFingerprint(Chem.MolFromSmiles(smiles)).GetOnBits()));ptr.append(len(indices))
    return sparse.csr_matrix((np.ones(len(indices)),indices,ptr),shape=(len(frame),2048))


def kernel_for(view,banks,references):
    if view=='functional_mix':return .5*tanimoto_kernel(banks['morgan2'],references['morgan2'])+.5*tanimoto_kernel(banks['functional'],references['functional'])
    return tanimoto_kernel(banks[view],references[view])


class KernelTeacher:
    """Calibrator sees group-OOF margins within this model's training set only."""
    def __init__(self,spec,seed):self.spec,self.seed=dict(spec),seed
    def fit(self,kernel,y,groups,row_ids):
        y=np.asarray(y);self.row_ids=np.asarray(row_ids);splits,self.split_info=make_splits(y,groups,3,self.seed)
        margin=np.empty(len(y));self.audit=[]
        for train,valid in splits:
            svm=SVC(C=self.spec['C'],kernel='precomputed',cache_size=128).fit(kernel[np.ix_(train,train)],y[train])
            margin[valid]=svm.decision_function(kernel[np.ix_(valid,train)])
            self.audit.append(dict(train=self.row_ids[train].tolist(),valid=self.row_ids[valid].tolist()))
        self.calibrator=LogisticRegression(C=1000,solver='lbfgs').fit(margin[:,None],y)
        self.svm=SVC(C=self.spec['C'],kernel='precomputed',cache_size=128).fit(kernel,y)
        return self
    def score_kernel(self,kernel):
        margin=self.svm.decision_function(kernel)
        return clipped_logit(self.calibrator.predict_proba(margin[:,None])[:,1])
    def score(self,banks):return self.score_kernel(kernel_for(self.spec['view'],banks,self.references))


class WeightedHead:
    def __init__(self,reg):self.reg=reg
    def fit(self,X,y,offset,weight=None):
        X=sparse.csr_matrix(X,dtype=float);y=np.asarray(y,float);offset=np.asarray(offset,float)
        if offset.shape!=y.shape or not np.isfinite(offset).all():raise ValueError('Invalid offsets')
        w=np.ones(len(y)) if weight is None else np.asarray(weight,float)
        if np.any(w<=0) or not np.isfinite(w).all():raise ValueError('Invalid weights')
        w=w/w.sum();self.scaler=StandardScaler(with_mean=False).fit(X);z=self.scaler.transform(X)
        def loss(beta):
            score=offset+beta[0]+np.asarray(z@beta[1:]).ravel();error=w*(expit(score)-y)
            return float(w@(np.logaddexp(0,score)-y*score)+self.reg/2*(beta@beta)),np.r_[error.sum(),np.asarray(z.T@error).ravel()]+self.reg*beta
        result=minimize(loss,np.zeros(X.shape[1]+1),jac=True,method='L-BFGS-B',options=dict(maxiter=700,ftol=1e-10))
        if not result.success:raise RuntimeError('Joint head did not converge: '+result.message)
        self.coef=result.x;self.audit=dict(iterations=int(result.nit),loss=float(result.fun),regularization=self.reg,dimensions=X.shape[1])
        return self
    def correction(self,X):return self.coef[0]+np.asarray(self.scaler.transform(sparse.csr_matrix(X))@self.coef[1:]).ravel()


class ExtraFeatures:
    def __init__(self,family,seed,device='cuda:0'):self.family,self.seed,self.device=family,seed,device
    def fit(self,bits,desc,y,offset):
        self.prep=Preprocessor(True,self.seed).fit(bits,desc);raw=self.prep.transform(bits,desc)
        mapping='qfe' if self.family.startswith('qfe') else ('rff' if self.family=='rff' else 'linear')
        self.transformer=FeatureTransform(dict(map=mapping,reduction='pls_residual',components=8,qubits=8,layers=2 if self.family=='qfe2' else 1),self.seed,self.device).fit(raw,y,expit(offset))
        return self
    def transform(self,bits,desc,ablate=False):
        x=self.transformer.transform(self.prep.transform(bits,desc))
        return np.zeros_like(x) if ablate and self.family.startswith('qfe') else x


def design(legacy_features,ap,extra=None,ablate=False):
    q=np.asarray(legacy_features).copy()
    if q.shape[1]!=36:raise ValueError('Expected cached PLS12 + 24 QFE coordinates')
    if ablate:q[:,12:]=0
    parts=[sparse.csr_matrix(q),ap]
    if extra is not None:parts.append(sparse.csr_matrix(extra))
    return sparse.hstack(parts,format='csr')


class JointMember:
    def __init__(self,teacher,legacy_transformer,head,scale,extra,seed):
        self.teacher,self.legacy_transformer,self.head,self.scale,self.extra,self.seed=teacher,legacy_transformer,head,scale,extra,seed
    def score_arrays(self,banks,pharma,ap,bits,desc,ablate=False):
        extra=None if self.extra is None else self.extra.transform(bits,desc,ablate)
        x=design(self.legacy_transformer.transform(pharma),ap,extra,ablate)
        return self.teacher.score(banks)+self.scale*self.head.correction(x)


class JointEnsemble:
    def __init__(self,members,variant):self.members,self.variant=members,variant
    def score(self,frame,config,ablate_quantum=False):
        fp,banks,_=input_banks(frame,config);bits,desc=raw_bank(frame);ap=folded_ap(frame)
        teachers=dict(morgan2=fp,morgan3=binary_morgan(frame,3),functional=bits)
        return np.mean([m.score_arrays(teachers,banks['pharm2d'],ap,bits,desc,ablate_quantum) for m in self.members],axis=0)
