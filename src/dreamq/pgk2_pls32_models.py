"""Fold-local PLS and bounded-width QFE; standalone and residual classifiers.

This is a new architecture using QuantumFeatureMap, not Marco's QFE circuit.
32 PLS coordinates are reuploaded or divided into four eight-wire circuits.
"""
from dataclasses import dataclass
import numpy as np
import torch
from scipy import sparse
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import TruncatedSVD
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.kernel_approximation import RBFSampler
from dreamq.cross_validation import make_splits
from dreamq.pgk2_retune_models import WeightedHead
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.residual_quantum_kernel.quantum_feature_map import QuantumFeatureMap

class Reduction:
    def __init__(self,width,seed):self.width,self.seed=width,seed
    def fit(self,X,target):
        if sparse.issparse(X):X=X.toarray()
        X=np.asarray(X,dtype=np.float64)
        X=np.where(np.isfinite(X),X,np.nan)
        self.imputer=SimpleImputer(strategy='median',keep_empty_features=True).fit(X)
        self.scaler=StandardScaler().fit(self.imputer.transform(X))
        z=self.scaler.transform(self.imputer.transform(X));self.svd=None
        # All input features participate in fold-local reduction; retain 96 latent dimensions.
        if z.shape[1]>256:
            self.svd=TruncatedSVD(n_components=min(96,z.shape[1]-1,len(z)-1),n_iter=3,random_state=self.seed).fit(z)
            z=self.svd.transform(z)
        rank=np.linalg.matrix_rank(z-z.mean(axis=0));self.actual=min(self.width,z.shape[1],len(z)-1,rank)
        if self.actual<1:raise ValueError('Zero-rank representation')
        self.pls=PLSRegression(n_components=self.actual,scale=True,max_iter=500).fit(z,target)
        return self
    def transform(self,X):
        if sparse.issparse(X):X=X.toarray()
        z=self.scaler.transform(self.imputer.transform(np.where(np.isfinite(X),X,np.nan)))
        if self.svd is not None:z=self.svd.transform(z)
        return self.pls.transform(z)

class Map:
    def __init__(self,kind,seed,device):self.kind,self.seed,self.device=kind,seed,device
    def fit(self,z):
        self.scaler=StandardScaler().fit(z);u=self.scaler.transform(z)
        self.bounds=np.maximum(np.quantile(np.abs(u),.99,axis=0),1e-8)
        self.circuits=[]
        if self.kind=='rff':self.rff=RBFSampler(gamma=1/z.shape[1],n_components=128,random_state=self.seed).fit(u)
        if self.kind.startswith('qfe'):
            if self.kind=='qfe_blocks8':
                for start in range(0,z.shape[1],8):
                    end=min(start+8,z.shape[1]);q=end-start
                    self.circuits.append((start,end,QuantumFeatureMap(q,q,1,seed=self.seed+start,device=self.device).requires_grad_(False)))
            else:
                q=12 if self.kind=='qfe12_l1' else 8;layers=2 if self.kind=='qfe8_l2' else 1
                self.circuits=[(0,z.shape[1],QuantumFeatureMap(z.shape[1],q,layers,seed=self.seed,device=self.device).requires_grad_(False))]
        return self
    def transform(self,z):
        u=self.scaler.transform(z)
        if self.kind=='linear':return u
        if self.kind=='poly':return np.column_stack([u,u*u,u*np.roll(u,1,axis=1)])
        if self.kind=='rff':return np.column_stack([u,self.rff.transform(u)])
        angles=np.pi*np.clip(u/self.bounds,-1,1);out=[]
        with torch.no_grad():
            for start,end,circuit in self.circuits:
                device=next(circuit.parameters()).device
                out.append(circuit.project(torch.as_tensor(angles[:,start:end],dtype=torch.float64,device=device),block_size=64).cpu().numpy())
        return np.column_stack([u,*out])
    def cpu(self):
        for _,_,circuit in self.circuits:circuit.cpu()
        self.device='cpu';return self

class Teacher:
    def __init__(self,rows,svm,calibrator,audit):self.rows,self.svm,self.calibrator,self.audit=rows,svm,calibrator,audit
    def score(self,k):return clipped_logit(self.calibrator.predict_proba(self.svm.decision_function(k)[:,None])[:,1])

def teacher_fit(kernel,y,groups,rows,seed):
    splits,info=make_splits(y[rows],groups[rows],3,seed);margins=np.empty(len(rows));audit=[]
    for t,v in splits:
        a,b=rows[t],rows[v]
        svm=SVC(C=10.,kernel='precomputed',cache_size=128).fit(kernel[np.ix_(a,a)],y[a])
        margins[v]=svm.decision_function(kernel[np.ix_(b,a)])
        audit.append(dict(train=a.tolist(),valid=b.tolist()))
    calibrator=LogisticRegression(C=1000,max_iter=1000).fit(margins[:,None],y[rows])
    svm=SVC(C=10.,kernel='precomputed',cache_size=128).fit(kernel[np.ix_(rows,rows)],y[rows])
    return Teacher(rows,svm,calibrator,dict(splits=info,calibration=audit))

def teacher_crossfit(kernel,y,groups,rows,seed):
    splits,info=make_splits(y[rows],groups[rows],3,seed);offset=np.empty(len(rows));audit=[]
    for j,(t,v) in enumerate(splits):
        model=teacher_fit(kernel,y,groups,rows[t],seed+17+j)
        offset[v]=model.score(kernel[np.ix_(rows[v],rows[t])]);audit.append(dict(train=rows[t].tolist(),valid=rows[v].tolist(),nested=model.audit))
    full=teacher_fit(kernel,y,groups,rows,seed)
    return full,offset,dict(oof_splits=info,oof=audit,full=full.audit)

class Predictor:
    def __init__(self,reduction,mapping,scaler,head,recipe,teacher=None):
        self.reduction,self.mapping,self.scaler,self.head,self.recipe,self.teacher=reduction,mapping,scaler,head,recipe,teacher
    def predict(self,X,kernel=None):
        z=self.mapping.transform(self.reduction.transform(X))
        if self.recipe['mode']=='residual':return self.teacher.score(kernel)+self.recipe['scale']*self.head.correction(z)
        z=self.scaler.transform(z)
        if self.recipe['head']=='forest':return self.head.predict_proba(z)[:,1]
        return self.head.decision_function(z)
    def cpu(self):self.mapping.cpu();return self

def fit_head(z,y,recipe,offset=None,seed=6101):
    if recipe['mode']=='residual':
        head=WeightedHead(recipe['penalty']).fit(z,y,offset);return None,head
    scaler=StandardScaler().fit(z);u=scaler.transform(z)
    if recipe['head']=='lr':head=LogisticRegression(C=recipe['C'],class_weight='balanced',max_iter=1500)
    elif recipe['head']=='rbf':head=SVC(C=recipe['C'],gamma='scale',class_weight='balanced',cache_size=128)
    elif recipe['head']=='rank':
        rng=np.random.default_rng(seed);positive=np.flatnonzero(y==1);negative=np.flatnonzero(y==0);pairs=[]
        for i in positive:
            distance=np.sum((u[negative]-u[i])**2,axis=1)
            hard=negative[np.argsort(distance)[:64]]
            random=rng.choice(negative,min(128,len(negative)),replace=False)
            pairs.append(u[i]-u[np.unique(np.r_[hard,random])])
        delta=np.concatenate(pairs)
        head=LinearSVC(C=.01,fit_intercept=False,dual='auto',max_iter=10000,random_state=seed)
        head.fit(np.vstack([delta,-delta]),np.r_[np.ones(len(delta)),np.zeros(len(delta))])
        return scaler,head
    else:head=ExtraTreesClassifier(n_estimators=192,min_samples_leaf=3,max_features=.7,class_weight='balanced',n_jobs=2,random_state=seed)
    head.fit(u,y);return scaler,head
