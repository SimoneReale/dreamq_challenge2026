"""One autonomous outside-family classifier, with training-only calibration."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.linear_model import LogisticRegression
from dreamq.cross_validation import make_splits
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.night_branches_features import inputs as chemical_inputs
from dreamq.pgk2_v2.engine import motif
from marco.inputs import input_banks

SPEC=dict(classifier='logistic',C=.01,class_weight='balanced',minimum_occurrence=3,calibration_C=1.,seed=5101)


def design(frame,config):
    _,banks,_=input_banks(frame,config);chemical,_=chemical_inputs(frame,config['cache_dir'])
    pharma=normalize(sparse.csr_matrix(banks['pharm2d']),norm='l2');erg=normalize(sparse.csr_matrix(chemical['erg']),norm='l2')
    x=sparse.hstack([pharma,erg],format='csr')
    if not np.isfinite(x.data).all():raise ValueError('Nonfinite specialist inputs')
    return x


class Readout:
    def fit(self,X,y):
        X=sparse.csr_matrix(X);y=np.asarray(y,int)
        if set(np.unique(y))!={0,1}:raise ValueError('Both specialist classes required')
        counts=np.asarray((X!=0).sum(0)).ravel();self.columns=np.flatnonzero((counts>=SPEC['minimum_occurrence'])&(counts<len(y)))
        if not len(self.columns):raise ValueError('No supported specialist coordinates')
        self.scaler=StandardScaler(with_mean=False).fit(X[:,self.columns])
        self.model=LogisticRegression(C=SPEC['C'],class_weight='balanced',solver='liblinear',max_iter=2000,random_state=SPEC['seed']).fit(self.scaler.transform(X[:,self.columns]),y)
        if self.model.n_iter_.max()>=2000:raise RuntimeError('Specialist did not converge')
        return self
    def margin(self,X):return self.model.decision_function(self.scaler.transform(X[:,self.columns]))


class Specialist:
    def fit(self,X,y,groups,row_ids):
        y=np.asarray(y,int);groups=np.asarray(groups);row_ids=np.asarray(row_ids,int)
        splits,self.split_info=make_splits(y,groups,3,SPEC['seed']);oof=np.full(len(y),np.nan);self.audit=[]
        for train,valid in splits:
            head=Readout().fit(X[train],y[train]);oof[valid]=head.margin(X[valid])
            self.audit.append(dict(train=row_ids[train].tolist(),valid=row_ids[valid].tolist(),training_positive_count=int(y[train].sum())))
        if not np.isfinite(oof).all():raise ValueError('Incomplete specialist calibration OOF')
        self.calibrator=LogisticRegression(C=SPEC['calibration_C'],solver='lbfgs').fit(oof[:,None],y)
        self.readout=Readout().fit(X,y);self.row_ids=row_ids;self.positives=int(y.sum());return self
    def score(self,X):return clipped_logit(self.calibrator.predict_proba(self.readout.margin(X)[:,None])[:,1])


def route(reference,specialist,outside):
    outside=np.asarray(outside,bool);out=np.asarray(reference,float).copy();specialist=np.asarray(specialist,float)
    if specialist.shape!=(outside.sum(),):raise ValueError('Specialist score routing mismatch')
    out[outside]=specialist
    return out


class OutsidePipeline:
    def __init__(self,reference,specialist):self.reference,self.specialist=reference,specialist
    def score(self,frame,config,ablate_quantum=False):
        baseline=self.reference.score(frame,config,ablate_quantum);outside=~motif(frame)
        if outside.any():baseline=route(baseline,self.specialist.score(design(frame[outside],config)),outside)
        return baseline
