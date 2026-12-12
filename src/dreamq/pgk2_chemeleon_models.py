"""CheMeleon-only teacher and residual QFE: no Morgan/Tanimoto inputs."""
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from dreamq.cross_validation import make_splits
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.pgk2_v2.maps import FeatureTransform
from dreamq.pgk2_retune_models import WeightedHead

SPEC=dict(teacher='LinearSVC',C=.01,class_weight='balanced',calibration='group-OOF sigmoid',
          quantum='CheMeleon -> training-only SVD64 -> PLS12 on teacher OOF residual -> QFE12, 1 layer; concat 12 classical + 48 quantum',
          head_regularization=.1,residual_scale=.5,seed=6101)


class Teacher:
    def __init__(self,seed=6101):self.seed=seed
    def fit_core(self,X,y,rows):
        X=np.asarray(X);valid=np.isfinite(X).all(1);y=np.asarray(y);rows=np.asarray(rows)
        if set(np.unique(y[valid]))!={0,1}:raise ValueError('Both available classes required')
        self.scaler=StandardScaler().fit(X[valid]);self.svm=LinearSVC(C=SPEC['C'],class_weight='balanced',dual='auto',max_iter=10000,random_state=self.seed).fit(self.scaler.transform(X[valid]),y[valid])
        self.available_train=rows[valid].tolist();self.missing_train=rows[~valid].tolist();return self
    def margin(self,X):
        X=np.asarray(X);missing=~np.isfinite(X).all(1);clean=np.where(np.isfinite(X),X,self.scaler.mean_)
        return self.svm.decision_function(self.scaler.transform(clean))
    def fit(self,X,y,groups,rows):
        X=np.asarray(X);y=np.asarray(y);rows=np.asarray(rows);groups=np.asarray(groups)
        splits,self.split_info=make_splits(y,groups,3,self.seed);margin=np.full(len(y),np.nan);self.audit=[]
        for i,(t,v) in enumerate(splits):
            child=Teacher(self.seed+i+1).fit_core(X[t],y[t],rows[t]);margin[v]=child.margin(X[v])
            self.audit.append(dict(train=rows[t].tolist(),valid=rows[v].tolist(),fit_rows=child.available_train,missing_rows_excluded=child.missing_train))
        available=np.isfinite(X).all(1)
        self.calibrator=LogisticRegression(C=1000,solver='lbfgs').fit(margin[available,None],y[available]);self.fit_core(X,y,rows);return self
    def score(self,X):return clipped_logit(self.calibrator.predict_proba(self.margin(X)[:,None])[:,1])


def teacher_oof(X,y,groups,rows,seed):
    X=np.asarray(X);y=np.asarray(y);rows=np.asarray(rows);groups=np.asarray(groups)
    splits,info=make_splits(y,groups,3,seed);scores=np.full(len(y),np.nan);audit=[]
    for i,(t,v) in enumerate(splits):
        teacher=Teacher(seed+i+1).fit(X[t],y[t],groups[t],rows[t]);scores[v]=teacher.score(X[v]);audit.append(dict(train=rows[t].tolist(),valid=rows[v].tolist(),calibration=teacher.audit))
    if not np.isfinite(scores).all():raise ValueError('Incomplete teacher OOF')
    return scores,dict(split_info=info,folds=audit)


class QuantumResidual:
    def __init__(self,teacher,transform,head,seed):self.teacher,self.transform,self.head,self.seed=teacher,transform,head,seed
    def score(self,X,ablate=False):
        base=self.teacher.score(X);X=np.asarray(X);clean=np.where(np.isfinite(X),X,self.teacher.scaler.mean_)
        classical=self.transform_reduced(clean);quantum=self.transform.transform(clean)
        if ablate:quantum=np.zeros_like(quantum)
        return base+SPEC['residual_scale']*self.head.correction(np.column_stack([classical,quantum]))
    def transform_reduced(self,X):
        transform=self.transform;x=transform.imputer.transform(np.where(np.isfinite(X),X,np.nan));x=transform.input_scaler.transform(x)
        if transform.svd is not None:x=transform.svd.transform(x)
        return transform.reducer.transform(x)


def fit_quantum(X,y,groups,rows,seed,device='cuda:0'):
    X=np.asarray(X);y=np.asarray(y);rows=np.asarray(rows);groups=np.asarray(groups)
    offset,audit=teacher_oof(X,y,groups,rows,seed);teacher=Teacher(seed).fit(X,y,groups,rows)
    available=np.isfinite(X).all(1);clean=X[available]
    transform=FeatureTransform(dict(map='qfe',reduction='pls_residual',components=12,qubits=12,layers=1),seed,device).fit(clean,y[available],expit(offset[available]))
    temp=QuantumResidual(teacher,transform,None,seed)
    classical=temp.transform_reduced(clean);quantum=transform.transform(clean)
    head=WeightedHead(SPEC['head_regularization']).fit(np.column_stack([classical,quantum]),y[available],offset[available])
    return QuantumResidual(teacher,transform,head,seed),dict(teacher_oof=audit,teacher_calibration=teacher.audit,
        quantum_transform=transform.audit,head=head.audit,missing_rows_excluded=rows[~available].tolist())
