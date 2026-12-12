"""Serializable weighted offset heads, nonlinear transforms and parallel ensembles."""
import json
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.kernel_approximation import RBFSampler
from sklearn.ensemble import ExtraTreesRegressor

from dreamq.residual_quantum_kernel.teacher import clipped_logit
from marco.inputs import FeatureTransformer


def balancing_weights(y, group, mode):
    y=np.asarray(y,dtype=int);group=np.asarray(group,dtype=bool)
    weights=np.ones(len(y),dtype=float)
    if mode=='balanced':
        for target in [0,1]:
            selected=y==target;present=np.unique(group[selected])
            for value in present:
                mask=selected&(group==value)
                weights[mask]=selected.sum()/(len(present)*mask.sum())
        weights=np.minimum(weights,8.)
    elif mode!='standard':raise ValueError(mode)
    return weights/weights.mean()


class BranchTransform:
    def __init__(self,kind,seed,settings):self.kind,self.seed,self.settings=kind,int(seed),dict(settings)

    def fit(self,X,y,offset):
        self.dense_=not sparse.issparse(X)
        if self.dense_:
            self.imputer_=SimpleImputer(strategy='median',keep_empty_features=True).fit(X)
            X=self.imputer_.transform(X)
        if self.kind.startswith('qfe'):
            n=int(self.kind[3:])
            self.quantum_=FeatureTransformer(dict(family='night_branch',budget=X.shape[1],name='night_branch'),
                f'quantum_pls_residual{n}_residual_z_concat',self.settings,self.seed)
            self.quantum_.fit(X,np.asarray(y)-expit(offset),np.asarray(y))
        else:
            self.scaler_=StandardScaler(with_mean=self.dense_).fit(X)
            z=self.scaler_.transform(X)
            if self.kind=='rff':
                width=min(32,z.shape[0]-1,z.shape[1]-1)
                self.svd_=TruncatedSVD(n_components=width,n_iter=5,random_state=self.seed).fit(z)
                reduced=self.svd_.transform(z)
                self.reduced_scaler_=StandardScaler().fit(reduced)
                self.rff_=RBFSampler(gamma=1/width,n_components=512,random_state=self.seed).fit(reduced)
        return self

    def transform(self,X):
        if self.dense_:X=self.imputer_.transform(X)
        if self.kind.startswith('qfe'):return self.quantum_.transform(X)
        z=self.scaler_.transform(X)
        if self.kind=='rff':z=self.rff_.transform(self.reduced_scaler_.transform(self.svd_.transform(z)))
        return z


class OffsetHead:
    def __init__(self,backend,params,seed,threads=2):
        self.backend,self.params,self.seed,self.threads=backend,dict(params),int(seed),threads

    def fit(self,X,y,offset,weights):
        y=np.asarray(y,float);offset=np.asarray(offset,float);weights=np.asarray(weights,float)
        if y.shape!=offset.shape or len(y)!=X.shape[0] or not np.isfinite(offset).all():raise ValueError('Offset rows mismatch')
        if self.backend=='logistic':
            X=sparse.csr_matrix(X,dtype=np.float64)
            # Every backend sees training-only transformed coordinates.
            self.scaler_=StandardScaler(with_mean=False).fit(X)
            z=self.scaler_.transform(X);penalty=self.params['penalty'];denominator=weights.sum()
            def objective(beta):
                logits=offset+beta[0]+np.asarray(z@beta[1:]).ravel()
                errors=weights*(expit(logits)-y)
                loss=np.dot(weights,np.logaddexp(0.,logits)-y*logits)/denominator+penalty*np.dot(beta,beta)/2
                grad=np.r_[errors.sum(),np.asarray(z.T@errors).ravel()]/denominator+penalty*beta
                return loss,grad
            optimum=minimize(objective,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B',options=dict(maxiter=1200,ftol=1e-10))
            if not optimum.success:raise RuntimeError(f'Offset logistic: {optimum.message}')
            self.coef_=optimum.x;self.fit_info_=dict(iterations=int(optimum.nit),loss=float(optimum.fun),success=True)
        elif self.backend=='xgboost':
            import xgboost as xgb
            data=xgb.DMatrix(X,label=y,weight=weights,base_margin=offset,nthread=self.threads)
            params=dict(objective='binary:logistic',tree_method='hist',device='cuda:0',nthread=self.threads,
                max_bin=64,seed=self.seed,base_score=.5,verbosity=0,subsample=1.,colsample_bytree=.8,
                **{k:v for k,v in self.params.items() if k!='rounds'})
            self.model_=xgb.train(params,data,num_boost_round=self.params['rounds'])
            device=json.loads(self.model_.save_config())['learner']['generic_param']['device']
            if not device.startswith('cuda'):raise RuntimeError('XGBoost silently fell back from CUDA')
            self.fit_info_=dict(success=True,rounds=self.params['rounds'],device='cuda:0')
        elif self.backend=='forest':
            p=expit(offset);curvature=np.maximum(p*(1-p),.02)
            target=np.clip((y-p)/curvature,-10.,10.)
            self.model_=ExtraTreesRegressor(n_estimators=256,n_jobs=self.threads,random_state=self.seed,**self.params)
            self.model_.fit(X,target,sample_weight=weights*curvature)
            self.fit_info_=dict(success=True,target='clipped Newton residual',trees=256)
        else:raise ValueError(self.backend)
        return self

    def correction(self,X):
        if self.backend=='logistic':return self.coef_[0]+np.asarray(self.scaler_.transform(sparse.csr_matrix(X))@self.coef_[1:]).ravel()
        if self.backend=='xgboost':
            import xgboost as xgb
            data=xgb.DMatrix(X,base_margin=np.zeros(X.shape[0]),nthread=self.threads)
            return self.model_.predict(data,output_margin=True).astype(float)
        return self.model_.predict(X)


class FittedCorrection:
    def __init__(self,transform,head):self.transform,self.head=transform,head
    def correction(self,X):return self.head.correction(self.transform.transform(X))


class ParallelPredictor:
    """All branches trained against complete-base OOF, selected jointly inside CV.

    This is parallel residual stacking; AP predictions are never treated as OOF
    of a sequentially tuned AP pipeline.
    """
    def __init__(self,base,terms):self.base,self.terms=base,list(terms)
    def predict_proba(self,fingerprints,pharma,banks):
        baseline=self.base.predict_proba(fingerprints,pharma)
        active=[(name,model,scale) for name,model,scale in self.terms if scale!=0]
        if not active:return baseline
        logits=clipped_logit(baseline[:,1])
        for name,model,scale in active:logits=logits+scale*model.correction(banks[name])
        p=expit(logits);return np.column_stack([1-p,p])
