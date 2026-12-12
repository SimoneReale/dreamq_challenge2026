import numpy as np
from scipy import sparse
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import ExtraTreesClassifier


def sample_pairs(y,offset,folds,seed=2055,per_positive=24,top_weight=1.):
    rng=np.random.default_rng(seed);pairs=[];weights=[]
    for fold in np.unique(folds):
        p=np.flatnonzero((y==1)&(folds==fold));n=np.flatnonzero((y==0)&(folds==fold))
        if not len(n):continue
        hard=n[np.argsort(-offset[n],kind='stable')[:min(per_positive//2,len(n))]]
        for i in p:
            random=rng.choice(n,min(per_positive//2,len(n)),replace=False)
            chosen=sorted(set(hard)|set(random))
            for j in chosen:pairs.append((int(i),int(j)));weights.append(top_weight if j in hard else 1.)
    return np.asarray(pairs,dtype=int).reshape(-1,2),np.asarray(weights,dtype=float)


class Readout:
    def __init__(self,kind='offset',penalty=.01,seed=2055,shared=False):
        self.kind,self.penalty,self.seed,self.shared=kind,penalty,seed,shared
    def design(self,X,motif,fit=False):
        if fit:self.scaler=StandardScaler(with_mean=False).fit(X)
        z=sparse.csr_matrix(self.scaler.transform(X),dtype=float)
        if self.shared and self.outside_supported:
            inside=np.asarray(motif,float)
            z=sparse.hstack([z,z.multiply(inside[:,None]),z.multiply((1-inside)[:,None])],format='csr')
        return z
    def fit(self,X,y,offset,folds,motif,pairs=None,top_weight=1.,groups=None):
        y=np.asarray(y);offset=np.asarray(offset);self.outside_supported=int(((y==1)&~np.asarray(motif,bool)).sum())>=3
        z=self.design(X,motif,fit=True);self.audit=dict(kind=self.kind,training_rows=len(y),shared=self.shared,
            outside_positive_support=int(((y==1)&~np.asarray(motif,bool)).sum()),outside_deviation_enabled=self.outside_supported)
        if self.kind=='diffusion':self.audit['score']='mean positive-minus-negative diffusion channels; not calibrated probability';return self
        if self.kind in ['stacking','recalibration','standalone_lr']:
            a=offset[:,None] if self.kind=='recalibration' else (sparse.hstack([offset[:,None],z],format='csr') if self.kind=='stacking' else z)
            self.model=LogisticRegression(C=1/(self.penalty*len(y)),max_iter=1500,random_state=self.seed).fit(a,y);return self
        if self.kind=='ridge':self.model=Ridge(alpha=self.penalty*len(y),solver='lsqr').fit(z,y-expit(offset));return self
        if self.kind=='forest':self.model=ExtraTreesClassifier(n_estimators=128,max_depth=5,min_samples_leaf=20,n_jobs=2,random_state=self.seed).fit(z,y);return self
        self.zero=False
        if self.kind.startswith('pairwise'):
            if pairs is None:pairs,w=sample_pairs(y,offset,folds,self.seed,top_weight=top_weight)
            else:
                pairs=np.asarray(pairs,dtype=int).reshape(-1,2)
                # Only compare scores from the same teacher cross-fit model.
                pairs=pairs[folds[pairs[:,0]]==folds[pairs[:,1]]] if len(pairs) else pairs;w=np.ones(len(pairs))
            self.audit.update(pairs=len(pairs),molecules=len(np.unique(pairs)),positive_coverage=len(np.unique(pairs[:,0])) if len(pairs) else 0,
                              intercept='fixed zero',pair_weights='positive-normalized; same OOF teacher model per pair')
            if len(pairs)<3:self.zero=True;self.audit['fallback']='insufficient discordant within-fold pairs';return self
            use=np.bincount(pairs[:,0],weights=w,minlength=len(y));w=w/np.maximum(use[pairs[:,0]],1e-12)
            if groups is not None:
                unique_positive=np.unique(pairs[:,0]);_,idx,count=np.unique(np.asarray(groups)[unique_positive],return_inverse=True,return_counts=True)
                group_count=dict(zip(unique_positive,count[idx]));w/=np.array([group_count[i] for i in pairs[:,0]])
            w=w/w.sum();self.audit['effective_pair_weight_max']=float(w.max())
            design=z[pairs[:,0]]-z[pairs[:,1]];base=offset[pairs[:,0]]-offset[pairs[:,1]]
            def objective(beta):
                d=base+np.asarray(design@beta).ravel();error=-w*expit(-d)
                return float(np.dot(w,np.logaddexp(0,-d))+.5*self.penalty*np.dot(beta,beta)),np.asarray(design.T@error).ravel()+self.penalty*beta
            start=np.zeros(z.shape[1]);self.intercept=False
        else:
            # Signed residuals are never classification labels.
            self.intercept=True;penalties=np.ones(z.shape[1]+1)*self.penalty
            if self.shared and self.outside_supported:penalties[1+z.shape[1]//3:]*=100.
            def objective(beta):
                logits=offset+beta[0]+np.asarray(z@beta[1:]).ravel();error=expit(logits)-y
                return float(np.mean(np.logaddexp(0,logits)-y*logits)+.5*np.dot(penalties,beta**2)),np.r_[error.mean(),np.asarray(z.T@error).ravel()/len(y)]+penalties*beta
            start=np.zeros(z.shape[1]+1)
        result=minimize(objective,start,jac=True,method='L-BFGS-B',options=dict(maxiter=1500,ftol=1e-10))
        if not result.success:raise RuntimeError('Readout failed: '+str(result.message))
        self.coef=result.x;self.audit['iterations']=int(result.nit);return self
    def score(self,X,offset,motif,scale=1.):
        offset=np.asarray(offset)
        if scale==0:return offset.copy()
        z=self.design(X,motif)
        if self.kind in ['stacking','recalibration','standalone_lr']:
            a=offset[:,None] if self.kind=='recalibration' else (sparse.hstack([offset[:,None],z],format='csr') if self.kind=='stacking' else z)
            return self.model.decision_function(a)
        if self.kind=='forest':return np.log(np.clip(self.model.predict_proba(z)[:,1],1e-7,1-1e-7)/np.clip(1-self.model.predict_proba(z)[:,1],1e-7,1-1e-7))
        if self.kind=='ridge':
            p=np.clip(expit(offset)+scale*self.model.predict(z),1e-7,1-1e-7);return np.log(p/(1-p))
        if self.zero:return offset.copy()
        correction=self.coef[0]+np.asarray(z@self.coef[1:]).ravel() if self.intercept else np.asarray(z@self.coef).ravel()
        return offset+scale*correction


class SmallGate:
    def __init__(self,constant=False,penalty=10.):self.constant,self.penalty=constant,penalty
    def fit(self,support,correction,offset,y):
        support=np.asarray(support,float);self.mean=support.mean(0);self.std=np.maximum(support.std(0),1e-8)
        design=np.ones((len(y),1)) if self.constant else np.column_stack([np.ones(len(y)),(support-self.mean)/self.std])
        # Inputs must be OOF outputs of the entire branch; caller persists lineage.
        def loss(beta):
            gate=expit(design@beta);s=offset+gate*correction;error=expit(s)-y
            return np.mean(np.logaddexp(0,s)-y*s)+.5*self.penalty*np.dot(beta,beta),design.T@(error*correction*gate*(1-gate))/len(y)+self.penalty*beta
        result=minimize(loss,np.zeros(design.shape[1]),jac=True,method='L-BFGS-B')
        if not result.success:raise RuntimeError('Gate fit failed')
        self.coef=result.x;return self
    def transform(self,support):
        z=np.ones((len(support),1)) if self.constant else np.column_stack([np.ones(len(support)),(support-self.mean)/self.std])
        return expit(z@self.coef)


class ScoreFusion:
    def fit(self,corrections_oof,offset,y,penalty=10.):
        x=np.asarray(corrections_oof,float)
        def loss(w):
            logits=offset+x@w;error=expit(logits)-y
            return np.mean(np.logaddexp(0,logits)-y*logits)+.5*penalty*np.dot(w,w),x.T@error/len(y)+penalty*w
        result=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',bounds=[(0,1)]*x.shape[1])
        if not result.success:raise RuntimeError('Fusion fit failed')
        self.weights=result.x;return self
