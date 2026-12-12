"""Calibrated molecular kernel branches and conservative probability fusion."""
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from dreamq.cross_validation import make_splits
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.night_branches_features import inputs as chemical_inputs
from marco.inputs import input_banks
from dreamq.pgk2_v2.engine import folded_ap

VIEWS=['atom_pair','masked_atom_pair','feature_morgan','torsion','erg','pharm2d']
ALPHAS=[10.,100.]
RECIPES={f'{view}_p{int(weight*100)}':dict(views=[view],weight=weight)
         for view in VIEWS for weight in [.15,.3,.5]}
RECIPES.update({f'multiview_p{int(w*100)}':dict(views=VIEWS,weight=w) for w in [.15,.3,.5]})
RECIPES.update(diverse_p30=dict(views=['masked_atom_pair','torsion','erg'],weight=.3),
               c10_p15=dict(views=['c10'],weight=.15),c10_p30=dict(views=['c10'],weight=.3),
               combined_p30=dict(views=VIEWS+['c10'],weight=.3),
               multiview_logit25=dict(views=VIEWS,weight=.25,mode='logit'))


def generalized_tanimoto(query,reference,batch=256):
    """Dot-product Tanimoto for nonnegative binary or count-like coordinates."""
    query=sparse.csr_matrix(query,dtype=np.float32);reference=sparse.csr_matrix(reference,dtype=np.float32)
    if query.shape[1]!=reference.shape[1]:raise ValueError('Kernel dimensions differ')
    if np.any(query.data<0) or np.any(reference.data<0):raise ValueError('Nonnegative molecular coordinates required')
    norm=np.asarray(reference.multiply(reference).sum(1)).ravel();out=np.empty((query.shape[0],reference.shape[0]),np.float32)
    for start in range(0,query.shape[0],batch):
        q=query[start:start+batch];dot=(q@reference.T).toarray();den=np.asarray(q.multiply(q).sum(1))+norm[None,:]-dot
        out[start:start+q.shape[0]]=np.divide(dot,den,out=np.ones_like(dot),where=den>1e-12)
    return np.clip(out,0,1)


class LandmarkRidge:
    """Training-only supervised landmarks, Nystrom whitening and balanced ridge."""
    def fit(self,gram,rows,y,identities,seed):
        rows=np.asarray(rows,int);y=np.asarray(y,int)
        if y.shape!=(len(rows),) or set(np.unique(y))!={0,1}:raise ValueError('Both training classes required')
        rng=np.random.default_rng(seed);positive=rows[y==1];negative=rows[y==0]
        def unique_order(ids):
            seen=set();result=[]
            for i in ids:
                if identities[i] not in seen:seen.add(identities[i]);result.append(int(i))
            return result
        positive=np.asarray(unique_order(positive),int)
        if len(positive)>48:positive=np.sort(rng.choice(positive,48,replace=False))
        closeness=np.asarray(gram[np.ix_(negative,positive)]).max(1)
        hard=unique_order(negative[np.argsort(-closeness,kind='stable')])[:48]
        rest=unique_order(rng.permutation(negative));random=[i for i in rest if i not in set(hard)][:80]
        self.landmarks=np.asarray(positive.tolist()+hard+random,int)
        block=np.asarray(gram[np.ix_(self.landmarks,self.landmarks)],float);block=(block+block.T)/2
        eigen,vectors=np.linalg.eigh(block);keep=eigen>1e-7
        if not keep.any():raise ValueError('Empty Nystrom rank')
        self.whitening=vectors[:,keep]/np.sqrt(eigen[keep])[None,:]
        x=self.transform(gram[np.ix_(rows,self.landmarks)])
        weight=np.where(y==1,len(y)/(2*y.sum()),len(y)/(2*(len(y)-y.sum())))
        self.mean=np.average(x,axis=0,weights=weight);target=2*y-1;self.target_mean=float(np.average(target,weights=weight))
        z=x-self.mean;centered=target-self.target_mean;normal=z.T@(weight[:,None]*z);right=z.T@(weight*centered)
        self.coef=np.asarray([solve(normal+alpha*np.eye(normal.shape[0]),right,assume_a='pos') for alpha in ALPHAS])
        self.audit=dict(training_rows=rows.tolist(),positive_landmarks=len(positive),hard_negative_landmarks=len(hard),
                        random_negative_landmarks=len(random),rank=int(keep.sum()),alphas=ALPHAS,
                        weighting='training class-balanced squared loss; no motif or validation weights')
        return self
    def transform(self,kernel):return np.asarray(kernel,float)@self.whitening
    def margins(self,kernel):return (self.transform(kernel)-self.mean)@self.coef.T+self.target_mean


class CalibratedKernel:
    def fit(self,gram,rows,labels,groups,identities,seed):
        rows=np.asarray(rows,int);y=np.asarray(labels)[rows];splits,info=make_splits(y,np.asarray(groups)[rows],3,seed)
        oof=np.full((len(rows),len(ALPHAS)),np.nan);self.audit=[]
        for i,(t,v) in enumerate(splits):
            model=LandmarkRidge().fit(gram,rows[t],y[t],identities,seed+13*(i+1))
            oof[v]=model.margins(gram[np.ix_(rows[v],model.landmarks)])
            self.audit.append(dict(train=rows[t].tolist(),valid=rows[v].tolist(),landmarks=model.landmarks.tolist()))
        if not np.isfinite(oof).all():raise ValueError('Incomplete kernel calibration OOF')
        self.calibrators=[LogisticRegression(C=1000,solver='lbfgs').fit(oof[:,i,None],y) for i in range(len(ALPHAS))]
        self.model=LandmarkRidge().fit(gram,rows,y,identities,seed);self.split_info=info;self.rows=rows
        return self
    def probability_kernel(self,kernel):
        margins=self.model.margins(kernel)
        return np.mean([cal.predict_proba(margins[:,i,None])[:,1] for i,cal in enumerate(self.calibrators)],axis=0)
    def probability(self,query):return self.probability_kernel(generalized_tanimoto(query,self.reference))


def fuse(base,probabilities,recipe):
    spec=RECIPES[recipe];p=np.mean([probabilities[k] for k in spec['views']],axis=0);w=spec['weight']
    if spec.get('mode')=='logit':return (1-w)*np.asarray(base)+w*clipped_logit(p)
    return clipped_logit((1-w)*expit(base)+w*p)


def combine_scores(base,probabilities,recipes):
    if not recipes:return np.asarray(base).copy()
    # Average the probabilities of individually fixed recipes; quantum baseline weight remains >= .5.
    return clipped_logit(np.mean([expit(fuse(base,probabilities,name)) for name in recipes],axis=0))


class RescueMember:
    def __init__(self,base,branches,teacher,recipes,seed):self.base,self.branches,self.teacher,self.recipes,self.seed=base,branches,teacher,list(recipes),seed
    def score_arrays(self,fp,pharma,ap,chemical,ablate=False):
        baseline=self.base.score(fp,pharma,ap,ablate);prob={}
        for name,model in self.branches.items():prob[name]=model.probability(pharma if name=='pharm2d' else chemical[name])
        if self.teacher is not None:prob['c10']=expit(self.teacher.score(dict(morgan2=fp)))
        return combine_scores(baseline,prob,self.recipes)


class RescueEnsemble:
    def __init__(self,members,variant='kernel_rescue'):self.members,self.variant=members,variant
    def score(self,frame,config,ablate_quantum=False):
        fp,banks,_=input_banks(frame,config);chemical,_=chemical_inputs(frame,config['cache_dir']);ap=folded_ap(frame)
        return np.mean([m.score_arrays(fp,banks['pharm2d'],ap,chemical,ablate_quantum) for m in self.members],axis=0)
