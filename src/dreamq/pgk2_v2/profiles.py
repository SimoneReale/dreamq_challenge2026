import numpy as np
from scipy import sparse
from .inputs import Vocabulary


def tversky(dot,qsize,rsize,alpha=1.,beta=1.):
    denominator=dot+alpha*(qsize[:,None]-dot)+beta*(rsize[None,:]-dot)
    return np.divide(dot,denominator,out=np.ones_like(dot,dtype=float),where=denominator>0)


class BinarySimilarity:
    """Query/reference orientation; unknown query bits contribute to union size."""
    def fit(self,raw):
        self.vocab=Vocabulary(log1p=False,max_features=10**9).fit(raw)
        self.reference=self.vocab.transform(raw,binary=True)
        self.rsize=np.array([len(row) for row in raw],float)
        return self
    def transform(self,raw,alpha=1.,beta=1.,block=128):
        q=self.vocab.transform(raw,binary=True);sizes=np.array([len(row) for row in raw],float)
        for start in range(0,len(raw),block):
            dots=(q[start:start+block]@self.reference.T).toarray()
            yield start,tversky(dots,sizes[start:start+block],self.rsize,alpha,beta)


class MinHashLandmarks:
    """Only equality of hashes at matching positions; never numerical hash distances."""
    def __init__(self,landmarks=64,seed=2055):self.budget,self.seed=landmarks,seed
    def fit(self,sketches):
        self.indices=np.sort(np.random.default_rng(self.seed).choice(len(sketches),min(self.budget,len(sketches)),replace=False))
        self.sketches=np.asarray(sketches)[self.indices].copy();return self
    def transform(self,sketches):
        rows=[]
        for start in range(0,len(sketches),64):rows.append((np.asarray(sketches)[start:start+64,None,:]==self.sketches[None,:,:]).mean(2))
        return np.concatenate(rows) if rows else np.empty((0,len(self.indices)))


class SimilarityProfiles:
    def __init__(self,views=('morgan2','atom_pair','torsion'),alpha=1.,beta=1.,negative_references=512,seed=2055):
        self.views,self.alpha,self.beta,self.negative_references,self.seed=views,alpha,beta,negative_references,seed
    def fit(self,banks,y,ids,groups):
        y=np.asarray(y);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
        rng=np.random.default_rng(self.seed)
        if len(neg)>self.negative_references:neg=np.sort(rng.choice(neg,self.negative_references,replace=False))
        self.indices=np.r_[pos,neg];self.positive=np.r_[np.ones(len(pos),bool),np.zeros(len(neg),bool)]
        self.reference_ids=np.asarray(ids)[self.indices];self.reference_groups=np.asarray(groups)[self.indices]
        self.models={name:BinarySimilarity().fit([banks[name][int(i)] for i in self.indices]) for name in self.views}
        self.names=[view+'_'+stat for view in self.views for stat in ['positive_max','positive_top3','negative_max','negative_top3','margin','all_top3','fraction_ge_03','positive_k_fraction']]
        self.audit=dict(reference_ids=self.reference_ids,reference_groups=self.reference_groups,positive_references=len(pos),negative_references=len(neg),
            similarity='binary presence Tversky; alpha weights query-only; beta reference-only; empty/empty=1',density='fraction of reference similarities >= .3')
        return self
    def transform(self,banks):
        output=[]
        for name in self.views:
            raw=banks[name];result=np.zeros((len(raw),8))
            for start,s in self.models[name].transform(raw,self.alpha,self.beta):
                p=s[:,self.positive];n=s[:,~self.positive]
                def stats(a):
                    if a.shape[1]==0:return np.zeros(len(a)),np.zeros(len(a))
                    return a.max(1),np.sort(a,axis=1)[:,-min(3,a.shape[1]):].mean(1)
                pmax,pmean=stats(p);nmax,nmean=stats(n);_,mean=stats(s)
                result[start:start+len(s)]=np.column_stack([pmax,pmean,nmax,nmean,pmax-nmax,mean,
                    (s>=.3).mean(1) if s.shape[1] else np.zeros(len(s)),np.full(len(s),min(3,p.shape[1])/3)])
            output.append(result)
        return np.concatenate(output,axis=1)
