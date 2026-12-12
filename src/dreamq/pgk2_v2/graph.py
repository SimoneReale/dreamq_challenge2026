import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from sklearn.random_projection import SparseRandomProjection
from .inputs import Vocabulary


def build_knn(raw,k=12,candidates=64,seed=2055):
    vocab=Vocabulary(False,max_features=10**9).fit(raw);matrix=vocab.transform(raw,binary=True)
    norms=np.array([len(r) for r in raw],float)
    projection=SparseRandomProjection(n_components=min(16,max(2,matrix.shape[1])),dense_output=True,random_state=seed).fit(matrix)
    coordinates=projection.transform(matrix);index=cKDTree(coordinates)
    rows=[];cols=[];weights=[]
    for start in range(0,len(raw),128):
        candidate_indices=index.query(coordinates[start:start+128],k=min(candidates+1,len(raw)),eps=.2,workers=1)[1]
        if candidate_indices.ndim==1:candidate_indices=candidate_indices[:,None]
        for offset,selected in enumerate(candidate_indices):
            i=start+offset;selected=np.asarray(selected);selected=selected[selected!=i]
            dots=(matrix[i]@matrix[selected].T).toarray().ravel();denom=norms[i]+norms[selected]-dots
            score=np.divide(dots,denom,out=np.ones_like(dots),where=denom>0)
            best=np.argsort(-score,kind='stable')[:k]
            for j in best:
                if score[j]>0:rows.append(i);cols.append(int(selected[j]));weights.append(float(score[j]))
    graph=sparse.csr_matrix((weights,(rows,cols)),shape=(len(raw),len(raw)))
    graph=(graph+graph.T)*.5
    degree=np.asarray(graph.sum(1)).ravel();transition=sparse.diags(1/np.maximum(degree,1e-12))@graph
    recall=[]
    for i in np.random.default_rng(seed).choice(len(raw),min(16,len(raw)),replace=False):
        dot=(matrix[i]@matrix.T).toarray().ravel();denom=norms[i]+norms-dot
        score=np.divide(dot,denom,out=np.ones_like(dot),where=denom>0);score[i]=-1
        exact=set(np.argsort(-score,kind='stable')[:k]);approx=set(graph.getrow(i).indices)
        recall.append(len(exact&approx)/max(1,len(exact)))
    diagnostics=dict(nodes=len(raw),edges=graph.nnz,isolated=int((degree==0).sum()),components=int(connected_components(graph)[0]),
        maximum_degree=float(degree.max(initial=0)),mean_candidate_topk_recall=float(np.mean(recall)),
        similarity='exact binary Tanimoto reranking of random-projection cKDTree candidates; no Euclidean substitution')
    return transition.tocsr(),vocab,matrix,norms,diagnostics


def propagate(transition,labels,seed_mask,restart=.2,tolerance=1e-9,iterations=200):
    labels=np.asarray(labels);seed_mask=np.asarray(seed_mask,bool)
    seed=np.zeros((len(labels),2))
    for channel,value in enumerate([1,0]):
        selected=seed_mask&(labels==value)
        if selected.any():seed[selected,channel]=1/selected.sum()
    current=seed.copy();converged=False
    for step in range(iterations):
        updated=restart*seed+(1-restart)*(transition@current)
        if np.max(np.abs(updated-current))<tolerance:current=updated;converged=True;break
        current=updated
    return current,dict(iterations=step+1,converged=converged,positive_seeds=int((seed_mask&(labels==1)).sum()),negative_seeds=int((seed_mask&(labels==0)).sum()))


class GraphFeatures:
    def __init__(self,views=('morgan2','atom_pair'),seed=2055,k=12,transductive=False,candidates=64,restart=.2,tolerance=1e-9,iterations=200,view_weights=None):
        self.views,self.seed,self.k,self.transductive=views,seed,k,transductive
        self.candidates,self.restart,self.tolerance,self.iterations=candidates,restart,tolerance,iterations
        self.view_weights=view_weights or {v:1. for v in views}
    def fit(self,banks,labels,ids,structure_ids,seed_mask):
        self.structures=set(structure_ids);self.models={};self.names=[];self.audit={}
        for name in self.views:
            transition,vocab,matrix,norms,info=build_knn(banks[name],k=self.k,candidates=self.candidates,seed=self.seed)
            values,state=propagate(transition,labels,seed_mask,self.restart,self.tolerance,self.iterations)
            self.models[name]=(vocab,matrix,norms,values)
            self.audit[name]=dict(**info,**state,seed_ids=np.asarray(ids)[seed_mask].tolist())
            self.names += [name+'_'+f for f in ['positive_channel','negative_channel','difference','support']]
        return self
    def transform(self,banks,structure_ids):
        if not self.transductive and self.structures.intersection(structure_ids):
            raise ValueError('Inductive query already present in graph; exclude duplicate structures before fitting')
        outputs=[]
        for name in self.views:
            vocab,matrix,norms,values=self.models[name];raw=banks[name];q=vocab.transform(raw,binary=True);features=[]
            for start in range(0,len(raw),128):
                dots=(q[start:start+128]@matrix.T).toarray();sizes=np.array([len(r) for r in raw[start:start+128]])
                denom=sizes[:,None]+norms[None,:]-dots
                sim=np.divide(dots,denom,out=np.ones_like(dots),where=denom>0)
                for row in sim:
                    idx=np.argsort(-row,kind='stable')[:self.k];w=row[idx];total=w.sum()
                    channels=w@values[idx]/max(total,1e-12)
                    features.append([channels[0],channels[1],channels[0]-channels[1],float(w.mean())])
            outputs.append(np.asarray(features).reshape(-1,4)*self.view_weights[name])
        return np.concatenate(outputs,axis=1)
