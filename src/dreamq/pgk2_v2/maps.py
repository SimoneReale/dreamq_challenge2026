import time
import numpy as np
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_approximation import RBFSampler
import torch

from dreamq.residual_quantum_kernel.quantum_feature_map import QuantumFeatureMap
from dreamq.utils import digest


class LeadingColumns:
    """Deterministic unsupervised fallback for constant data/targets."""
    def __init__(self,width):self.width=width
    def transform(self,X):return np.asarray(X)[:,:self.width]


class FeatureTransform:
    def __init__(self,spec,seed=2055,device='cpu'):self.spec,self.seed,self.device=dict(spec),seed,device
    def fit(self,X,y,teacher_oof):
        self.audit={'input_dimensions':X.shape[1],'requested_components':self.spec.get('components'),
                    'map':self.spec.get('map','linear'),'seed':self.seed,'device':self.device,'precision':'float64/complex128'}
        self.imputer=None;self.svd=None;self.reducer=None
        if not sparse.issparse(X):
            X=np.where(np.isfinite(X),X,np.nan)
            self.imputer=SimpleImputer(strategy='median',keep_empty_features=True).fit(X);X=self.imputer.transform(X)
        self.input_scaler=StandardScaler(with_mean=not sparse.issparse(X)).fit(X)
        X=self.input_scaler.transform(X)
        reduction=self.spec.get('reduction','none');components=int(self.spec.get('components',8))
        if reduction!='none':
            if sparse.issparse(X) or X.shape[1]>256:
                n=max(1,min(64,X.shape[0]-1,X.shape[1]-1))
                self.svd=TruncatedSVD(n_components=n,n_iter=3,random_state=self.seed).fit(X);X=self.svd.transform(X)
                self.audit['sparse_pre_reduction']=n
            width=max(1,min(components,X.shape[1],X.shape[0]-1))
            rank=int(np.linalg.matrix_rank(X-X.mean(axis=0)))
            width=max(1,min(width,rank));self.audit['centered_training_rank']=rank
            if reduction in ['pls_y','pls_residual']:
                target=np.asarray(y) if reduction=='pls_y' else np.asarray(y)-np.asarray(teacher_oof)
                if rank==0 or np.std(target)<1e-12:
                    self.reducer=LeadingColumns(width);self.audit['reduction_fallback']='constant target/data; deterministic unsupervised leading columns'
                else:self.reducer=PLSRegression(n_components=width,max_iter=500,scale=True).fit(X,target)
            elif reduction=='svd':self.reducer=TruncatedSVD(n_components=min(width,max(1,X.shape[1]-1)),random_state=self.seed).fit(X)
            else:raise ValueError(reduction)
            X=self.reducer.transform(X);self.audit['actual_components']=X.shape[1]
        kind=self.spec.get('map','linear');self.kind=kind
        if kind!='linear':
            if sparse.issparse(X):
                if X.shape[1]>256:raise ValueError('Nonlinear map requires explicit sparse reduction')
                X=X.toarray()
            self.output_scaler=StandardScaler().fit(X);X=self.output_scaler.transform(X)
            if kind=='rff':self.rff=RBFSampler(gamma=1/max(1,X.shape[1]),n_components=self.spec.get('output',32),random_state=self.seed).fit(X)
            if kind.startswith('qfe'):
                self.bounds=np.maximum(np.quantile(np.abs(X),.99,axis=0),1e-8)
                angles=np.pi*np.clip(X/self.bounds,-1,1)
                qubits=int(self.spec.get('qubits',X.shape[1]));layers=int(self.spec.get('layers',1))
                self.quantum=QuantumFeatureMap(X.shape[1],qubits,layers,seed=self.seed,device=self.device)
                if kind=='qfe_fixed':
                    with torch.no_grad():self.quantum.a.fill_(.4);self.quantum.b.fill_(.2);self.quantum.mix.fill_(.3)
                if self.spec.get('entanglement',True) is False:
                    with torch.no_grad():self.quantum.b.zero_()
                steps=int(self.spec.get('opt_steps',0))
                self.audit['optimization_steps']=steps
                if steps:
                    idx=np.sort(np.random.default_rng(self.seed).choice(len(X),min(64,len(X)),replace=False))
                    z=torch.as_tensor(angles[idx],dtype=torch.float64,device=self.device)
                    r=torch.as_tensor((np.asarray(y)-teacher_oof)[idx],dtype=torch.float64,device=self.device)
                    target=r[:,None]*r[None,:];target=target-target.mean(0)-target.mean(1)[:,None]+target.mean()
                    original=[p.detach().clone() for p in self.quantum.parameters()]
                    optimizer=torch.optim.Adam(self.quantum.parameters(),lr=.01)
                    for _ in range(steps):
                        optimizer.zero_grad();f=self.quantum(z);f=f-f.mean(0);kernel=f@f.T
                        alignment=(kernel*target).sum()/(kernel.square().sum().sqrt()*target.square().sum().sqrt()).clamp_min(1e-12)
                        loss=-alignment+.1*sum((p-a).square().sum() for p,a in zip(self.quantum.parameters(),original))
                        loss.backward();optimizer.step()
                self.quantum.requires_grad_(False)
                self.audit.update(qubits=qubits,layers=layers,encoding='feature j reuploads on wire j modulo qubits',
                    gates='data RZ and RZZ then RX/RY mixing; explicit frozen seeded parameters',
                    observables='X,Y,Z per wire and ring ZZ; same observables for no-entanglement control',
                    circuit_hash=digest({k:v.detach().cpu().numpy().tolist() for k,v in self.quantum.state_dict().items()}))
        self.audit['output_dimensions']=self._map(X,already_scaled=True).shape[1]
        return self
    def _map(self,X,already_scaled=False):
        if self.kind=='linear':return X
        if self.kind=='rff':return self.rff.transform(X)
        if self.kind=='trig':return np.column_stack([np.sin(X),np.cos(X),np.sin(2*X),np.cos(2*X)])
        if self.kind=='poly':return np.column_stack([X,X*X,X*np.roll(X,1,axis=1),X*np.roll(X,2,axis=1)])
        if self.kind.startswith('qfe'):
            self.last_clip_rate=float((np.abs(X)>self.bounds).mean()) if len(X) else 0.
            angles=np.pi*np.clip(X/self.bounds,-1,1)
            if not len(X):return np.empty((0,3*self.quantum.qubits+len(self.quantum.edges)))
            with torch.no_grad():return self.quantum.project(torch.as_tensor(angles,dtype=torch.float64,device=self.device),block_size=64).cpu().numpy()
        raise ValueError(self.kind)
    def transform(self,X):
        if self.imputer is not None:X=self.imputer.transform(np.where(np.isfinite(X),X,np.nan))
        X=self.input_scaler.transform(X)
        if self.svd is not None:X=self.svd.transform(X)
        if self.reducer is not None:X=self.reducer.transform(X)
        if self.kind!='linear':
            if sparse.issparse(X):X=X.toarray()
            X=self.output_scaler.transform(X)
        return self._map(X)


def benchmark(device='cuda:0'):
    values=np.random.default_rng(42).normal(size=(64,8));result={};outputs={}
    for target in ['cpu',device]:
        if target.startswith('cuda') and not torch.cuda.is_available():continue
        model=QuantumFeatureMap(8,8,1,seed=42,device=target).requires_grad_(False)
        z=torch.as_tensor(values,dtype=torch.float64,device=target)
        with torch.no_grad():model.project(z)
        if target.startswith('cuda'):torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.no_grad():outputs[target]=model.project(z).cpu().numpy()
        if target.startswith('cuda'):torch.cuda.synchronize()
        result[target]=dict(seconds=time.perf_counter()-start,batch=64,qubits=8,layers=1)
    if len(outputs)==2:result['cpu_gpu_max_error']=float(np.max(np.abs(outputs['cpu']-outputs[device])))
    return result
