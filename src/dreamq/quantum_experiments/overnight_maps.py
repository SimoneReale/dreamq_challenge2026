"""Weak, projected and residual-aligned amplitude maps with matched controls."""
import numpy as np
import torch
from scipy.linalg import solve_triangular

from .encoding_v3 import AmplitudeStates


def pauli_features(states, qubits):
    basis = np.arange(states.shape[1])
    result = []
    for bit in range(qubits):
        signs = 1.-2*((basis >> bit) & 1)
        flipped = states[:, basis ^ (1 << bit)]
        cross = states.conj()*flipped
        result.extend([cross.sum(1).real, (-1j*cross*signs).sum(1).real,
                       (abs(states)**2*signs).sum(1)])
    return np.stack(result, axis=1)


class ResidualAlignedMap:
    """Fit q bounded parameters using training-only cross-fitted residuals.

    ZZ, local and classical block-metric controls have identical parameter count,
    alignment subset, optimizer, steps and shrinkage. The zero map is eligible.
    """
    def __init__(self, kind, seed, options):
        self.kind, self.seed, self.options = kind, seed, options

    def fit(self, values, indices, residuals):
        self.base = AmplitudeStates('amplitude', self.seed, self.options['max_qubits']).fit(values)
        q = self.base.qubits
        self.groups = np.arange(values.shape[1]) % q
        self.weights = np.zeros(q)
        x = torch.as_tensor(values[indices], dtype=torch.float64)
        r = torch.as_tensor(np.asarray(residuals)[indices], dtype=torch.float64)
        r = r-r.mean()
        target = r[:,None]*r[None,:]
        amp = torch.as_tensor(self.base.transform(values[indices]), dtype=torch.complex128)
        theta = torch.as_tensor(np.pi*np.tanh(values[indices]@self.base.weights/3),dtype=torch.float64)
        signs = torch.as_tensor(self.base.signs,dtype=torch.float64)
        basis = theta[:,:,None]*signs[None,:,:]
        if self.kind == 'zz':
            basis = torch.stack([.2*theta[:,i,None]*theta[:,j,None]*signs[i]*signs[j]
                                 for i,j in self.base.edges],dim=1)
        # Ring has q edges for q>=3, as used by this protocol.
        if basis.shape[1] != q:
            raise ValueError('Aligned maps require at least three qubits')
        parameter = torch.zeros(q,dtype=torch.float64,requires_grad=True)
        optimizer = torch.optim.Adam([parameter],lr=self.options['learning_rate'])
        bound = self.options['parameter_bound']

        def state(weights):
            if self.kind == 'metric':
                scaled = x*torch.exp(weights[torch.as_tensor(self.groups)])
                augmented = torch.cat([scaled,torch.full((len(x),1),self.base.anchor,dtype=x.dtype)],dim=1)
                return augmented/torch.linalg.vector_norm(augmented,dim=1,keepdim=True)
            # A weak local phase is shared by the local/ZZ learning controls.
            phase = .1*theta@signs+torch.einsum('nqd,q->nd',basis,weights)
            return amp*torch.exp(-1j*phase)

        def objective(weights):
            psi = state(weights)
            kernel = abs(psi.conj()@psi.T)**2
            centered = kernel-kernel.mean(0,keepdim=True)-kernel.mean(1,keepdim=True)+kernel.mean()
            alignment = (centered*target).sum()/(torch.linalg.vector_norm(centered)*torch.linalg.vector_norm(target)+1e-12)
            loss = -alignment+self.options['shrinkage']*weights.square().mean()
            return loss, alignment

        best_weights = np.zeros(q)
        with torch.no_grad():
            best_loss, initial = objective(torch.zeros(q,dtype=torch.float64))
            best_loss = float(best_loss);initial_loss=best_loss;initial = float(initial)
        history = []
        for _ in range(self.options['steps']):
            optimizer.zero_grad()
            weights = bound*torch.tanh(parameter)
            loss,_ = objective(weights)
            loss.backward();optimizer.step()
            with torch.no_grad():
                weights = bound*torch.tanh(parameter)
                value, alignment = objective(weights)
                if torch.isfinite(value) and float(value) < best_loss-1e-12:
                    best_loss = float(value);best_weights = weights.numpy().copy()
                history.append({'loss':float(value),'alignment':float(alignment)})
        self.weights = best_weights
        self.audit = {'kind':self.kind,'parameters':q,'initial_alignment':initial,'history':history,
                      'initial_loss':initial_loss,'best_loss':best_loss,
                      'weights':self.weights,'alignment_indices':indices,'target':'training_teacher_OOF_residuals'}
        return self

    def transform(self, values):
        if self.kind == 'metric':
            scaled = values*np.exp(self.weights[self.groups])
            state = np.zeros((len(values),2**self.base.qubits),dtype=complex)
            state[:,:values.shape[1]] = scaled;state[:,values.shape[1]] = self.base.anchor
            return state/np.linalg.norm(state,axis=1)[:,None]
        state = self.base.transform(values)
        theta = np.pi*np.tanh(values@self.base.weights/3)
        phase = .1*theta@self.base.signs
        if self.kind == 'local':
            phase += (theta*self.weights)@self.base.signs
        else:
            for weight,(i,j) in zip(self.weights,self.base.edges):
                phase += .2*weight*(theta[:,i]*theta[:,j])[:,None]*self.base.signs[i]*self.base.signs[j]
        return state*np.exp(-1j*phase)


class OvernightKernel:
    def __init__(self, specification, settings, seed, indices, residuals=None, trained_map=None):
        self.specification, self.settings, self.seed = specification, settings, seed
        self.indices, self.residuals = indices, residuals
        self.trained_map = trained_map

    def fit_transform(self, values):
        spec = self.specification; options = self.settings['overnight_v4']
        self.map = None
        if spec['kind'] == 'learned':
            self.map = self.trained_map or ResidualAlignedMap(spec['family'],self.seed,options).fit(values,self.indices,self.residuals)
        elif spec['kind'] not in ('rbf','laplacian'):
            family = 'amplitude' if spec['family']=='amplitude' else spec['family']
            self.map = AmplitudeStates(family,self.seed,options['max_qubits'],spec.get('strength',0.)).fit(values)
        self.anchor = max(float(np.sqrt(np.mean(np.sum(values**2,axis=1)))),1e-8)
        self.raw_landmarks = values[self.indices].copy()
        self.landmarks = self.encode(self.raw_landmarks)
        self.gamma = 1.
        if spec['kind'] in ('rbf','laplacian') or spec.get('projected'):
            reference = self.encode(values[np.random.default_rng(self.seed).choice(len(values),min(len(values),256),replace=False)])
            distances = self.distance(reference,reference)
            positive = distances[np.triu_indices(len(reference),1)]
            positive = positive[positive>1e-12]
            median = float(np.median(positive)) if len(positive) else 1.
            self.gamma = spec.get('bandwidth',1.)/median
        gram = self.kernel(self.raw_landmarks,self.landmarks)
        self.cholesky = np.linalg.cholesky((gram+gram.T)/2+1e-6*np.eye(len(gram)))
        off = gram[~np.eye(len(gram),dtype=bool)]
        self.diagnostics = {**spec,'landmarks':len(gram),'gamma':self.gamma,
            'qubits':None if self.map is None else getattr(self.map,'qubits',self.map.base.qubits if hasattr(self.map,'base') else None),
            'effective_rank':float(np.trace(gram)**2/np.sum(gram**2)),
            'mean_off_diagonal':float(off.mean()),'std_off_diagonal':float(off.std()),
            'learned_weights':self.map.weights.tolist() if isinstance(self.map,ResidualAlignedMap) else None}
        self.residuals = None  # The deployed encoder does not need labels or residual targets.
        return self.transform(values)

    def encode(self, values):
        encoded = values if self.map is None else self.map.transform(values)
        if self.specification.get('projected'):
            q = self.map.base.qubits if isinstance(self.map,ResidualAlignedMap) else self.map.qubits
            encoded = pauli_features(encoded,q)
        return encoded

    def distance(self, a, b):
        if self.specification['kind']=='laplacian':
            from scipy.spatial.distance import cdist
            return cdist(a,b,metric='cityblock')
        return np.maximum(np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]-2*a@b.T,0)

    def kernel(self, raw, encoded=None):
        encoded = self.encode(raw) if encoded is None else encoded
        spec = self.specification
        if self.map is None or spec.get('projected'):
            kernel = np.exp(-self.gamma*self.distance(encoded,self.landmarks))
        else:
            kernel = abs(encoded.conj()@self.landmarks.T)**2
        mixture = spec.get('mixture',1.)
        if mixture < 1.:
            a2 = self.anchor**2
            denominator = np.sqrt((np.sum(raw**2,axis=1)+a2)[:,None]*(np.sum(self.raw_landmarks**2,axis=1)+a2)[None,:])
            amplitude = ((raw@self.raw_landmarks.T+a2)/denominator)**2
            kernel = (1-mixture)*amplitude+mixture*kernel
        return kernel

    def transform(self, values):
        blocks=[]
        for start in range(0,len(values),self.settings['overnight_v4']['block_size']):
            block=values[start:start+self.settings['overnight_v4']['block_size']]
            blocks.append(solve_triangular(self.cholesky,self.kernel(block).T,lower=True).T)
        return np.concatenate(blocks) if blocks else np.empty((0,len(self.indices)))
