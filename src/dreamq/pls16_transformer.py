"""Reloadable fold-local PLS16/QFE molecular features."""
import numpy as np
from marco.inputs import InputSelector
from marco.main import QuantumFeatureExtractor
from marco.preprocessing import reduced_scores, make_preprocessor, fit_preprocessor

class PLS16Transformer:
    def __init__(self,quantum,settings,seed):
        self.quantum,self.settings,self.seed=quantum,settings,seed
    def fit(self,X,y,residual):
        self.selector=InputSelector(X.shape[1]).fit(X)
        X=self.selector.transform(X)
        if self.quantum:
            self.transformer=QuantumFeatureExtractor(seed=self.seed,observables='z_zz',
                reduction='pls_residual',components=16,device=self.settings['quantum_device'],
                alignment_sampling=self.settings['alignment_sampling'],block_size=self.settings['quantum_block_size'],
                alignment_scales=self.settings['alignment_scales'],alignment_samples=self.settings['alignment_samples'],
                alignment_penalty=self.settings['alignment_penalty'],max_dense_mb=self.settings['max_dense_mb']).fit(X,y=y,residuals=residual)
        else:
            self.transformer=make_preprocessor('pls_residual',16,self.seed,self.settings['max_dense_mb'])
            fit_preprocessor(self.transformer,X,'pls_residual',y,residual)
        return self
    def transform(self,X):
        X=self.selector.transform(X)
        if self.quantum:
            return np.column_stack([reduced_scores(self.transformer.preprocessor_,X),self.transformer.transform(X)])
        return reduced_scores(self.transformer,X)

