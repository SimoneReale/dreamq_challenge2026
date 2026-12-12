"""Sparse molecular branches with fully cross-fitted QFE12 offsets.

No changes to the existing teacher, PLS, or QFE implementation are required.
"""
from pathlib import Path
import json
import logging

import joblib
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler, normalize

from dreamq.utils import digest, file_digest
from dreamq.residual_quantum_kernel.checkpoints import atomic_json, completed, mark_complete
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from marco.experiments import _dump, _arrays
from marco.focused import Study, Node

LOG = logging.getLogger(__name__)


def molecular_branch_inputs(frame, settings, cache_dir):
    """Fixed dimension, activity-free counts and deterministic row transforms."""
    result = {}
    for kind in settings['kinds']:
        specification = dict(kind=kind, bits=settings['bits'], chirality=settings['include_chirality'],
            rdkit=rdBase.rdkitVersion, source=file_digest(__file__),
            smiles=frame.canonical_smiles.tolist(), normalization='log1p_then_l2')
        root = Path(cache_dir)/'residual_branches'/digest(specification)
        root.mkdir(parents=True, exist_ok=True)
        if not completed(root):
            if kind == 'atom_pair':
                generator = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=settings['bits'],
                    includeChirality=settings['include_chirality'], use2D=True)
            elif kind == 'morgan3':
                generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=settings['bits'],
                    includeChirality=settings['include_chirality'])
            else:
                raise ValueError(f'Unsupported molecular branch: {kind}')
            indices, values, indptr = [], [], [0]
            for smiles in frame.canonical_smiles:
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None:
                    raise ValueError('Invalid SMILES in branch inputs')
                counts = generator.GetCountFingerprint(molecule).GetNonzeroElements()
                for index, value in sorted(counts.items()):
                    indices.append(index); values.append(np.log1p(value))
                indptr.append(len(values))
            matrix = sparse.csr_matrix((values, indices, indptr), shape=(len(frame), settings['bits']), dtype=np.float64)
            matrix = normalize(matrix, norm='l2', copy=False).tocsr()
            sparse.save_npz(root/'inputs.npz', matrix, compressed=True)
            atomic_json(root/'specification.json', specification)
            mark_complete(root, ['inputs.npz', 'specification.json'])
        result[kind] = sparse.load_npz(root/'inputs.npz')
    return result


class SparseOffsetLogistic:
    """Mean logistic loss with baseline offset and L2, including intercept."""
    def __init__(self, regularization=.1, max_iter=500):
        self.regularization, self.max_iter = float(regularization), max_iter

    def fit(self, X, y, offset):
        X = sparse.csr_matrix(X, dtype=np.float64)
        y, offset = np.asarray(y, dtype=float), np.asarray(offset, dtype=float)
        if y.shape != (X.shape[0],) or offset.shape != y.shape or not np.isfinite(offset).all():
            raise ValueError('Invalid branch training labels/offsets')
        if self.regularization <= 0:
            raise ValueError('Positive regularization is required')
        self.scaler_ = StandardScaler(with_mean=False).fit(X)
        z = self.scaler_.transform(X).tocsr()

        def objective(beta):
            logits = offset+beta[0]+np.asarray(z@beta[1:]).ravel()
            error = expit(logits)-y
            loss = np.mean(np.logaddexp(0., logits)-y*logits)+self.regularization*np.dot(beta, beta)/2
            gradient = np.r_[error.mean(), np.asarray(z.T@error).ravel()/len(y)]
            gradient += self.regularization*beta
            return loss, gradient

        optimum = minimize(objective, np.zeros(X.shape[1]+1), jac=True, method='L-BFGS-B',
            options={'maxiter':self.max_iter, 'ftol':1e-10})
        if not optimum.success:
            raise RuntimeError(f'Sparse offset logistic failed: {optimum.message}')
        self.coef_ = optimum.x
        self.optimization_ = dict(success=bool(optimum.success), iterations=int(optimum.nit), loss=float(optimum.fun))
        return self

    def correction(self, X):
        z = self.scaler_.transform(sparse.csr_matrix(X, dtype=np.float64))
        return self.coef_[0]+np.asarray(z@self.coef_[1:]).ravel()


class BranchPredictor:
    """Reloadable whole base pipeline plus one separately shrunk correction."""
    def __init__(self, base, head, scale, kind):
        self.base, self.head, self.scale, self.kind = base, head, float(scale), kind

    def predict_proba(self, fingerprints, pharma, branch_inputs):
        baseline = self.base.predict_proba(fingerprints, pharma)
        if self.scale == 0:
            return baseline
        probability = expit(clipped_logit(baseline[:, 1])+self.scale*self.head.correction(branch_inputs))
        return np.column_stack([1-probability, probability])


class BranchStudy(Study):
    def node(self, train, valid, seed, directory):
        return BranchNode(self, np.asarray(train, dtype=int), np.asarray(valid, dtype=int), seed, Path(directory))


class BranchNode(Node):
    """A node owns its training-only selection, QFE fit and calibration.

    Inherited children construct disjoint, grouped partitions. base_oof calls
    child.base_model, which retunes the complete QA_concat pipeline inside the
    child's training partition, including teacher OOF and calibration.
    """
    def base_model(self):
        directory = self.directory/'base_model'
        if completed(directory):
            return joblib.load(directory/'model.joblib')
        self.s.reserve(directory)
        LOG.info('BASE fit train=%d positives=%d node=%s', len(self.train),
                 self.s.y[self.train].sum(), self.directory)
        record, model = self.fitted('QA_concat', kind='teacher')
        _dump(directory/'model.joblib', model)
        atomic_json(directory/'selection.json', record)
        atomic_json(directory/'audit.json', dict(train=self.train, valid=self.valid,
            algorithm='teacher + training-OOF-residual PLS12 + aligned QFE12 concat + tuned offset logistic'))
        mark_complete(directory, ['model.joblib', 'selection.json', 'audit.json'])
        return model

    def base_oof(self):
        directory = self.directory/'base_oof'
        if completed(directory):
            with np.load(directory/'predictions.npz') as data:
                if not np.array_equal(data['row_index'], self.train):
                    raise ValueError('Whole-QFE-pipeline OOF row mismatch')
                return data['probability']
        self.s.reserve(directory)
        result = np.full(len(self.train), np.nan)
        positions = {int(row):i for i,row in enumerate(self.train)}
        audit = []
        for number, child in enumerate(self.children()):
            model = child.base_model()
            result[[positions[int(i)] for i in child.valid]] = model.predict_proba(
                self.s.fingerprints[child.valid], self.s.X[child.valid])[:, 1]
            audit.append(dict(fold=number, train=child.train, valid=child.valid,
                base_directory=str(child.directory/'base_model'),
                excludes_parent_validation=not bool(set(self.valid)&set(child.train))))
        if not np.isfinite(result).all():
            raise ValueError('Incomplete whole-base OOF')
        _arrays(directory/'predictions.npz', row_index=self.train, probability=result)
        atomic_json(directory/'audit.json', dict(train=self.train, excluded_validation=self.valid,
            scope='OOF of complete tuned teacher+PLS12+QFE12+head', folds=audit))
        mark_complete(directory, ['predictions.npz', 'audit.json'])
        return result
