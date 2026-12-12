"""Deterministic complementary inputs and strictly training-fitted compression."""
from pathlib import Path
import joblib
import os
import uuid
import numpy as np
from scipy import sparse
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors
from rdkit.Chem.Pharm2D import Generate, Gobbi_Pharm2D
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from dreamq.features import DESCRIPTORS
from dreamq.utils import digest
from .descriptors import AngleScaler, descriptor_row

EXTENDED_NAMES = [name for name,_ in DESCRIPTORS]+[f'PEOE_VSA{i}' for i in range(1,15)]+[f'SlogP_VSA{i}' for i in range(1,13)]+['ChargeMin','ChargeMax','ChargeStd']


def extended_row(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f'Invalid SMILES: {smiles!r}')
    functions = dict(Descriptors.descList)
    functions.update(dict(DESCRIPTORS))
    result = []
    for name in EXTENDED_NAMES[:-3]:
        try:
            value = float(functions[name](mol))
        except (ValueError,RuntimeError,OverflowError,ZeroDivisionError):
            value = np.nan
        result.append(value if np.isfinite(value) else np.nan)
    return np.array(result+descriptor_row(smiles)[-3:].tolist(),dtype=np.float64)


def representation_inputs(frame, config, compact):
    settings = config['ra_qkl']['representation']
    name = settings['kind']
    if name == 'compact':
        return compact, {'kind':name,'dimensions':compact.shape[1],'exploratory':False}
    if name == 'clamp':
        from dreamq.embedding_data import load_embeddings, require_coverage
        path = Path(settings['input'])
        if not path.is_absolute():
            path = Path(config['data_dir']).parent/path
        from .data import load_labeled
        reference = load_labeled(config) if not config['ra_qkl']['synthetic'] else frame
        table = load_embeddings(path,reference,trusted_sha256=settings['trusted_sha256'])
        values = table.align(frame.compound_id.astype(str).to_numpy())
        require_coverage(values,['CLAMP'])
        return values['CLAMP'], {'kind':name,'dimensions':values['CLAMP'].shape[1],
                                 'exploratory':True,'source':table.report['source'],
                                 'upstream_pretraining':'Not independently established; exploratory only'}
    if name not in ('extended','pharm2d'):
        raise ValueError(f'Unknown residual representation {name}')
    bits = settings.get('pharm2d_bits',2048)
    cache = Path(config['cache_dir'])/'ra_qkl'/'representations'
    cache.mkdir(parents=True,exist_ok=True)
    rows = []
    for smiles in frame.canonical_smiles:
        key = digest({'smiles':smiles,'kind':name,'bits':bits,'names':EXTENDED_NAMES,
                      'rdkit':rdBase.rdkitVersion,'version':1})
        path = cache/f'{key}.joblib'
        if path.exists():
            values = joblib.load(path)
        else:
            if name == 'extended':
                values = extended_row(smiles)
            else:
                native = Generate.Gen2DFingerprint(Chem.MolFromSmiles(smiles),Gobbi_Pharm2D.factory)
                # Explicit stable folding, not an ECFP fingerprint.
                values = np.unique(np.asarray(list(native.GetOnBits()),dtype=np.int64)%bits).astype(np.int32)
            temporary = path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
            joblib.dump(values,temporary,compress=3)
            temporary.replace(path)
        rows.append(values)
    if name == 'extended':
        return np.stack(rows), {'kind':name,'dimensions':len(EXTENDED_NAMES),'names':EXTENDED_NAMES,'exploratory':False}
    indices = np.concatenate(rows)
    values = sparse.csr_matrix((np.ones(len(indices),dtype=np.float64),indices,
                               np.cumsum([0]+[len(row) for row in rows])),shape=(len(rows),bits))
    return values, {'kind':name,'dimensions':bits,'folding':'native Gobbi bit index modulo width; collisions possible',
                    'exploratory':False,'factory':'RDKit Gobbi_Pharm2D'}


def dense(values, maximum_mb=1024):
    required = values.shape[0]*values.shape[1]*8/1024**2
    if required > maximum_mb:
        raise ValueError(f'Dense representation requires {required:.1f} MiB, exceeding guard {maximum_mb}')
    return values.toarray() if sparse.issparse(values) else np.asarray(values,dtype=float)


class RepresentationTransformer:
    """PCA of standardized dense inputs, or SVD of sparse pharmacophores.

    All imputation, dimension reduction, output scaling and bounded angles fit
    only on the supplied training partition. No labels are accepted.
    """
    def __init__(self, settings, seed):
        self.settings, self.seed = dict(settings), seed

    def fit(self, values):
        method = self.settings['compression']
        self.input_dimensions_ = values.shape[1]
        self.fit_rows_ = len(values) if not sparse.issparse(values) else values.shape[0]
        if method == 'none':
            self.reducer = None
            self.angles = AngleScaler().fit(dense(values,self.settings.get('max_dense_mb',1024)))
            self.output_dimensions_ = values.shape[1]
            return self
        components = self.settings['components']
        limit = min(values.shape)
        if components > limit or (method == 'svd' and components == limit):
            raise ValueError('Compression needs components <= min(training rows,input dimensions), strictly smaller for SVD')
        if method == 'pca':
            clean = AngleScaler._clean(dense(values,self.settings.get('max_dense_mb',1024)))
            self.imputer = SimpleImputer(strategy='median',keep_empty_features=True).fit(clean)
            imputed = self.imputer.transform(clean)
            self.input_scaler = StandardScaler().fit(imputed)
            transformed = self.input_scaler.transform(imputed)
            self.reducer = PCA(n_components=components,svd_solver='full' if values.shape[1] <= 128 else 'randomized',random_state=self.seed)
        elif method == 'svd':
            if not np.isfinite(values.data if sparse.issparse(values) else values).all():
                raise ValueError('SVD inputs must be finite')
            transformed = values
            self.reducer = TruncatedSVD(n_components=components,random_state=self.seed)
        else:
            raise ValueError(f'Unknown compression {method}')
        reduced = self.reducer.fit_transform(transformed)
        self.angles = AngleScaler().fit(reduced)
        self.output_dimensions_ = components
        return self

    def transform(self, values):
        method = self.settings['compression']
        if method == 'none':
            return self.angles.transform(dense(values,self.settings.get('max_dense_mb',1024)))
        if method == 'pca':
            clean = self.imputer.transform(AngleScaler._clean(dense(values,self.settings.get('max_dense_mb',1024))))
            values = self.input_scaler.transform(clean)
        return self.angles.transform(self.reducer.transform(values))

    def diagnostics(self):
        ratio = getattr(self.reducer,'explained_variance_ratio_',None)
        return {'input_dimensions':self.input_dimensions_,'output_dimensions':self.output_dimensions_,
                'fit_rows':self.fit_rows_,'compression':self.settings['compression'],
                'explained_variance_ratio_sum':float(np.nansum(ratio)) if ratio is not None else None}


def make_transformer(settings, seed):
    representation = settings.get('representation')
    return AngleScaler() if representation is None else RepresentationTransformer(representation,seed)
