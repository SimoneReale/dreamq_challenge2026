from collections import Counter
from pathlib import Path
import inspect
import importlib.metadata
import pickle
import json

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator as F,Descriptors

from dreamq.data import canonicalize,audit
from dreamq.utils import digest,file_digest
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,completed,mark_complete
from marco.experiments import _dump


class MissingPrerequisite(RuntimeError):pass


def load_data(config):
    tables,report=audit(config)
    for role,frame in tables.items():
        if frame.compound_id.duplicated().any():raise ValueError(f'Duplicate IDs in {role}')
        if frame.error.notna().any():raise ValueError(f'Invalid structures in {role}; none removed silently')
    known=set(tables['labeled'].structure_id)|set(tables['leaderboard'].structure_id)
    pool=tables['unlabeled'];allowed=pool[~pool.structure_id.isin(known)].drop_duplicates('structure_id').copy()
    report=dict(report,inductive_pool=dict(raw=len(pool),permitted_unique=len(allowed),
        exclusion='all labeled and leaderboard canonical structures, then duplicate structures',labels_used=False))
    return tables,allowed,report


def supplied_features(path,labeled,query_ids=(),trusted_sha256=None,structure_policy='error'):
    """Explicitly trusted local pickle. Discover actual vector keys, never use is_train as split."""
    path=Path(path)
    if trusted_sha256 is not None and file_digest(path)!=trusted_sha256:raise ValueError('Trusted feature hash changed')
    with path.open('rb') as stream:records=pickle.load(stream)
    if not isinstance(records,list) or not all(isinstance(r,dict) for r in records):raise ValueError('Expected list of dictionaries')
    ids=[];conversions=[];conflicts=[];invalid_feature_rows=[];labels=dict(zip(labeled.compound_id,labeled.label));structures=dict(zip(labeled.compound_id,labeled.structure_id))
    for r in records:
        value=r.get('compoundID')
        if not isinstance(value,str):
            # Never guess numeric ID conversions or remove leading zeros.
            raise ValueError(f'Explicit ID mapping required for {type(value).__name__} compoundID')
        if value!=value.strip() or not value:raise ValueError('Invalid padded ID')
        if value in labels and r.get('y')!=labels[value]:raise ValueError(f'Conflicting activity: {value}')
        if value in labels and r.get('RDKit_SMILES'):
            expected=structures[value]
            observed=canonicalize(r['RDKit_SMILES'])
            if observed['structure_id']!=expected:
                if structure_policy!='missing':raise ValueError('Structure conflict: '+value)
                invalid_feature_rows.append(len(ids));conflicts.append(dict(compound_id=value,supplied_canonical=observed['canonical_smiles'],
                    expected_structure_id=expected,action='all supplied feature cells missing; original row/label retained'))
        ids.append(value)
    if len(set(ids))!=len(ids):raise ValueError('Duplicate supplied feature IDs')
    matrices={};metadata={}
    excluded={'compoundID','y','is_train','SDF_Name','RDKit_SMILES'}
    for key in sorted(set().union(*(r.keys() for r in records))-excluded):
        present=[r[key] for r in records if key in r and r[key] is not None]
        if not present:continue
        names=sorted(present[0]) if isinstance(present[0],dict) else None
        def vector(value):
            if names is not None:
                if sorted(value)!=names:raise ValueError(f'Inconsistent descriptor names: {key}')
                value=[value[n] for n in names]
            a=np.asarray(value,dtype=float)
            if a.ndim!=1:raise ValueError(f'Nonvector feature {key}')
            return a
        dimension=len(vector(present[0]));values=np.full((len(ids),dimension),np.nan)
        for i,r in enumerate(records):
            if key in r and r[key] is not None:
                v=vector(r[key])
                if len(v)!=dimension:raise ValueError(f'Dimension conflict {key}')
                values[i]=v
        matrices[key]=values;metadata[key]=dict(dimension=dimension,nonfinite=int((~np.isfinite(values)).sum()),
            missing_query_ids=sorted(set(query_ids)-set(ids)),upstream_preprocessing='unknown; global preprocessing cannot be undone',columns=names)
        if invalid_feature_rows:values[invalid_feature_rows]=np.nan
    return dict(ids=np.asarray(ids),matrices=matrices,report=dict(path=str(path),sha256=file_digest(path),rows=len(ids),
        representations=metadata,id_conversions=conversions,structure_conflicts=conflicts,structure_policy=structure_policy,
        alignment='ID only; is_train ignored for folds'))


def align_supplied(table,ids,name):
    if name not in table['matrices']:raise MissingPrerequisite(f'Supplied feature absent: {name}')
    lookup={x:i for i,x in enumerate(table['ids'])}
    missing=[x for x in ids if x not in lookup]
    if missing:raise MissingPrerequisite(f'{name}: missing {len(missing)} IDs, e.g. {missing[:3]}')
    return table['matrices'][name][[lookup[x] for x in ids]]


def generator(kind):
    if kind.startswith('morgan'):return F.GetMorganGenerator(radius=int(kind[-1]),includeChirality=True)
    if kind=='atom_pair':return F.GetAtomPairGenerator(includeChirality=True,use2D=True)
    if kind=='torsion':return F.GetTopologicalTorsionGenerator(torsionAtomCount=4,includeChirality=True)
    raise ValueError(kind)


def raw_counts(smiles,kind):
    g=generator(kind)
    return [dict(g.GetSparseCountFingerprint(Chem.MolFromSmiles(s)).GetNonzeroElements()) for s in smiles]


class Vocabulary:
    def __init__(self,log1p=True,max_features=20000):self.log1p,self.max_features=log1p,max_features
    def fit(self,raw):
        counts=Counter(k for row in raw for k in row)
        selected=sorted(counts,key=lambda k:(-counts[k],k))[:self.max_features]
        self.keys_=sorted(selected);self.lookup_={k:i for i,k in enumerate(self.keys_)}
        if not self.keys_:self.keys_=[-1];self.lookup_={-1:0}
        return self
    def transform(self,raw,binary=False):
        indptr=[0];indices=[];values=[];unknown=0
        for row in raw:
            for k,v in sorted(row.items()):
                if k not in self.lookup_:unknown+=1;continue
                indices.append(self.lookup_[k]);values.append(1. if binary else (np.log1p(v) if self.log1p else v))
            indptr.append(len(values))
        self.last_unknown_=unknown
        return sparse.csr_matrix((values,indices,indptr),shape=(len(raw),len(self.keys_)),dtype=float)


def map_backend(chiral=False):
    from skfp.fingerprints import MAPFingerprint
    parameters=inspect.signature(MAPFingerprint).parameters
    if chiral and 'include_chirality' not in parameters:
        raise MissingPrerequisite('MAP4C requires a chirality-capable scikit-fingerprints backend (>=1.18)')
    return MAPFingerprint,parameters


def map_features(smiles,kind,seed=2055,dimension=512):
    chiral=kind.startswith('map4c');sketch=kind.endswith('minhash')
    if chiral:
        try:
            from mapchiral.mapchiral import get_shingles
            from datasketch import MinHash
            import hashlib
        except ImportError as e:raise MissingPrerequisite(f'MAP4C requires mapchiral/datasketch: {e}') from e
        rows=[]
        for s in smiles:
            shingles=sorted(get_shingles(Chem.MolFromSmiles(s),max_radius=2))
            if sketch:
                encoder=MinHash(num_perm=dimension,seed=seed);encoder.update_batch(shingles);rows.append(encoder.digest())
            else:
                # Folded counts of unique official MAP4C shingles. This is a
                # numeric variant, explicitly distinct from the original sketch.
                values=np.zeros(dimension)
                for shingle in shingles:values[int.from_bytes(hashlib.sha1(shingle).digest()[:4],'little')%dimension]+=1
                rows.append(values)
        return np.asarray(rows) if sketch else sparse.csr_matrix(np.asarray(rows))
    try:backend,parameters=map_backend(chiral)
    except ImportError as e:raise MissingPrerequisite(f'MAP backend unavailable: {e}') from e
    kw=dict(fp_size=dimension,radius=2,n_jobs=1,random_state=seed)
    if 'include_chirality' in parameters:kw['include_chirality']=chiral
    if 'variant' in parameters:kw.update(variant='raw_hashes' if sketch else 'count',sparse=not sketch)
    else:
        # Modern backend exposes folded counts; sketch uses the documented
        # raw backend method if present, otherwise remains explicitly skipped.
        if sketch:raise MissingPrerequisite('Installed MAP backend does not expose raw MinHash sketches')
        kw.update(count=True,sparse=True)
    return backend(**kw).transform(list(smiles))


class FeatureStore:
    def __init__(self,config,supplied=None):self.config,self.supplied=config,supplied;self.memory={}
    def get(self,frame,kind):
        if kind.startswith('provided:'):
            if self.supplied is None:raise MissingPrerequisite('Trusted collaborator feature file missing')
            return align_supplied(self.supplied,frame.compound_id.tolist(),kind.split(':',1)[1])
        backend_versions={}
        if kind.startswith('map4'):
            for package in ['scikit-fingerprints','mapchiral','datasketch']:
                try:backend_versions[package]=importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:backend_versions[package]='absent'
        key=digest(dict(smiles=frame.canonical_smiles.tolist(),kind=kind,rdkit=rdBase.rdkitVersion,backends=backend_versions,
                        source=file_digest(__file__),chemical_source=file_digest(Path(__file__).with_name('chemistry.py')),seed=self.config['seed']))
        if key in self.memory:return self.memory[key]
        directory=Path(self.config['cache_dir'])/'pgk2_v2'/'deterministic'/key;directory.mkdir(parents=True,exist_ok=True)
        if completed(directory):result=joblib.load(directory/'features.joblib')
        else:
            if kind in ['morgan2','morgan3','atom_pair','torsion']:result=raw_counts(frame.canonical_smiles,kind)
            elif kind.startswith('map4'):result=map_features(frame.canonical_smiles,kind,seed=self.config['seed'])
            elif kind=='rdkit2d':
                values=[]
                for s in frame.canonical_smiles:
                    mol=Chem.MolFromSmiles(s);row=[]
                    for _,fn in Descriptors.descList:
                        try:v=float(fn(mol))
                        except (ValueError,RuntimeError,OverflowError,ZeroDivisionError):v=np.nan
                        row.append(v if np.isfinite(v) else np.nan)
                    values.append(row)
                result=np.asarray(values)
            elif kind in ['motif','rgroups']:
                from .chemistry import motif_features
                result=np.asarray([motif_features(s,local=kind=='rgroups')[0] for s in frame.canonical_smiles])
            else:raise ValueError(kind)
            _dump(directory/'features.joblib',result)
            atomic_json(directory/'manifest.json',dict(kind=kind,rows=len(frame),training_labels_used=False,
                key=key,chirality='included for sparse RDKit views; explicit for MAP backend',folding='none for raw count dictionaries; MAP numeric folded; sketch integers not numeric coordinates'))
            mark_complete(directory,['features.joblib','manifest.json'])
        # Avoid retaining the 184k inference pool in memory; inference is batched.
        if len(frame)<=7000:self.memory[key]=result
        return result


def subset(values,rows):return [values[int(i)] for i in rows] if isinstance(values,list) else values[rows]
