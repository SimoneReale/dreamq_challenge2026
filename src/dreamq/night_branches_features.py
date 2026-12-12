"""Activity-independent representations and explicit amide diagnostic rules."""
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from rdkit import Chem, rdBase, RDConfig
from rdkit.Chem import rdFingerprintGenerator as F, MACCSkeys, Descriptors, rdReducedGraphs, ChemicalFeatures

from dreamq.utils import digest, file_digest
from dreamq.residual_quantum_kernel.checkpoints import completed, mark_complete, atomic_json
from marco.experiments import _dump

SECONDARY = Chem.MolFromSmarts('[C;X3](=[O;X1])(-[#6])-[N;X3;H1]')
DIRECT = Chem.MolFromSmarts('[c]-[C;X3](=[O;X1])-[N;X3;H1]-[c]')


def amide_information(mol):
    matches=mol.GetSubstructMatches(SECONDARY)
    atoms=set(); broad=False
    for carbon,oxygen,substituent,nitrogen in matches:
        atoms.update([carbon,oxygen,nitrogen])
        rw=Chem.RWMol(mol);rw.RemoveBond(carbon,nitrogen)
        parts=Chem.GetMolFrags(rw.GetMol(),asMols=False,sanitizeFrags=False)
        left=next(p for p in parts if carbon in p);right=next(p for p in parts if nitrogen in p)
        if nitrogen not in left and carbon not in right:
            broad |= any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in left) and any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in right)
    return dict(secondary_amide=bool(matches),direct_aromatic_amide=mol.HasSubstructMatch(DIRECT),
                both_sides_aromatic=bool(broad),amide_count=len(matches)),atoms


def masked_morgan_counts(mol, generator, masked):
    """Discard every occurrence whose circular environment touches C/O/N core.

    Original topology and unmasked aromatic rings remain. This is a diagnostic
    ablation; it does not erase all information correlated with the motif.
    """
    extra=F.AdditionalOutput();extra.CollectBitInfoMap()
    generator.GetCountFingerprint(mol,additionalOutput=extra)
    counts=Counter()
    for bit, occurrences in extra.GetBitInfoMap().items():
        for center,radius in occurrences:
            atoms={center}
            for bond_id in Chem.FindAtomEnvironmentOfRadiusN(mol,radius,center):
                bond=mol.GetBondWithIdx(bond_id);atoms.update([bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()])
            if not atoms & masked: counts[int(bit)]+=1
    return counts


def inputs(frame, cache_dir, bits=4096):
    spec=dict(smiles=frame.canonical_smiles.tolist(),bits=bits,source=file_digest(__file__),rdkit=rdBase.rdkitVersion)
    directory=Path(cache_dir)/'night_branches'/digest(spec);directory.mkdir(parents=True,exist_ok=True)
    if completed(directory):
        return joblib.load(directory/'banks.joblib'),pd.read_csv(directory/'chemistry.csv')
    generators=dict(atom_pair=F.GetAtomPairGenerator(fpSize=bits,includeChirality=True,use2D=True),
        feature_morgan=F.GetMorganGenerator(radius=2,fpSize=bits,includeChirality=True,atomInvariantsGenerator=F.GetMorganFeatureAtomInvGen()),
        masked_morgan=F.GetMorganGenerator(radius=2,fpSize=bits,includeChirality=True),
        torsion=F.GetTopologicalTorsionGenerator(fpSize=bits,includeChirality=True),
        path=F.GetRDKitFPGenerator(fpSize=bits,maxPath=7))
    functions=list(Descriptors.descList)
    factory=ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir)/'BaseFeatures.fdef'))
    families={name:i for i,name in enumerate(['Donor','Acceptor','Aromatic','Hydrophobe','PosIonizable','NegIonizable'])}
    names=['atom_pair','masked_atom_pair','feature_atom_pair','feature_morgan','masked_morgan','torsion','path']
    containers={name:([],[],[0]) for name in names}; dense={k:[] for k in ['maccs','erg','physchem']};classes=[]
    for smiles in frame.canonical_smiles:
        mol=Chem.MolFromSmiles(smiles)
        if mol is None: raise ValueError('Invalid molecule')
        info,masked=amide_information(mol);classes.append(info)
        invariants=[0]*mol.GetNumAtoms()
        for feature in factory.GetFeaturesForMol(mol):
            family=feature.GetFamily()
            if family in families:
                for atom in feature.GetAtomIds():invariants[atom]|=1<<families[family]
        fingerprints={name:g.GetCountFingerprint(mol).GetNonzeroElements() for name,g in generators.items() if name!='masked_morgan'}
        fingerprints['masked_atom_pair']=generators['atom_pair'].GetCountFingerprint(mol,ignoreAtoms=sorted(masked)).GetNonzeroElements()
        fingerprints['feature_atom_pair']=generators['atom_pair'].GetCountFingerprint(mol,customAtomInvariants=invariants).GetNonzeroElements()
        fingerprints['masked_morgan']=masked_morgan_counts(mol,generators['masked_morgan'],masked)
        for name,counts in fingerprints.items():
            indices,values,indptr=containers[name]
            for index,count in sorted(counts.items()):indices.append(index);values.append(np.log1p(count))
            indptr.append(len(values))
        dense['maccs'].append(np.asarray(MACCSkeys.GenMACCSKeys(mol),dtype=float))
        dense['erg'].append(np.asarray(rdReducedGraphs.GetErGFingerprint(mol),dtype=float))
        values=[]
        for _,function in functions:
            try: value=float(function(mol))
            except (ValueError,RuntimeError,OverflowError,ZeroDivisionError):value=np.nan
            values.append(value if np.isfinite(value) else np.nan)
        dense['physchem'].append(values)
    banks={name:normalize(sparse.csr_matrix((values,indices,indptr),shape=(len(frame),bits)),copy=False).tocsr()
           for name,(indices,values,indptr) in containers.items()}
    banks.update({k:np.asarray(v,dtype=np.float64) for k,v in dense.items()})
    banks['erg']=np.log1p(banks['erg'])
    banks['physchem_erg']=np.column_stack([banks['physchem'],banks['erg']])
    chemistry=pd.DataFrame(classes);chemistry.insert(0,'compound_id',frame.compound_id.to_numpy())
    banks['motif']=chemistry[['secondary_amide','direct_aromatic_amide','both_sides_aromatic','amide_count']].to_numpy(dtype=float)
    _dump(directory/'banks.joblib',banks);chemistry.to_csv(directory/'chemistry.csv',index=False)
    atomic_json(directory/'specification.json',dict(**spec,descriptor_names=[name for name,_ in functions],
        masking='AP endpoints excluded; Morgan complete circular occurrences touching secondary-amide C/O/N discarded; original distances retained'))
    mark_complete(directory,['banks.joblib','chemistry.csv','specification.json'])
    return banks,chemistry
