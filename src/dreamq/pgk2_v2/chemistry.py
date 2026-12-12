from collections import defaultdict,Counter
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMMPA,Descriptors,AllChem
from dreamq.night_branches_features import SECONDARY,amide_information


def motif_features(smiles,local=True):
    mol=Chem.MolFromSmiles(smiles);info,_=amide_information(mol);matches=mol.GetSubstructMatches(SECONDARY)
    basic=[float(info['both_sides_aromatic']),len(matches),float(not matches)]
    names=['motif_present','secondary_amide_matches','no_match']
    if not local:return basic,names
    descriptors=[]
    for carbon,oxygen,_,nitrogen in matches:
        rw=Chem.RWMol(mol);rw.RemoveBond(carbon,nitrogen)
        parts=Chem.GetMolFrags(rw.GetMol(),asMols=False,sanitizeFrags=False)
        row=[]
        for root in [carbon,nitrogen]:
            side=next(p for p in parts if root in p)
            aromatic=[i for i in side if mol.GetAtomWithIdx(i).GetIsAromatic()]
            row.extend([len(side),len(aromatic),sum(mol.GetAtomWithIdx(i).GetAtomicNum() not in [1,6] for i in side),
                sum(b.GetBondType()==Chem.BondType.SINGLE and not b.IsInRing() and b.GetBeginAtomIdx() in side and b.GetEndAtomIdx() in side for b in mol.GetBonds()),
                min((len(Chem.GetShortestPath(mol,root,i))-1 for i in aromatic if i!=root),default=0),
                float(carbon in side and nitrogen in side)])
        descriptors.append(row)
    fields=[f'{side}_{name}' for side in ['carbonyl','nitrogen'] for name in ['atoms','aromatic','hetero','flexible_bonds','nearest_aromatic_bonds','cyclic_amide']]
    values=np.asarray(descriptors) if descriptors else np.zeros((1,len(fields)))
    # Commutative aggregation preserves carbonyl/N roles and atom-order invariance.
    for operation in ['mean','min','max']:
        basic.extend(getattr(values,operation)(axis=0).tolist());names.extend(operation+'_'+n for n in fields)
    return basic,names


def mmp_index(smiles,ids,labels,max_variable_atoms=8,min_context_atoms=8,max_pairs=2000):
    """RDKit rdMMPA single-cut context index; no unlabelled-pool pair enumeration."""
    contexts=defaultdict(list)
    for row,s in enumerate(smiles):
        mol=Chem.MolFromSmiles(s)
        for _,parts in rdMMPA.FragmentMol(mol,maxCuts=1,maxCutBonds=20,resultsAsMols=False):
            fragments=parts.split('.')
            if len(fragments)!=2:continue
            fragments=sorted(fragments,key=lambda x:Chem.MolFromSmiles(x).GetNumHeavyAtoms())
            variable,context=fragments
            if Chem.MolFromSmiles(variable).GetNumHeavyAtoms()<=max_variable_atoms and Chem.MolFromSmiles(context).GetNumHeavyAtoms()>=min_context_atoms:
                contexts[context].append((row,variable))
    pairs=[];uses=Counter();transform_uses=Counter();context_uses=Counter()
    for context,entries in sorted(contexts.items()):
        entries=sorted(set(entries));pos=[e for e in entries if labels[e[0]]==1];neg=[e for e in entries if labels[e[0]]==0]
        for a,va in pos:
            for b,vb in neg:
                change=va+'>>'+vb
                if uses[a]>=16 or uses[b]>=16 or transform_uses[change]>=32 or context_uses[context]>=64:continue
                pairs.append(dict(positive=a,negative=b,positive_id=str(ids[a]),negative_id=str(ids[b]),context=context,
                                  transformation=change));uses[a]+=1;uses[b]+=1;transform_uses[change]+=1;context_uses[context]+=1
                if len(pairs)>=max_pairs:return pairs
    return pairs


def external_numeric(path,id_column='compound_id',provenance=None):
    if not provenance or not all(k in provenance for k in ['method','version','source']):
        raise ValueError('External descriptors require method/version/source provenance')
    data=pd.read_csv(path,dtype={id_column:str})
    if data[id_column].duplicated().any():raise ValueError('Duplicate external descriptor IDs')
    columns=[c for c in data if c!=id_column]
    values=data[columns].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if not np.isfinite(values).all():raise ValueError('Nonfinite external descriptors')
    return data[id_column].to_numpy(),values,dict(provenance,columns=columns)


def pool_conformers(frame,columns):
    required={'compound_id','conformer_id','method','version'}
    if not required<=set(frame):raise ValueError('Conformer ID/method/version schema required')
    if frame.duplicated(['compound_id','conformer_id']).any():raise ValueError('Duplicate conformer')
    rows=[]
    for key,g in frame.groupby('compound_id',sort=False):
        if g.method.nunique()!=1 or g.version.nunique()!=1:raise ValueError('Do not pool incomparable conformer methods/versions')
        if any('charge' in c.lower() for c in columns) and 'charge_method' not in g:raise ValueError('Partial charge method required')
        x=g[columns].to_numpy(float);finite=np.isfinite(x).all(1)
        if finite.any():values=np.r_[x[finite].mean(0),x[finite].std(0)]
        else:values=np.zeros(2*len(columns))
        rows.append((key,np.r_[values,float((~finite).mean()),len(g)]))
    return [r[0] for r in rows],np.array([r[1] for r in rows])


def coulomb_spectrum(smiles,seed=2055,max_atoms=64,conformers=2):
    """Optional bounded ETKDG/UFF; nuclear charges, not inferred partial charges."""
    canonical=Chem.MolToSmiles(Chem.MolFromSmiles(smiles),canonical=True,isomericSmiles=True)
    mol=Chem.AddHs(Chem.MolFromSmiles(canonical))
    if mol.GetNumAtoms()>max_atoms:return np.r_[np.zeros(2*max_atoms),1.,mol.GetNumAtoms()]
    settings=AllChem.ETKDGv3();settings.randomSeed=int(seed);settings.numThreads=1
    if not AllChem.UFFHasAllMoleculeParams(mol):return np.r_[np.zeros(2*max_atoms),1.,mol.GetNumAtoms()]
    ids=AllChem.EmbedMultipleConfs(mol,numConfs=conformers,params=settings);spectra=[];failed=conformers-len(ids)
    charges=np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()],float)
    for conf in ids:
        if AllChem.UFFOptimizeMolecule(mol,confId=conf,maxIters=100)!=0:failed+=1;continue
        xyz=mol.GetConformer(conf).GetPositions();dist=np.linalg.norm(xyz[:,None]-xyz[None,:],axis=2)
        matrix=np.outer(charges,charges)/np.maximum(dist,1e-8);np.fill_diagonal(matrix,.5*charges**2.4)
        spectrum=np.linalg.eigvalsh(matrix)[::-1];spectra.append(np.pad(spectrum,(0,max_atoms-len(spectrum))))
    if not spectra:return np.r_[np.zeros(2*max_atoms),1.,mol.GetNumAtoms()]
    return np.r_[np.mean(spectra,axis=0),np.std(spectra,axis=0),failed/max(1,conformers),mol.GetNumAtoms()]
