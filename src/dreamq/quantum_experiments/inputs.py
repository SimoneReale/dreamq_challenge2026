"""Additional local representations; external vectors retain explicit provenance."""
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from scipy import sparse

from dreamq.embedding_data import load_embeddings, require_coverage
from dreamq.residual_quantum_kernel.data import load_labeled
from dreamq.residual_quantum_kernel.representations import representation_inputs

EXTERNAL = {'PMATCH', 'USRCAT', 'ELECTRO', 'SPECTRAL', 'CLAMP'}


def representation(frame, config, fingerprints, compact):
    settings = config['quantum_experiments']['input']
    kind = settings['kind']
    if kind == 'morgan':
        return fingerprints.astype(float), {'kind':kind, 'dimensions':fingerprints.shape[1],
                                           'exploratory':False}
    if kind == 'maccs':
        values = np.array([list(MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles(smiles)))
                           for smiles in frame.canonical_smiles], dtype=float)
        return sparse.csr_matrix(values), {'kind':kind, 'dimensions':values.shape[1], 'exploratory':False}
    if kind == 'embedding':
        name = settings['name']
        if name not in EXTERNAL:
            raise ValueError('Only explicitly allowed frozen external representations are supported')
        path = Path(settings['input'])
        if not path.is_absolute():
            path = Path(config['data_dir']).parent/path
        table = load_embeddings(path, load_labeled(config), trusted_sha256=settings['trusted_sha256'])
        aligned = table.align(frame.compound_id.astype(str).to_numpy())
        require_coverage(aligned, [name])
        values = aligned[name]
        return values, {'kind':kind, 'name':name, 'dimensions':values.shape[1], 'exploratory':True,
                        'source':table.report['source'], 'upstream_provenance':'Not independently established'}
    adapter = {**config, 'ra_qkl':{**config['ra_qkl'], 'representation':settings,
                                  'synthetic':config['quantum_experiments']['synthetic']}}
    return representation_inputs(frame, adapter, compact)
