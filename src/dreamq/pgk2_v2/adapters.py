"""Optional frozen inference and validated external geometry/target descriptors."""
from pathlib import Path
import importlib
import numpy as np
import pandas as pd
from .inputs import MissingPrerequisite
from .chemistry import pool_conformers,external_numeric,coulomb_spectrum
from dreamq.utils import file_digest


class FrozenInference:
    def __init__(self,checkpoint,entrypoint,version):
        self.checkpoint,self.entrypoint,self.version=Path(checkpoint),entrypoint,version
    def transform(self,frame):
        if not self.checkpoint.is_file():raise MissingPrerequisite('Frozen checkpoint missing')
        if not self.version:raise ValueError('Frozen encoder version required')
        module,function=self.entrypoint.split(':')
        # Adapter callable is inference-only and must return ID -> numeric vector.
        result=getattr(importlib.import_module(module),function)(frame[['compound_id','canonical_smiles']].copy(),str(self.checkpoint))
        if not isinstance(result,pd.DataFrame) or 'compound_id' not in result:raise ValueError('Frozen adapter must return DataFrame keyed by compound_id')
        if result.compound_id.duplicated().any():raise ValueError('Duplicate frozen inference ID')
        if set(frame.compound_id)!=set(result.compound_id):raise ValueError('Frozen encoder dropped or added IDs')
        values=result.set_index('compound_id').loc[frame.compound_id].to_numpy(float)
        if not np.isfinite(values).all():raise ValueError('Frozen encoder returned nonfinite features')
        return values,dict(checkpoint_sha256=file_digest(self.checkpoint),entrypoint=self.entrypoint,version=self.version,training=False)


def chemeleon_checkpoint_inference(frame,checkpoint):
    """Chemprop MPNN checkpoint inference; never train/fine-tune an encoder."""
    try:
        import torch
        from chemprop import data,featurizers,models
    except ImportError as e:raise MissingPrerequisite(f'Chemprop frozen inference dependencies: {e}') from e
    model=models.MPNN.load_from_checkpoint(checkpoint,map_location='cpu');model.eval();model.requires_grad_(False)
    points=[data.MoleculeDatapoint.from_smi(s) for s in frame.canonical_smiles]
    dataset=data.MoleculeDataset(points,featurizers.SimpleMoleculeMolGraphFeaturizer())
    loader=data.build_dataloader(dataset,batch_size=128,shuffle=False,num_workers=0,drop_last=False)
    arrays=[]
    with torch.inference_mode():
        for batch in loader:arrays.append(model.fingerprint(batch.bmg,batch.V_d,batch.X_d).cpu().numpy())
    output=pd.DataFrame(np.concatenate(arrays));output.insert(0,'compound_id',frame.compound_id.to_numpy());return output


def supplied_geometry(path,feature_columns):
    frame=pd.read_csv(path,dtype={'compound_id':str,'conformer_id':str})
    return pool_conformers(frame,feature_columns)


def target_descriptors(path,provenance):return external_numeric(path,provenance=provenance)


def docking_generation_status(config):
    needed=['target_structure','preparation_protocol','docking_engine','parameters']
    missing=[k for k in needed if not config.get(k)]
    # This project implements a score importer, not a docking engine.
    return dict(state='blocked',missing=missing,reason='No docking generation engine implemented; existing validated scores can be imported')
