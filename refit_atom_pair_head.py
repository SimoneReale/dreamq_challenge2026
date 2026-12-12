#!/usr/bin/env python3
"""Refit Atom Pair residual heads using saved cross-validation hybrid models.

This reconstructs out-of-fold predictions from saved QFE models, then refits
Atom Pair heads. It does not retrain the QFE/PLS teacher models themselves.
"""
from pathlib import Path
import argparse,json,os,sys
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'src'));os.chdir(ROOT)
import joblib
import numpy as np
import pandas as pd
from marco.config import load_config
from marco.inputs import input_banks
from dreamq.data import canonicalize
from dreamq.branch_models import SparseOffsetLogistic
from dreamq.pgk2_v2.engine import folded_ap
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.residual_quantum_kernel.checkpoints import completed


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[2055,2056,2057,2058,2059]);p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu');p.add_argument('--atol',type=float,default=1e-8);args=p.parse_args()
    data=pd.read_csv(ROOT/'data/retrospective_revealed_labels.csv',dtype={'CatalogID':str,'RDKit_SMILES':str});f=data.rename(columns={'CatalogID':'compound_id','RDKit_SMILES':'smiles','Label':'label'}).copy()
    values=[canonicalize(s) for s in f.smiles]
    for key in ['canonical_smiles','structure_id','scaffold']:f[key]=[v[key] for v in values]
    cfg=load_config('configs/pgk2_v2.yaml');cfg['cache_dir']=str(ROOT/'cache');fp,banks,_=input_banks(f,cfg);ap=folded_ap(f);rows=[]
    for seed in args.seeds:
        oof=np.full(len(f),np.nan)
        for fold in range(3):
            directory=ROOT/f'evidence/hybrid_oof_models/seed_{seed}/fold_{fold}'
            if not completed(directory):raise ValueError('OOF model checksum failure')
            audit=json.loads((directory/'audit.json').read_text());tr=np.asarray(audit['train'],int);va=np.asarray(audit['valid'],int)
            if set(tr)&set(va) or np.isfinite(oof[va]).any():raise ValueError('OOF folds overlap')
            model=joblib.load(directory/'model.joblib');model.transformer.extractor_.device=args.device
            oof[va]=model.predict_proba(fp[va],banks['pharm2d'][va])[:,1]
        if not np.isfinite(oof).all():raise ValueError('Incomplete OOF predictions')
        head=SparseOffsetLogistic(.1).fit(ap,f.label.to_numpy(),clipped_logit(oof))
        saved=joblib.load(ROOT/f'model/baseline_refits/seed_{seed}/member.joblib').base.atom_pair_head
        error=float(np.max(np.abs(head.correction(ap)-saved.correction(ap))))
        if error>args.atol:raise ValueError(f'Atom Pair head mismatch seed={seed}: {error:g}')
        rows.append(dict(seed=seed,max_correction_error=error));print('Verified Atom Pair head',seed,'max error',error,flush=True)
    out=ROOT/'results/refitted_atom_pair';out.mkdir(parents=True,exist_ok=True)
    report=dict(state='passed',members=rows,device=args.device,tolerance=args.atol,scope='Atom Pair head refitted from saved OOF QFE models; QFE models themselves not retrained')
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
