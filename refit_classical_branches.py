#!/usr/bin/env python3
"""Refit C10 and ErG from labels and saved hybrid baselines; compare frozen members.

This does NOT refit PLS/QFE and Atom Pair baseline from scratch. It uses the
five saved hybrid baseline checkpoints. A complete from-scratch rerun requires
additional historical training caches and has not been validated here.
"""
from pathlib import Path
import argparse, json, os, sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'));os.chdir(ROOT)
import joblib
import numpy as np
import pandas as pd
from marco.config import load_config
from marco.inputs import input_banks
from dreamq.data import canonicalize
from dreamq.night_branches_features import inputs as chemical_inputs
from dreamq.pgk2_confirm_models import Member
from dreamq.pgk2_kernel_rescue_models import CalibratedKernel, generalized_tanimoto
from dreamq.pgk2_retune_models import KernelTeacher
from dreamq.residual_quantum_kernel.tanimoto import tanimoto_kernel


def frame(path,labeled):
    p=pd.read_csv(path,dtype={'CatalogID':str,'RDKit_SMILES':str});f=p.rename(columns={'CatalogID':'compound_id','RDKit_SMILES':'smiles','Label':'label'}).copy()
    meta=[canonicalize(s) for s in f.smiles]
    if any(v['error'] for v in meta):raise ValueError('Invalid structures')
    for key in ['canonical_smiles','structure_id','scaffold']:f[key]=[v[key] for v in meta]
    return f


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[2055,2056,2057,2058,2059]);p.add_argument('--atol',type=float,default=1e-7);a=p.parse_args()
    if not set(a.seeds)<={2055,2056,2057,2058,2059}:raise ValueError('Unsupported seed')
    cfg=load_config('configs/pgk2_v2.yaml');cfg['cache_dir']=str(ROOT/'cache')
    train=frame(ROOT/'data/retrospective_revealed_labels.csv',True);query=frame(ROOT/'data/retrospective_leaderboard_set.csv',False)
    if len(train)!=6580 or int(train.label.sum())!=39 or len(query)!=300:raise ValueError('Unexpected population')
    fp,banks,_=input_banks(train,cfg);qfp,qbanks,_=input_banks(query,cfg)
    chem,_=chemical_inputs(train,cfg['cache_dir']);qchem,_=chemical_inputs(query,cfg['cache_dir'])
    from dreamq.pgk2_v2.engine import folded_ap
    qap=folded_ap(query);erg=chem['erg'];rows=np.arange(len(train));y=train.label.to_numpy();groups=train.scaffold.to_numpy();identities=train.structure_id.to_numpy()
    print('Computing Morgan and ErG training Gram matrices...',flush=True)
    km=tanimoto_kernel(fp,fp);ke=generalized_tanimoto(erg,erg)
    frozen=joblib.load(ROOT/'model/model.joblib');frozen_by_seed={m.seed:m for m in frozen.members};out=ROOT/'results/refitted_classical_branches';out.mkdir(parents=True,exist_ok=True);results=[]
    for seed in a.seeds:
        print('Refitting seed',seed,flush=True)
        old=joblib.load(ROOT/f'model/baseline_refits/seed_{seed}/member.joblib')
        base=old.base;base.legacy.transformer.extractor_.device='cpu'
        teacher=KernelTeacher(dict(view='morgan2',C=10.),seed).fit(km,y,groups,rows);teacher.references={'morgan2':fp.copy()}
        ergb=CalibratedKernel().fit(ke,rows,y,groups,identities,seed);ergb.reference=erg[ergb.model.landmarks].copy()
        member=Member(base,teacher,ergb,seed,(.55,.3,.15));expected=frozen_by_seed[seed];expected.base.legacy.transformer.extractor_.device='cpu'
        pred=member.score_arrays(qfp,qbanks['pharm2d'],qap,qchem);ref=expected.score_arrays(qfp,qbanks['pharm2d'],qap,qchem)
        error=float(np.max(np.abs(pred-ref)))
        if error>a.atol:raise ValueError(f'Seed {seed} differs from frozen member: {error:g}')
        joblib.dump(member,out/f'seed_{seed}.joblib',compress=3);results.append({'seed':seed,'max_logit_error':error});print('Verified seed',seed,'max error',error,flush=True)
    report={'state':'passed','members':results,'scope':'C10 and ErG refit from labeled data, using previously fitted hybrid baseline checkpoints; not full from-scratch training','tolerance':a.atol}
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
