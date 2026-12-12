#!/usr/bin/env python3
"""Regenerate C10/ErG challenge outputs from the frozen fitted checkpoint.

Only load this trusted package: joblib/pickle may execute arbitrary code.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
os.chdir(ROOT)
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from marco.config import load_config
from dreamq.data import canonicalize


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    parser.add_argument('--output',default='results')
    parser.add_argument('--atol',type=float,default=1e-8)
    args=parser.parse_args()
    checkpoint=ROOT/'model/model.joblib';marker=json.loads((ROOT/'model/complete.json').read_text())
    if sha256(checkpoint)!=marker['files']['model.joblib']:raise ValueError('Frozen checkpoint SHA-256 mismatch')
    query=pd.read_csv(ROOT/'data/retrospective_leaderboard_set.csv',dtype={'CatalogID':str,'RDKit_SMILES':str})
    if len(query)!=300 or not query.CatalogID.is_unique:raise ValueError('Expected exactly 300 unique IDs')
    frame=query.rename(columns={'CatalogID':'compound_id','RDKit_SMILES':'smiles'}).copy()
    structures=[canonicalize(s) for s in frame.smiles]
    if any(x['error'] for x in structures):raise ValueError('Invalid SMILES')
    for key in ['canonical_smiles','structure_id','scaffold']:frame[key]=[x[key] for x in structures]
    cfg=load_config('configs/pgk2_v2.yaml');cfg['cache_dir']=str(ROOT/'cache')
    model=joblib.load(checkpoint)
    if len(model.members)!=5 or model.variant!='c10_erg_30_15':raise ValueError('Wrong checkpoint')
    for member in model.members:
        # Override execution backend only; fitted parameters remain unchanged.
        member.base.legacy.transformer.extractor_.device=args.device
    scores=model.score(frame,cfg);ablated=model.score(frame,cfg,ablate_quantum=True)
    ref=pd.read_csv(ROOT/'reference/leaderboard_all_300.csv',dtype={'CatalogID':str}).set_index('CatalogID').loc[frame.compound_id]
    maxerr=float(np.max(np.abs(scores-ref.Score.to_numpy())))
    ablation_error=float(np.max(np.abs(ablated-ref.Score_without_quantum.to_numpy())))
    if maxerr>args.atol or ablation_error>args.atol:raise ValueError(f'Score mismatch max={maxerr:g}, ablation={ablation_error:g}; tolerance={args.atol:g}')
    ranked=pd.DataFrame({'CatalogID':frame.compound_id,'logit':scores}).sort_values(['logit','CatalogID'],ascending=[False,True],kind='stable')
    ids=ranked.CatalogID.head(30).tolist();expected=(ROOT/'reference/submission_top30.txt').read_text().splitlines()
    if ids!=expected:raise ValueError('Top-30 ranking differs from original')
    probabilities=expit(scores)
    out=pd.DataFrame({'CatalogID':frame.compound_id,'binding':(scores>=0).astype(int),'SEL_30':frame.compound_id.isin(ids).astype(int),'score':probabilities})
    target=Path(args.output).resolve();target.mkdir(parents=True,exist_ok=True)
    out.to_csv(target/'final_submission_c10_erg_30_15.csv',index=False,float_format='%.17g',lineterminator='\n')
    (target/'submission_top30.txt').write_text('\n'.join(ids)+'\n')
    reference=pd.read_csv(ROOT/'reference/final_submission_c10_erg_30_15.csv',dtype={'CatalogID':str})
    if not out[['CatalogID','binding','SEL_30']].equals(reference[['CatalogID','binding','SEL_30']]):raise ValueError('Submission flags differ')
    probability_error=float(np.max(np.abs(out.score-reference.score)))
    if probability_error>args.atol:raise ValueError(f'Final scores differ: {probability_error:g}')
    report=dict(state='passed',device=args.device,rows=len(out),unique_ids=out.CatalogID.nunique(),selected=int(out.SEL_30.sum()),binding_ones=int(out.binding.sum()),
        score_max_absolute_error=maxerr,ablated_score_max_absolute_error=ablation_error,final_score_max_absolute_error=probability_error,tolerance=args.atol,top30_order_matches=True,model_sha256=sha256(checkpoint),
        scope='inference from frozen checkpoint, not end-to-end retraining')
    (target/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
