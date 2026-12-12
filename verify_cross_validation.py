#!/usr/bin/env python3
"""Recalculate recorded outer-fold metrics and validate group separation."""
from pathlib import Path
import json, os, sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'));os.chdir(ROOT)
import numpy as np
import pandas as pd
from dreamq.data import canonicalize
from dreamq.pgk2_v2.reporting import metrics

def main():
    training=pd.read_csv(ROOT/'data/retrospective_revealed_labels.csv',dtype={'CatalogID':str,'RDKit_SMILES':str})
    structs=[canonicalize(s) for s in training.RDKit_SMILES]
    ids=training.CatalogID.to_numpy();y=training.Label.to_numpy();details=[];folds=list((ROOT/'evidence/evaluation').glob('*/audit.json'))
    if len(folds)!=30:raise ValueError(f'Expected 30 fold audits, got {len(folds)}')
    for path in folds:
        strategy,seed,fold=path.parent.name.split('_');audit=json.loads(path.read_text());tr=np.asarray(audit['train'],int);va=np.asarray(audit['valid'],int)
        if set(tr)&set(va) or set(tr)|set(va)!=set(range(len(training))):raise ValueError('Fold partition invalid: '+str(path))
        key='scaffold' if strategy=='scaffold' else 'structure_id';groups=np.asarray([s[key] for s in structs])
        if set(groups[tr])&set(groups[va]):raise ValueError('Group leakage: '+str(path))
        p=pd.read_csv(path.parent/'predictions.csv.gz',dtype={'compound_id':str})
        for model,g in p.groupby('model'):
            if set(g.compound_id)!=set(ids[va]) or len(g)!=len(va):raise ValueError('Validation population differs')
            target=pd.Series(y,index=ids).loc[g.compound_id].to_numpy()
            if not np.array_equal(target,g.label.to_numpy()):raise ValueError('Labels differ')
            details.append(dict(strategy=strategy,seed=int(seed),fold=int(fold),model=model,**metrics(g.label,g.score,g.motif)))
    observed=pd.DataFrame(details);old=pd.read_csv(ROOT/'evidence/fold_metrics.csv');keys=['strategy','seed','fold','model']
    a=observed.set_index(keys).sort_index();b=old.set_index(keys).sort_index()
    if not a.index.equals(b.index):raise ValueError('Recorded model/fold keys differ')
    names=['AP','hits@10','hits@30','hits@100','outside_AP','outside_global_hits@30','outside_global_hits@100']
    error=float(np.nanmax(np.abs(a[names].to_numpy()-b[names].to_numpy())))
    if error>1e-10:raise ValueError(f'CV metrics differ: {error:g}')
    summary=observed.groupby(['strategy','model'])[names].mean().reset_index();(ROOT/'results').mkdir(exist_ok=True)
    summary.to_csv(ROOT/'results/recomputed_summary.csv',index=False)
    report={'state':'passed','folds':len(folds),'model_fold_rows':len(a),'max_metric_error':error,'check':'group separation, IDs, labels and metrics from saved OOF predictions; no retraining'}
    (ROOT/'results/cv_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
