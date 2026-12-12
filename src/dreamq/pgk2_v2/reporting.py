from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,precision_recall_curve,auc
from dreamq.residual_quantum_kernel.checkpoints import atomic_csv,completed


def metrics(y,score,inside=None):
    y=np.asarray(y,dtype=int);score=np.asarray(score,float);n=len(y);positive=int(y.sum())
    if not np.isfinite(score).all():raise ValueError('Nonfinite predictions')
    result=dict(n=n,positives=positive,negatives=n-positive,prevalence=positive/n if n else None,
        AP=float(average_precision_score(y,score)) if positive else None,AP_state='evaluated' if positive else 'not_evaluable_no_positives')
    if positive:
        p,r,_=precision_recall_curve(y,score);result['PR_AUC_trapezoid']=float(auc(r,p))
    else:result['PR_AUC_trapezoid']=None
    ranks=pd.Series(score).rank(ascending=False,method='min').to_numpy();_,inv,counts=np.unique(score,return_inverse=True,return_counts=True)
    for k in [10,30,100]:
        weight=np.clip((k-ranks+1)/counts[inv],0,1);hits=float(np.dot(weight,y))
        if hits>min(k,positive)+1e-10:raise ValueError('Impossible hits count')
        result[f'hits@{k}']=hits;result[f'precision@{k}']=hits/min(k,n) if n else None;result[f'recall@{k}']=hits/positive if positive else None
        if inside is not None:result[f'outside_global_hits@{k}']=float(np.dot(weight,y*(~np.asarray(inside,bool))))
    if inside is not None:
        for label,present in [('inside',True),('outside',False)]:
            selected=np.asarray(inside,bool)==present;ys=y[selected]
            result[label+'_n']=int(selected.sum());result[label+'_positives']=int(ys.sum())
            result[label+'_AP']=float(average_precision_score(ys,score[selected])) if ys.sum() else None
            result[label+'_AP_state']='evaluated' if ys.sum() else 'not_evaluable_no_positives'
    return result


def top_weights(score,k):
    score=np.asarray(score);ranks=pd.Series(score).rank(ascending=False,method='min').to_numpy()
    _,inv,counts=np.unique(score,return_inverse=True,return_counts=True)
    return np.clip((k-ranks+1)/counts[inv],0,1)


def paired_group_bootstrap(y,a,b,groups,repetitions=128,seed=2055):
    y,a,b,groups=map(np.asarray,(y,a,b,groups));unique=np.unique(groups)
    positions={g:np.flatnonzero(groups==g) for g in unique};rng=np.random.default_rng(seed);delta=[];invalid=0
    for _ in range(repetitions):
        idx=np.concatenate([positions[g] for g in rng.choice(unique,len(unique),replace=True)])
        if not y[idx].sum():invalid+=1;continue
        delta.append(average_precision_score(y[idx],a[idx])-average_precision_score(y[idx],b[idx]))
    return dict(valid_resamples=len(delta),invalid_no_positive=invalid,repetitions=repetitions,
        delta_AP_low=float(np.quantile(delta,.025)) if delta else None,delta_AP_high=float(np.quantile(delta,.975)) if delta else None,
        unit='paired scaffold groups; predictions averaged across seeds; exploratory interval, no significance claim')


def reports(root,detailed=False):
    root=Path(root);paths=[p for p in root.glob('evaluation/*/predictions.csv.gz') if completed(p.parent)]
    if not paths:return
    all_rows=pd.concat([pd.read_csv(p,dtype={'compound_id':str}) for p in paths],ignore_index=True)
    fold=[];pooled=[]
    for keys,g in all_rows.groupby(['strategy','seed','fold','model']):
        fold.append(dict(zip(['strategy','seed','fold','model'],keys),**metrics(g.label,g.score,g.motif)))
    for keys,g in all_rows.groupby(['strategy','seed','model']):
        if g.compound_id.nunique()!=root_population(root):continue
        pooled.append(dict(zip(['strategy','seed','model'],keys),**metrics(g.label,g.score,g.motif),
            score_comparability='calibrated teacher logits + fixed convention corrections; fold distributions exported; raw margins exploratory'))
    a=pd.DataFrame(fold);atomic_csv(root/'fold_metrics.csv',a);atomic_csv(root/'pooled_seed_metrics.csv',pd.DataFrame(pooled))
    columns=['AP','hits@10','hits@30','hits@100','outside_AP','outside_global_hits@100']
    summary=a.groupby(['strategy','model'])[columns].agg(['mean','std','count'])
    summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index();atomic_csv(root/'summary.csv',summary)
    distributions=all_rows.groupby(['strategy','seed','fold','model']).score.agg(['min','max','mean','std']).reset_index();atomic_csv(root/'fold_score_distributions.csv',distributions)
    paired=[]
    for keys,g in all_rows.groupby(['strategy','seed','fold']):
        for baseline in ['teacher','current_qfe12','current_ap_fixed']:
            reference=g[g.model==baseline].set_index('compound_id')
            if reference.empty:continue
            for name,m in g.groupby('model'):
                m=m.set_index('compound_id').loc[reference.index]
                row=dict(zip(['strategy','seed','fold'],keys),model=name,baseline=baseline,
                    delta_AP=average_precision_score(m.label,m.score)-average_precision_score(reference.label,reference.score))
                for k in [10,30,100]:
                    delta=top_weights(m.score,k)-top_weights(reference.score,k)
                    row[f'hits_gained@{k}']=float(np.dot(np.maximum(delta,0),m.label))
                    row[f'hits_lost@{k}']=float(np.dot(np.maximum(-delta,0),m.label))
                paired.append(row)
    atomic_csv(root/'paired_fold_deltas.csv',pd.DataFrame(paired))
    # Aggregating predictions across repeats is a third, distinct diagnostic.
    aggregate=all_rows.groupby(['strategy','model','compound_id']).agg(score=('score','mean'),label=('label','first'),motif=('motif','first'),scaffold=('scaffold','first'),repetitions=('seed','nunique')).reset_index()
    rows=[]
    for keys,g in aggregate.groupby(['strategy','model']):
        if len(g)==root_population(root) and g.repetitions.nunique()==1:
            rows.append(dict(strategy=keys[0],model=keys[1],aggregation='mean score/logit across seeds',**metrics(g.label,g.score,g.motif)))
    atomic_csv(root/'aggregated_repeat_metrics.csv',pd.DataFrame(rows))
    if detailed:
        boot=[]
        for strategy,g in aggregate.groupby('strategy'):
            ref=g[g.model=='teacher'].set_index('compound_id')
            if len(ref)!=root_population(root):continue
            for name,m in g.groupby('model'):
                if len(m)!=len(ref):continue
                m=m.set_index('compound_id').loc[ref.index]
                boot.append(dict(strategy=strategy,model=name,baseline='teacher',**paired_group_bootstrap(m.label,m.score,ref.score,m.scaffold)))
        atomic_csv(root/'paired_group_bootstrap.csv',pd.DataFrame(boot))
    named={'Z45723235':10,'Z351264444':16,'Z2479687389':22,'Z2080929654':25,'Z1675240202':28}
    diagnostics=[]
    for keys,g in all_rows.groupby(['strategy','seed','model']):
        if len(g)!=root_population(root):continue
        g=g.copy();g['rank']=g.score.rank(ascending=False,method='average')
        diagnostics.append(g[g.label==1].assign(SDF_Name=lambda x:x.compound_id.map(named)))
    if diagnostics:
        d=pd.concat(diagnostics,ignore_index=True);atomic_csv(root/'positive_ranks.csv',d)
        atomic_csv(root/'five_sdf_diagnostics.csv',d[d.compound_id.isin(named)])
    out='# PGK2 v2 results\n\nExploratory reused dataset; seeds/folds are correlated. AP primary, trapezoidal PR-AUC separate.\n\n'
    out+='Fold means and standard deviations; pooled and across-repeat metrics have separate files. Empty subgroup APs retain explicit state/support.\n\n'
    out+=summary.sort_values(['strategy','AP_mean'],ascending=[True,False]).to_markdown(index=False,floatfmt='.5f')+'\n'
    (root/'REPORT.md').write_text(out)


def root_population(root):
    import json
    return json.loads((Path(root)/'data_manifest.json').read_text())['datasets']['labeled']['rows']
