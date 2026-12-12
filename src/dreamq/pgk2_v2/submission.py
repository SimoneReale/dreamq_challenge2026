"""Local challenge ranking, with deterministic label-independent ties."""
import numpy as np
import pandas as pd


def rank_submission(ids,scores,without_quantum):
    ids=list(ids);scores=np.asarray(scores,float);without_quantum=np.asarray(without_quantum,float)
    if len(ids)!=300 or len(set(ids))!=300 or not all(isinstance(x,str) and x.strip()==x and x for x in ids):
        raise ValueError('Official 300 unique string leaderboard IDs required')
    if scores.shape!=(300,) or without_quantum.shape!=(300,) or not np.isfinite(scores).all() or not np.isfinite(without_quantum).all():
        raise ValueError('Exactly 300 finite predictions required')
    prediction=pd.DataFrame(dict(CatalogID=ids,Score=scores,Score_without_quantum=without_quantum))
    ranking=prediction.sort_values(['Score','CatalogID'],ascending=[False,True],kind='stable').copy()
    top=ranking.CatalogID.head(30).tolist()
    prediction['Binding_Prediction']=(prediction.Score>=0).astype(int)
    prediction['Sel_30']=prediction.CatalogID.isin(top).astype(int)
    return prediction,ranking,top
