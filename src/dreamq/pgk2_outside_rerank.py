"""Fixed within-family rank fusion, preserving all reference family slots."""
import numpy as np
from dreamq.pgk2_outside_model import design
from dreamq.pgk2_v2.engine import motif


def rerank(reference,expert,outside,ids,weight=.5):
    reference=np.asarray(reference,float);outside=np.asarray(outside,bool);expert=np.asarray(expert,float);ids=np.asarray(ids,str)
    n=len(reference)
    if reference.shape!=(n,) or outside.shape!=(n,) or ids.shape!=(n,) or len(set(ids))!=n:raise ValueError('Invalid aligned cohort')
    if expert.shape!=(int(outside.sum()),) or not np.isfinite(reference).all() or not np.isfinite(expert).all() or not 0<=weight<=1:raise ValueError('Invalid expert scores or fusion weight')
    order=np.lexsort((ids,-reference));slots=np.flatnonzero(outside[order]);rows=np.flatnonzero(outside)
    if len(rows):
        ref_order=np.lexsort((ids[rows],-reference[rows]));expert_order=np.lexsort((ids[rows],-expert))
        ref_rank=np.empty(len(rows));expert_rank=np.empty(len(rows));ref_rank[ref_order]=np.arange(len(rows));expert_rank[expert_order]=np.arange(len(rows))
        fused=(1-weight)*ref_rank+weight*expert_rank
        chosen=np.lexsort((ids[rows],ref_rank,fused));order[slots]=rows[chosen]
    # Rank utilities give an exact deterministic total order, including tied input scores.
    # They are not calibrated probabilities and must be computed for the complete target cohort.
    scores=np.empty(n,float);scores[order]=-np.arange(1,n+1,dtype=float);return scores


class RankFusionPipeline:
    def __init__(self,outside_pipeline,weight=.5):self.outside_pipeline,self.weight=outside_pipeline,weight
    def score(self,frame,config,ablate_quantum=False):
        reference=self.outside_pipeline.reference.score(frame,config,ablate_quantum);outside=~motif(frame)
        expert=self.outside_pipeline.specialist.score(design(frame[outside],config)) if outside.any() else np.empty(0)
        return rerank(reference,expert,outside,frame.compound_id.to_numpy(),self.weight)
