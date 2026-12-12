from copy import deepcopy
from pathlib import Path
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit

from dreamq.cross_validation import make_splits
from dreamq.utils import digest,file_digest
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.residual_quantum_kernel.checkpoints import completed,mark_complete,atomic_json
from marco.experiments import _dump,_prepare_task
from marco.inputs import input_banks
from .inputs import Vocabulary,subset,MissingPrerequisite
from .profiles import SimilarityProfiles,MinHashLandmarks
from .maps import FeatureTransform
from .readouts import Readout,SmallGate,ScoreFusion
from .chemistry import amide_information,mmp_index,coulomb_spectrum
from .graph import GraphFeatures
from rdkit import Chem

LOG=logging.getLogger(__name__)


def motif(frame):return np.array([amide_information(Chem.MolFromSmiles(s))[0]['both_sides_aromatic'] for s in frame.canonical_smiles],bool)


class Node:
    def __init__(self,ctx,train,valid,seed,source=None):
        self.ctx,self.train,self.valid,self.seed=ctx,np.asarray(train,int),np.asarray(valid,int),int(seed)
        self.source=Path(source) if source else None
        self.key=digest(dict(train=ctx.frame.iloc[self.train].compound_id.tolist(),labels=ctx.y[self.train].tolist(),
            train_structures=ctx.frame.iloc[self.train].structure_id.tolist(),valid_structures=ctx.frame.iloc[self.valid].structure_id.tolist(),
            valid=ctx.frame.iloc[self.valid].compound_id.tolist(),groups=ctx.groups[self.train].tolist(),seed=self.seed,
            teacher=ctx.config['marco']['teacher'],inner_protocol=ctx.config['cv'],source=file_digest(__file__)))
        if set(ctx.groups[self.train])&set(ctx.groups[self.valid]):raise ValueError('Group leakage in node')
    def children(self):
        splits,info=make_splits(self.ctx.y[self.train],self.ctx.groups[self.train],self.ctx.config['cv']['inner_folds'],self.seed,self.ctx.config['cv']['split_attempts'])
        root=self.ctx.root/'nodes'/self.key;root.mkdir(parents=True,exist_ok=True);atomic_json(root/'split.json',info)
        return [Node(self.ctx,self.train[a],self.train[b],self.seed+13*(i+1),self.source/'inner'/str(i) if self.source else None)
                for i,(a,b) in enumerate(splits)]
    def task(self):
        if self.key in self.ctx.tasks:return self.ctx.tasks[self.key]
        if self.source and completed(self.source/'teacher'):
            task=joblib.load(self.source/'teacher/task.joblib')
            if np.array_equal(task['train'],self.train) and np.array_equal(task['valid'],self.valid) and np.array_equal(task['training_labels'],self.ctx.y[self.train]):
                self.ctx.tasks[self.key]=task;return task
        root=self.ctx.root/'teacher'/self.key
        task=_prepare_task(self.train,self.valid,self.ctx.fingerprints,self.ctx.y,self.ctx.groups,self.ctx.config['marco'],self.seed+7919,root)
        self.ctx.tasks[self.key]=task;return task


class Context:
    def __init__(self,frame,config,store,root,strategy='scaffold',pool=None):
        self.frame,self.config,self.store,self.root,self.pool=frame,config,store,Path(root),pool
        self.y=frame.label.to_numpy();self.groups=frame['scaffold' if strategy=='scaffold' else 'structure_id'].to_numpy()
        self.fingerprints,self.legacy_banks,_=input_banks(frame,config)
        self.tasks={};self.packs={};self.raw={};self.models={}
    def bank(self,name,rows):
        if name not in self.raw:self.raw[name]=self.store.get(self.frame,name)
        return subset(self.raw[name],rows)


class Representation:
    def __init__(self,spec):self.spec=dict(spec);self.kind=spec['representation'];self.audit={}
    def fit_reference(self,node):
        ctx=node.ctx;frame=ctx.frame.iloc[node.train];self.fit_ids=frame.compound_id.tolist();self.fit_groups=ctx.groups[node.train].tolist()
        if self.kind.startswith('profiles'):
            self.views=['atom_pair'] if self.kind=='profiles_ap' else ['morgan2','atom_pair','torsion']
            banks={name:ctx.bank(name,node.train) for name in self.views}
            self.reference=SimilarityProfiles(self.views,self.spec.get('alpha',1.),self.spec.get('beta',1.),seed=node.seed).fit(
                banks,ctx.y[node.train],frame.compound_id,ctx.groups[node.train])
            self.audit=self.reference.audit
        elif self.kind=='graph':
            self.views=['morgan2','atom_pair'];budget=ctx.config['v2']['graph_nodes']
            active=node.train[ctx.y[node.train]==1];negative=node.train[ctx.y[node.train]==0]
            chosen=np.r_[active,np.random.default_rng(node.seed).choice(negative,min(len(negative),max(0,budget-len(active))),replace=False)]
            outside=ctx.pool
            if outside is None:raise MissingPrerequisite('Permitted external unlabeled pool required')
            outside=outside.sample(n=min(ctx.config['v2']['graph_pool'],len(outside)),random_state=node.seed)
            graph_frame=pd.concat([ctx.frame.iloc[chosen],outside],ignore_index=True)
            banks={name:ctx.store.get(graph_frame,name) for name in self.views}
            labels=np.r_[ctx.y[chosen],np.full(len(outside),-1)]
            mask=np.r_[np.ones(len(chosen),bool),np.zeros(len(outside),bool)]
            self.reference=GraphFeatures(self.views,node.seed,transductive=ctx.config['v2'].get('transductive',False),**ctx.config['v2'].get('graph_parameters',{})).fit(
                banks,labels,graph_frame.compound_id,graph_frame.structure_id,mask)
            self.audit=self.reference.audit
        elif self.kind in ['map4_minhash','map4c_minhash']:
            self.reference=MinHashLandmarks(seed=node.seed).fit(ctx.bank(self.kind,node.train))
        elif self.kind=='chemeleon_frozen':
            from .adapters import FrozenInference
            options=ctx.config['v2'].get('frozen_chemeleon')
            if not options or not Path(options['checkpoint']).is_file():raise MissingPrerequisite('Frozen CheMeleon checkpoint and encoder version required')
            self.encoder=FrozenInference(options['checkpoint'],'dreamq.pgk2_v2.adapters:chemeleon_checkpoint_inference',options['version'])
        elif self.kind in ['atom_pair','torsion','morgan2','morgan3']:
            self.vocabulary=Vocabulary(max_features=ctx.config['v2']['vocabulary']).fit(ctx.bank(self.kind,node.train))
        elif self.kind=='coulomb':
            if not ctx.config['v2'].get('conformers_enabled',False):raise MissingPrerequisite('Conformer generation disabled by default')
        elif self.kind in ['geometry','target_scores']:
            from .adapters import supplied_geometry,target_descriptors
            value=ctx.config['v2'].get(self.kind)
            if not value:raise MissingPrerequisite(self.kind+' descriptors/provenance missing')
            if self.kind=='geometry':ids,matrix=supplied_geometry(value['path'],value['columns'])
            else:ids,matrix,_=target_descriptors(value['path'],value['provenance'])
            self.external=dict(zip(ids,matrix))
        else:ctx.bank(self.kind,node.train)
        return self
    def transform(self,frame,store):
        if self.kind=='chemeleon_frozen':
            values,self.audit=self.encoder.transform(frame);return values
        if self.kind.startswith('profiles'):return self.reference.transform({v:store.get(frame,v) for v in self.views})
        if self.kind=='graph':return self.reference.transform({v:store.get(frame,v) for v in self.views},frame.structure_id)
        if self.kind in ['map4_minhash','map4c_minhash']:return self.reference.transform(store.get(frame,self.kind))
        if self.kind in ['atom_pair','torsion','morgan2','morgan3']:return self.vocabulary.transform(store.get(frame,self.kind))
        if self.kind in ['geometry','target_scores']:
            missing=set(frame.compound_id)-self.external.keys()
            if missing:raise MissingPrerequisite(f'{self.kind}: {len(missing)} feature IDs missing')
            return np.array([self.external[x] for x in frame.compound_id])
        if self.kind=='coulomb':return np.array([coulomb_spectrum(s,seed=2055) for s in frame.canonical_smiles])
        X=store.get(frame,self.kind)
        if self.kind.endswith('_count'):
            X=sparse.csr_matrix(X,dtype=float);X.data=np.log1p(X.data)
        return X


class FeaturePack:
    def __init__(self,representation,transform,audit):self.representation,self.transform,self.audit=representation,transform,audit
    def query(self,frame,store):return self.transform.transform(self.representation.transform(frame,store))


def feature_pack(node,spec):
    ctx=node.ctx
    feature_spec={k:v for k,v in spec.items() if k not in ['id','preset','readout','penalties','scales','complexity','shared','gate','top_weight']}
    key=digest(dict(node=node.key,spec=feature_spec,map_source=file_digest(Path(__file__).with_name('maps.py')),
                    input_source=file_digest(Path(__file__).with_name('inputs.py'))))
    if key in ctx.packs:return ctx.packs[key]
    directory=ctx.root/'transforms'/key;directory.mkdir(parents=True,exist_ok=True)
    if completed(directory):pack,X=joblib.load(directory/'pack.joblib')
    else:
        began=time.monotonic()
        representation=Representation(spec).fit_reference(node)
        if spec['representation'].startswith('profiles') or spec['representation']=='graph':
            result=None;audit=[];positions={int(v):i for i,v in enumerate(node.train)}
            for child in node.children():
                fitted=Representation(spec).fit_reference(child)
                values=fitted.transform(ctx.frame.iloc[child.valid],ctx.store)
                if result is None:result=np.full((len(node.train),values.shape[1]),np.nan)
                result[[positions[int(i)] for i in child.valid]]=values
                assert set(fitted.fit_ids).isdisjoint(ctx.frame.iloc[child.valid].compound_id)
                audit.append(dict(train=child.train,valid=child.valid,references=fitted.audit))
            if not np.isfinite(result).all():raise ValueError('Incomplete cross-fitted supervised feature matrix')
            raw=result
        else:raw=representation.transform(ctx.frame.iloc[node.train],ctx.store);audit=[]
        representation_seconds=time.monotonic()-began;task=node.task();began=time.monotonic()
        transform=FeatureTransform(spec,node.seed,ctx.config['v2']['device']).fit(raw,ctx.y[node.train],task['cross_fit'].probabilities)
        X=transform.transform(raw)
        pack=FeaturePack(representation,transform,dict(train=node.train,valid=node.valid,fit_ids=ctx.frame.iloc[node.train].compound_id.tolist(),
            supervised_feature_oof=audit,query_reference_audit=representation.audit,transform=transform.audit,
            representation_seconds=representation_seconds,compression_and_map_seconds=time.monotonic()-began,
            feature_names=getattr(getattr(representation,'reference',None),'names',None)))
        _dump(directory/'pack.joblib',(pack,X));atomic_json(directory/'audit.json',pack.audit)
        mark_complete(directory,['pack.joblib','audit.json'])
    ctx.packs[key]=(pack,X);return pack,X


class Predictor:
    def __init__(self,teacher,pack,head,spec,legacy=None,ap_head=None):
        self.teacher,self.pack,self.head,self.spec,self.legacy,self.ap_head=teacher,pack,head,dict(spec),legacy,ap_head
        self.gate=None;self.members=None
    def score(self,frame,store,scale=1.,ablate_quantum=False):
        self.last_gate=None
        from marco.inputs import input_banks
        fp,banks,_=input_banks(frame,store.config)
        p=self.teacher.predict_proba(fp);offset=clipped_logit(p);kind=self.spec['representation']
        if kind=='teacher':return offset
        if kind=='teacher_margin':return self.teacher.decision_function(fp)
        if kind.startswith('current'):
            baseline=self.legacy.predict_proba(fp,banks['pharm2d'])[:,1]
            if ablate_quantum:
                # Mask only explicit QFE coordinates in the readout; retain PLS.
                if self.legacy.corrector is not None and self.legacy.scale!=0:
                    x=self.legacy.transformer.transform(banks['pharm2d']);x[:,12:]=0
                    baseline=expit(offset+self.legacy.scale*self.legacy.corrector.correction(x))
            if self.ap_head is None:return clipped_logit(baseline)
            raw=folded_ap(frame)
            return clipped_logit(baseline)+scale*self.ap_head.correction(raw)
        if self.members is not None:
            deltas=np.column_stack([m.score(frame,store,scale=.25,ablate_quantum=ablate_quantum)-offset for m in self.members])
            return offset+scale*(deltas@self.fusion.weights)
        if self.spec['readout']=='diffusion':
            raw=self.pack.representation.transform(frame,store)
            return raw[:,2::4].mean(axis=1)
        values=self.pack.query(frame,store)
        if ablate_quantum and self.spec.get('quantum'):values=np.zeros_like(values)
        score=self.head.score(values,offset,motif(frame),scale=scale)
        if self.gate is not None:
            correction=score-offset;support=np.column_stack([np.abs(offset),np.abs(correction)])
            self.last_gate=self.gate.transform(support)
            score=offset+self.last_gate*correction
        return score
    def active_quantum(self,scale=1.):
        if self.spec['representation'].startswith('current'):
            return bool(self.legacy.scale!=0 and self.legacy.corrector is not None)
        if self.members is not None:return scale!=0 and any(m.active_quantum(.25) for m in self.members)
        return bool(self.spec.get('quantum') and scale!=0 and not getattr(self.head,'zero',False))


def folded_ap(frame):
    from rdkit.Chem import rdFingerprintGenerator as F
    from sklearn.preprocessing import normalize
    g=F.GetAtomPairGenerator(fpSize=4096,includeChirality=True,use2D=True);indices=[];values=[];ptr=[0]
    for s in frame.canonical_smiles:
        for i,v in sorted(g.GetCountFingerprint(Chem.MolFromSmiles(s)).GetNonzeroElements().items()):indices.append(i);values.append(np.log1p(v))
        ptr.append(len(values))
    return normalize(sparse.csr_matrix((values,indices,ptr),shape=(len(frame),4096))).tocsr()


def legacy_model(node):
    if node.source and completed(node.source/'base_model'):
        a=json.loads((node.source/'base_model/audit.json').read_text())
        if np.array_equal(a['train'],node.train) and np.array_equal(a['valid'],node.valid):return joblib.load(node.source/'base_model/model.joblib')
    from dreamq.branch_models import BranchStudy
    ctx=node.ctx
    study=BranchStudy(ctx.frame,ctx.fingerprints,ctx.legacy_banks['pharm2d'],dict(family='pharm2d',budget=2048,name='pharm2d_2048'),ctx.groups,ctx.config)
    return study.node(node.train,node.valid,node.seed,ctx.root/'legacy'/node.key).base_model()


def fit(node,spec,penalty=.01):
    ctx=node.ctx;key=digest(dict(node=node.key,spec=spec,penalty=penalty))
    if key in ctx.models:return ctx.models[key]
    directory=ctx.root/'heads'/key;directory.mkdir(parents=True,exist_ok=True)
    # Store only compact heads; reusable transforms and teacher have separate caches.
    task=node.task();teacher=task['cross_fit'].teacher;kind=spec['representation']
    if kind in ['teacher','teacher_margin']:
        return Predictor(teacher,None,None,spec)
    if kind.startswith('current'):
        base=legacy_model(node);head=None
        if kind=='current_ap':
            from dreamq.branch_models import SparseOffsetLogistic
            if node.source and completed(node.source/'base_oof'):
                with np.load(node.source/'base_oof/predictions.npz') as data:
                    np.testing.assert_array_equal(data['row_index'],node.train);oof=data['probability']
            else:
                positions={int(r):i for i,r in enumerate(node.train)};oof=np.full(len(node.train),np.nan)
                for child in node.children():
                    model=legacy_model(child);p=model.predict_proba(ctx.fingerprints[child.valid],ctx.legacy_banks['pharm2d'][child.valid])[:,1]
                    oof[[positions[int(r)] for r in child.valid]]=p
            head=SparseOffsetLogistic(penalty).fit(folded_ap(ctx.frame.iloc[node.train]),ctx.y[node.train],clipped_logit(oof))
        model=Predictor(teacher,None,None,spec,base,head);ctx.models[key]=model;return model
    if kind=='fusion':
        from .registry import experiments
        members=[experiments()[name] for name in spec['members']];corrections=np.zeros((len(node.train),len(members)));offset=np.zeros(len(node.train));positions={int(r):i for i,r in enumerate(node.train)}
        for child in node.children():
            frame=ctx.frame.iloc[child.valid];ct=child.task();o=clipped_logit(ct['valid_probability']);pos=[positions[int(r)] for r in child.valid];offset[pos]=o
            for j,s in enumerate(members):corrections[pos,j]=fit(child,s,penalty).score(frame,ctx.store,scale=.25)-o
        model=Predictor(teacher,None,None,spec);model.members=[fit(node,s,penalty) for s in members]
        model.fusion=ScoreFusion().fit(corrections,offset,ctx.y[node.train]);ctx.models[key]=model;return model
    pack,X=feature_pack(node,spec)
    if completed(directory):head=joblib.load(directory/'head.joblib')
    else:
        head=Readout(spec['readout'],penalty,node.seed,spec.get('shared',False))
        pair_indices=None
        if spec['readout']=='pairwise_mmp':
            rows=mmp_index(ctx.frame.iloc[node.train].canonical_smiles,ctx.frame.iloc[node.train].compound_id.to_numpy(),ctx.y[node.train])
            pair_indices=np.array([[r['positive'],r['negative']] for r in rows],int).reshape(-1,2)
            atomic_json(directory/'mmp_report.json',dict(backend='RDKit rdMMPA single-cut',discordant_pairs=rows,continuous_cliffs=False))
        head.fit(X,ctx.y[node.train],clipped_logit(task['cross_fit'].probabilities),task['cross_fit'].folds,motif(ctx.frame.iloc[node.train]),
                 pairs=pair_indices,top_weight=spec.get('top_weight',1.),groups=ctx.groups[node.train])
        _dump(directory/'head.joblib',head);atomic_json(directory/'audit.json',dict(train=node.train,valid=node.valid,training_ids=ctx.frame.iloc[node.train].compound_id.tolist(),
            readout=head.audit,spec=spec,penalty=penalty,offset='teacher OOF with nested group-safe calibration'))
        mark_complete(directory,['head.joblib','audit.json'])
    model=Predictor(teacher,pack,head,spec)
    if spec.get('gate'):
        child_spec=dict(spec);child_spec.pop('gate');child_spec['id']=spec['id']+'_ungated'
        positions={int(r):i for i,r in enumerate(node.train)};offset=np.zeros(len(node.train));delta=offset.copy()
        lineage=[]
        for child in node.children():
            child_model=fit(child,child_spec,penalty);pos=[positions[int(r)] for r in child.valid]
            o=clipped_logit(child.task()['valid_probability']);offset[pos]=o
            delta[pos]=child_model.score(ctx.frame.iloc[child.valid],ctx.store,scale=1.)-o
            lineage.append(dict(train=child.train,valid=child.valid,entire_branch_crossfitted=True))
        support=np.column_stack([np.abs(offset),np.abs(delta)])
        model.gate=SmallGate(constant=spec['gate']=='constant').fit(support,delta,offset,ctx.y[node.train])
        atomic_json(directory/'gate_audit.json',dict(folds=lineage,features=['teacher_confidence','branch_disagreement'],penalty=10.))
    ctx.models[key]=model;return model
