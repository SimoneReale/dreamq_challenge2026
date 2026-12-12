from copy import deepcopy


def experiments():
    result={}
    def add(name,preset,representation='atom_pair',reduction='pls_residual',mapping='linear',readout='offset',**kw):
        value=dict(id=name,preset=preset,representation=representation,reduction=reduction,map=mapping,readout=readout,
                   components=8,qubits=8,layers=1,penalties=[.01,.1],scales=[0.,.1,.25,.5],quantum=mapping.startswith('qfe'),complexity=2)
        value.update(kw);result[name]=value
    add('teacher','core',representation='teacher',complexity=0)
    add('teacher_margin','core',representation='teacher_margin',complexity=0)
    add('teacher_recalibration','core',representation='motif',reduction='none',readout='recalibration',complexity=1)
    add('current_qfe12','core',representation='current',quantum=True,complexity=1)
    add('current_ap_fixed','core',representation='current_ap',quantum=True,complexity=2)
    for view in ['atom_pair','torsion','morgan2','morgan3']:
        add(view+'_sparse_lr','core',representation=view,reduction='none',readout='standalone_lr')
    for mapping in ['linear','rff','qfe']:
        add('profiles_'+mapping,'core',representation='profiles',mapping=mapping)
        add('ap_pls8_'+mapping,'core',mapping=mapping)
    add('profiles_ap_no_pls_qfe','core',representation='profiles_ap',reduction='none',mapping='qfe')
    add('torsion_pls8_qfe','core',representation='torsion',mapping='qfe')
    add('map4_linear','core',representation='map4_count')
    add('map4_qfe','core',representation='map4_count',mapping='qfe')
    for mapping in ['linear','rff','qfe']:
        add('profiles_'+mapping+'_pairwise','readout_ablation',representation='profiles',mapping=mapping,readout='pairwise')
    add('profiles_qfe_pairwise_top','readout_ablation',representation='profiles',mapping='qfe',readout='pairwise_top',top_weight=3.)
    for name,mapping,kw in [('no_entanglement','qfe',dict(entanglement=False)),('fixed','qfe_fixed',{}),
            ('optimized','qfe',dict(opt_steps=12)),('trig','trig',{}),('poly','poly',{}),
            ('svd','qfe',dict(reduction='svd')),('pls_y','qfe',dict(reduction='pls_y')),
            ('four','qfe',dict(components=4,qubits=4)),('twelve','qfe',dict(components=12,qubits=12)),('two_layers','qfe',dict(layers=2))]:
        add('ap_'+name,'readout_ablation',mapping=mapping,**kw)
    for alpha,beta in [(1.,1.),(.5,1.5),(1.5,.5)]:
        add(f'profiles_tversky_{alpha}_{beta}','extended',representation='profiles',alpha=alpha,beta=beta)
    add('map4c_count','extended',representation='map4c_count')
    add('map4_landmarks','extended',representation='map4_minhash')
    add('map4c_landmarks','extended',representation='map4c_minhash')
    for rep in ['motif','rgroups','rdkit2d','provided:CHEMELEON']:
        add(rep.replace(':','_')+'_linear','extended',representation=rep)
    add('motif_only','extended',representation='motif',reduction='none',readout='standalone_lr')
    add('chemeleon_frozen','extended',representation='chemeleon_frozen')
    add('rdkit2d_ridge','extended',representation='rdkit2d',readout='ridge')
    add('rdkit2d_forest','extended',representation='rdkit2d',readout='forest')
    add('mmp_pairwise','extended',readout='pairwise_mmp')
    add('shared_experts','extended',representation='profiles',shared=True)
    add('profiles_stacking','extended',representation='profiles',readout='stacking')
    add('profiles_gate_constant','extended',representation='profiles',gate='constant')
    add('profiles_gate_support','extended',representation='profiles',gate='support')
    add('fusion_ap_profiles','extended',representation='fusion',members=['ap_pls8_linear','profiles_qfe'],quantum=True)
    add('graph_linear','unlabeled_graph',representation='graph',reduction='none')
    add('graph_diffusion','unlabeled_graph',representation='graph',reduction='none',readout='diffusion',scales=[1.],penalties=[.01])
    add('graph_qfe','unlabeled_graph',representation='graph',reduction='none',mapping='qfe')
    add('geometry_supplied','geometry3d',representation='geometry')
    add('target_scores','geometry3d',representation='target_scores')
    add('coulomb_small','geometry3d',representation='coulomb',enabled=False)
    return result


PRESETS=['audit_smoke','core','readout_ablation','extended','unlabeled_graph','geometry3d']


def requested(presets,ids=None):
    all_models=experiments()
    if ids:
        missing=set(ids)-set(all_models)
        if missing:raise ValueError(f'Unknown experiment IDs: {missing}')
        return [deepcopy(all_models[k]) for k in ids]
    if 'audit_smoke' in presets:return [deepcopy(all_models[k]) for k in ['teacher','profiles_linear','profiles_qfe','ap_pls8_qfe','profiles_qfe_pairwise']]
    return [deepcopy(r) for r in all_models.values() if r['preset'] in presets]
