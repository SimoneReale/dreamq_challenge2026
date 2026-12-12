"""Compare a QFE12 residual pipeline with Atom-Pair and Morgan3 branches."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import fcntl
import json
import logging
import resource
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss
from threadpoolctl import threadpool_limits

from dreamq.branch_models import BranchStudy, SparseOffsetLogistic, BranchPredictor, molecular_branch_inputs
from dreamq.cross_validation import fold_assignments
from dreamq.residual_quantum_kernel.checkpoints import atomic_json, atomic_csv, completed, mark_complete
from dreamq.residual_quantum_kernel.data import load_labeled
from dreamq.residual_quantum_kernel.run_experiment import development_subset
from dreamq.residual_quantum_kernel.splits import groups_for
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.utils import digest, file_digest, versions
from marco.config import load_config, check_dependencies
from marco.inputs import input_banks
from marco.experiments import _dump
from marco.reporting import metrics

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(ZoneInfo('Europe/Zagreb')).isoformat(timespec='seconds')


def require_resources(root, config):
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:')))/1024**2
    disk = shutil.disk_usage(root).free/1024**3
    if available < config['branches']['minimum_ram_gib'] or disk < config['branches']['minimum_free_gib']:
        raise RuntimeError(f'Resource floor: RAM available={available:.2f} GiB; disk={disk:.2f} GiB')
    return dict(ram_available_gib=available, disk_available_gib=disk)


def freeze(root, config, frame):
    sources = {str(p.relative_to(ROOT)):file_digest(p) for base in [ROOT/'src', ROOT/'marco_new']
               for p in sorted(base.rglob('*.py'))}
    signature_data = dict(config=config, sources=sources, versions=versions(),
        labeled_sha256=file_digest(Path(config['data_dir'])/config['data']['labeled']['file']),
        population=frame[['compound_id','structure_id','label']].values.tolist())
    signature = digest(signature_data)
    path = root/'plan.json'
    if path.exists():
        if json.loads(path.read_text())['signature'] != signature:
            raise ValueError('Frozen code/config/data/version changed: choose a different --output')
    else:
        atomic_json(path, dict(signature=signature, started_at=now(), **signature_data))
    return signature


def prepare_offsets(node):
    """Both branches share exactly the same complete-pipeline OOF offsets."""
    directory = node.directory/'branch_offsets'
    if completed(directory):
        with np.load(directory/'offsets.npz') as data:
            if not np.array_equal(data['train'], node.train) or not np.array_equal(data['valid'], node.valid):
                raise ValueError('Branch offset rows changed')
            return data['train_probability'], data['valid_probability']
    node.s.reserve(directory)
    model = node.base_model()
    valid_p = model.predict_proba(node.s.fingerprints[node.valid], node.s.X[node.valid])[:, 1]
    train_p = node.base_oof()
    np.savez_compressed(directory/'offsets.npz', train=node.train, valid=node.valid,
                        train_probability=train_p, valid_probability=valid_p)
    atomic_json(directory/'audit.json', dict(train=node.train, valid=node.valid,
        training_offset='OOF of the entire tuned base, including PLS/QFE and head selection',
        base_oof=str(node.directory/'base_oof'), base_model=str(node.directory/'base_model')))
    mark_complete(directory, ['offsets.npz', 'audit.json'])
    return train_p, valid_p


def choose_record(candidates):
    return min(candidates, key=lambda r:(-r['inner_AP'], r['inner_log_loss'], r['scale'], -r['regularization']))


def tune_branch(node, kind, X, settings):
    directory = node.directory/'branch_tuning'/kind
    if completed(directory):
        return json.loads((directory/'selection.json').read_text())
    node.s.reserve(directory)
    children = node.children()
    # Labels of node.valid are never accessed; each child retunes its own base.
    offsets = [prepare_offsets(child) for child in children]
    baselines = [float(average_precision_score(node.s.y[c.valid], p[1])) for c,p in zip(children, offsets)]
    candidates, predictions = [], {}
    for penalty in settings['regularization']:
        pieces = []
        for i, (child, (train_p, valid_p)) in enumerate(zip(children, offsets)):
            cache = directory/f'penalty_{penalty:g}'/f'inner_{i}'
            if not completed(cache):
                node.s.reserve(cache)
                head = SparseOffsetLogistic(penalty).fit(X[child.train], node.s.y[child.train], clipped_logit(train_p))
                correction = head.correction(X[child.valid])
                np.savez_compressed(cache/'correction.npz', row_index=child.valid, correction=correction)
                atomic_json(cache/'audit.json', dict(train=child.train, valid=child.valid,
                    offset_directory=str(child.directory/'branch_offsets'), optimization=head.optimization_))
                mark_complete(cache, ['correction.npz', 'audit.json'])
            with np.load(cache/'correction.npz') as data:
                if not np.array_equal(data['row_index'], child.valid):
                    raise ValueError('Candidate correction rows mismatch')
                pieces.append(data['correction'])
        for scale in settings['scales']:
            aps, losses, rows = [], [], []
            for fold, (child, (_, baseline), correction) in enumerate(zip(children, offsets, pieces)):
                p = baseline.copy() if scale == 0 else expit(clipped_logit(baseline)+scale*correction)
                target = node.s.y[child.valid]
                aps.append(float(average_precision_score(target, p)))
                losses.append(float(log_loss(target, p, labels=[0,1])))
                rows.extend(dict(row_index=int(i), inner_fold=fold, label=int(y),
                    baseline=float(b), probability=float(v)) for i,y,b,v in zip(child.valid, target, baseline, p))
            record = dict(kind=kind, regularization=float(penalty), scale=float(scale),
                inner_AP=float(np.mean(aps)), inner_log_loss=float(np.mean(losses)), fold_AP=aps,
                base_fold_AP=baselines, mean_delta_AP=float(np.mean(aps)-np.mean(baselines)))
            candidates.append(record)
            predictions[(penalty, scale)] = rows
    selected = choose_record(candidates)
    atomic_json(directory/'selection.json', selected)
    atomic_json(directory/'candidates.json', candidates)
    atomic_csv(directory/'inner_predictions.csv.gz', pd.DataFrame(predictions[(selected['regularization'], selected['scale'])]), compression='gzip')
    mark_complete(directory, ['selection.json', 'candidates.json', 'inner_predictions.csv.gz'])
    return selected


def evaluate_partition(node, inputs, seed, strategy, fold, directory):
    if completed(directory):
        return
    node.s.reserve(directory)
    children = node.children()
    # Populate once for both branches and for the final branch training offset.
    for child in children:
        prepare_offsets(child)
    selected = {kind:tune_branch(node, kind, X, node.s.config['branches']) for kind,X in inputs.items()}
    train_p, base_p = prepare_offsets(node)
    base = node.base_model()
    teacher_p = node.task()['valid_probability']
    scores = {'teacher':teacher_p, 'base_qfe12':base_p}
    for kind, X in inputs.items():
        record = selected[kind]
        head = None
        if record['scale'] != 0:
            head = SparseOffsetLogistic(record['regularization']).fit(X[node.train], node.s.y[node.train], clipped_logit(train_p))
        model = BranchPredictor(base, head, record['scale'], kind)
        score = model.predict_proba(node.s.fingerprints[node.valid], node.s.X[node.valid], X[node.valid])[:, 1]
        name = f'base_plus_{kind}'
        scores[name] = score
        _dump(directory/f'{kind}_head.joblib', head)
    _dump(directory/'base_model.joblib', base)
    atomic_json(directory/'selections.json', selected)
    rows = pd.concat([pd.DataFrame(dict(row_index=node.valid,
        compound_id=node.s.frame.iloc[node.valid].compound_id.to_numpy(),
        structure_id=node.s.frame.iloc[node.valid].structure_id.to_numpy(),
        scaffold=node.s.frame.iloc[node.valid].scaffold.to_numpy(), label=node.s.y[node.valid],
        seed=seed, strategy=strategy, fold=fold, model=name, score=p)) for name,p in scores.items()], ignore_index=True)
    atomic_csv(directory/'predictions.csv.gz', rows, compression='gzip')
    atomic_json(directory/'audit.json', dict(train=node.train, valid=node.valid,
        pipeline_node=str(node.directory), baseline='complete tuned QA_concat pipeline',
        final_branch_training_offsets=str(node.directory/'base_oof'),
        inner_nodes=[str(c.directory) for c in children],
        maximum_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, finished_at=now()))
    mark_complete(directory, ['base_model.joblib', 'selections.json', 'predictions.csv.gz', 'audit.json',
                             *[f'{kind}_head.joblib' for kind in inputs]])


def summarize(root, expected_rows, total_folds):
    frames = [pd.read_csv(p) for p in sorted(root.glob('evaluation/seed_*/*/fold_*/predictions.csv.gz')) if completed(p.parent)]
    if not frames:
        return 0
    predictions = pd.concat(frames, ignore_index=True)
    metric_names = ['AP','PR_AUC','ROC_AUC','hits@10','hits@30','hits@50','hits@100']
    folds, pooled, ranks = [], [], []
    for keys, group in predictions.groupby(['seed','strategy','fold','model']):
        folds.append(dict(zip(['seed','strategy','fold','model'],keys), **metrics(group.label.to_numpy(),group.score.to_numpy(),[10,30,50,100])))
        positive = group[group.label.eq(1)]
        ranks.extend(dict(seed=keys[0],strategy=keys[1],fold=keys[2],model=keys[3],compound_id=row.compound_id,
            rank=float((group.score>row.score).sum()+1+(group.score.eq(row.score).sum()-1)/2)) for row in positive.itertuples())
    for keys, group in predictions.groupby(['seed','strategy','model']):
        if len(group) == expected_rows and group.row_index.nunique() == expected_rows:
            pooled.append(dict(zip(['seed','strategy','model'],keys), **metrics(group.label.to_numpy(),group.score.to_numpy(),[10,30,50,100])))
    table = pd.DataFrame(folds)
    atomic_csv(root/'fold_metrics.csv', table)
    atomic_csv(root/'positive_ranks.csv', pd.DataFrame(ranks))
    atomic_csv(root/'pooled_seed_metrics.csv', pd.DataFrame(pooled))
    means = table.groupby(['strategy','model'])[metric_names].mean().reset_index()
    atomic_csv(root/'summary.csv', means)
    base = table[table.model.eq('base_qfe12')][['seed','strategy','fold',*metric_names]]
    paired = table.merge(base,on=['seed','strategy','fold'],suffixes=('','_base'))
    for metric in metric_names:
        paired['delta_'+metric] = paired[metric]-paired[metric+'_base']
    atomic_csv(root/'paired_fold_deltas.csv', paired)
    atomic_csv(root/'paired_seed_deltas.csv',paired.groupby(['seed','strategy','model'])[['delta_'+c for c in metric_names]].mean().reset_index())
    done = len(table[['seed','strategy','fold']].drop_duplicates())
    (root/'REPORT.md').write_text('# Residual branches on PLS12/QFE12\n\n'
        f'Completed outer folds: {done}/{total_folds}. Updated: {now()}.\n\n'
        'Exploratory reused dataset; seeds/folds are correlated. Main table: mean within-fold metrics; pooled metrics exported separately. '
        'New offsets cross-fit the entire tuned base pipeline; scale zero equals base exactly.\n\n'+means.to_markdown(index=False,floatfmt='.6f')+'\n')
    return done


def run(config, check=False):
    root = Path(config['artifact_dir']); root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as lock, threadpool_limits(limits=config['threads']):
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_dependencies(config['marco'])
        resources = require_resources(root,config)
        frame = development_subset(load_labeled(config),config['marco']['max_samples'],config['seed'])
        signature = freeze(root,config,frame)
        if completed(root):
            print('Run already complete');return
        atomic_csv(root/'population.csv',frame)
        jobs=[]
        for seed in config['marco']['seeds']:
            local=deepcopy(config);local['seed']=seed
            for strategy in config['cv']['strategies']:
                assignments,info,fold_signature=fold_assignments(frame,strategy,local,root/'folds'/f'seed_{seed}')
                for fold,group in assignments.groupby('fold'):
                    valid=group.row_index.to_numpy();train=np.setdiff1d(np.arange(len(frame)),valid)
                    jobs.append((seed,strategy,int(fold),train,valid))
        atomic_json(root/'protocol.json',dict(signature=signature,created_at=now(),resources=resources,
            population=len(frame),positives=int(frame.label.sum()),total_folds=len(jobs),
            baseline='teacher Morgan2 + Pharm2D/PLS12 residual + aligned QFE12 concat + tuned offset logistic',
            branch_training='OOF of complete tuned baseline inside each permitted training partition',
            selection='Inner mean AP, logloss, smaller scale, stronger penalty',
            representations=config['branches'],development=config['marco']['max_samples'] is not None))
        if check:
            print(json.dumps(dict(rows=len(frame),positives=int(frame.label.sum()),folds=len(jobs),resources=resources),indent=2)); return
        atomic_json(root/'status.json',dict(state='features',updated_at=now(),total_folds=len(jobs)))
        inputs=molecular_branch_inputs(frame,config['branches'],config['cache_dir'])
        fingerprints,banks,metadata=input_banks(frame,config)
        atomic_json(root/'inputs.json',dict(pharma=metadata,branch_shapes={k:list(v.shape) for k,v in inputs.items()}))
        started=time.monotonic()
        for seed,strategy,fold,train,valid in jobs:
            directory=root/'evaluation'/f'seed_{seed}'/strategy/f'fold_{fold}'
            if completed(directory):continue
            require_resources(root,config)
            atomic_json(root/'status.json',dict(state='running',seed=seed,strategy=strategy,fold=fold,
                total_folds=len(jobs),updated_at=now(),elapsed_seconds=time.monotonic()-started))
            LOG.info('START seed=%d strategy=%s fold=%d',seed,strategy,fold)
            study=BranchStudy(frame,fingerprints,banks['pharm2d'],dict(family='pharm2d',budget=2048,name='pharm2d_2048'),groups_for(frame,strategy),config)
            node=study.node(train,valid,seed+97*fold,root/'nodes'/f'seed_{seed}'/strategy/f'fold_{fold}')
            evaluate_partition(node,inputs,seed,strategy,fold,directory)
            done=summarize(root,len(frame),len(jobs))
            LOG.info('DONE %d/%d folds; RSS peak %.0f MiB',done,len(jobs),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        done=summarize(root,len(frame),len(jobs))
        atomic_json(root/'status.json',dict(state='complete',finished_at=now(),completed_folds=done,total_folds=len(jobs),
            elapsed_seconds=time.monotonic()-started,max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
        mark_complete(root,['plan.json','protocol.json','population.csv','fold_metrics.csv','summary.csv','paired_fold_deltas.csv',
                            'paired_seed_deltas.csv','pooled_seed_metrics.csv','positive_ranks.csv','status.json'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/residual_branches.yaml')
    parser.add_argument('--output');parser.add_argument('--smoke',action='store_true');parser.add_argument('--check',action='store_true')
    args=parser.parse_args();config=load_config(args.config)
    if args.output:config['artifact_dir']=str(Path(args.output).resolve())
    if args.smoke:
        if not args.output:raise ValueError('Smoke requires separate --output')
        config['marco']['seeds']=[2055];config['marco']['max_samples']=240
        config['marco']['alignment_samples']=64;config['marco']['diagnostic_samples']=32
        config['branches']['minimum_ram_gib']=2.
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    logging.getLogger('qiskit').setLevel(logging.WARNING)
    try:run(config,args.check)
    except BlockingIOError:
        LOG.error('Another process owns this output directory');raise
    except Exception as error:
        root=Path(config['artifact_dir']);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',time=now(),error=repr(error)))
        LOG.exception('Stopped; checkpoints retained');raise


if __name__=='__main__':main()
