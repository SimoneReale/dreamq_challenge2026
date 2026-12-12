"""Run isolated nested RA-QKL ablations: python -m ...run_experiment --config ..."""
from copy import deepcopy
from pathlib import Path
import argparse
import json
import logging
import subprocess
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from dreamq.utils import seed_all, versions, write_json, file_digest, digest
from .config import load_config
from .data import load_labeled, synthetic_frame
from .descriptors import molecular_inputs
from .representations import representation_inputs
from .checkpoints import atomic_json, atomic_csv, completed, mark_complete
from .diagnostics import kernel_diagnostics
from .evaluation import metrics, export_results, plot_training
from .projected_kernel import rbf
from .splits import fold_assignments, groups_for
from .selection import select_kernel_settings, select_correction_scale
from .teacher import cross_fit, clipped_logit
from .tanimoto import tanimoto_kernel
from .training import prepare_tasks, new_feature_map, train_alignment, train_bilevel, refit_correction, tensor

LOG = logging.getLogger(__name__)


def development_subset(frame, maximum, seed):
    if maximum is None or len(frame) <= maximum:
        return frame
    # Retain scarce hits for a runnable development experiment, not a prevalence estimate.
    positives = frame.index[frame.label==1].to_numpy()
    negatives = frame.index[frame.label==0].to_numpy()
    if maximum <= len(positives):
        raise ValueError("Development max_samples must exceed the number of hits")
    selected = np.sort(np.concatenate([positives,np.random.default_rng(seed).choice(negatives,maximum-len(positives),replace=False)]))
    return frame.iloc[selected].reset_index(drop=True)


def run(config):
    seed_all(config["seed"],config["threads"])
    settings = deepcopy(config["ra_qkl"])
    settings["meta_folds"] = config["cv"]["inner_folds"]
    # M0 is always evaluated, ensuring every model has a paired teacher reference.
    models = ["M0"]+[m for m in settings["models"] if m != "M0"]
    frame = synthetic_frame() if settings["synthetic"] else load_labeled(config)
    frame = development_subset(frame,settings["max_samples"],config["seed"])
    fingerprints, compact = molecular_inputs(frame,config)
    descriptors, representation_info = representation_inputs(frame,config,compact)
    settings['teacher_cache_dir'] = str(Path(config['cache_dir'])/'ra_qkl'/'teachers')
    y = frame.label.to_numpy()
    root = Path(config["artifact_dir"])
    root.mkdir(parents=True,exist_ok=True)
    try:
        commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    except (subprocess.CalledProcessError,FileNotFoundError):
        commit = None
    source = Path(config["data_dir"])/config["data"]["labeled"]["file"]
    package_sources = sorted(Path(__file__).parent.glob("*.py"))
    package_sources += [Path(__file__).parents[1]/name for name in
                        ["data.py","features.py","cross_validation.py","metrics.py","model_zoo.py","utils.py","embedding_data.py"]]
    provenance = {"source_hashes": {str(path.relative_to(Path(__file__).parents[3])):file_digest(path) for path in package_sources},
                  "config":config,"versions":versions(),"git_commit":commit,"seed":config["seed"],
                  "representation":representation_info,"rows":len(frame),"positives":int(y.sum()),"development":settings["synthetic"] or settings["max_samples"] is not None,
                  "source_sha256":None if settings["synthetic"] else file_digest(source),
                  "teacher_calibration":f"group-OOF SVM margins + training-only {settings['calibration_strategy']} calibration",
                  "protocol":"Repository grouped folds, explicit RA-QKL 3-fold/one repetition preset; existing experiments untouched",
                  "bilevel_approximation":"Fixed finite unrolled SGD steps, optional proportional inner/meta subsampling",
                  "probability_status":"Sigmoid outputs assessed with held-out Brier/reliability; no claim of calibrated combined probabilities",
                  "dataset_signature":digest(frame[["compound_id","structure_id","label"]].values.tolist())}
    provenance_path = root/"provenance.json"
    if provenance_path.exists():
        previous = json.loads(provenance_path.read_text())
        if (previous["config"] != config or previous["dataset_signature"] != provenance["dataset_signature"]
                or previous.get("source_hashes") != provenance["source_hashes"]):
            raise ValueError("Output directory belongs to a different experiment; configure a new artifact_dir")
    atomic_json(provenance_path,provenance)
    if settings.get('resume') and completed(root):
        LOG.info('Resuming completed experiment %s',root)
        return pd.read_csv(root/'results.csv')
    all_tables = []
    for strategy in config["cv"]["strategies"]:
        directory = root/strategy
        directory.mkdir(exist_ok=True)
        # Reuse exact repository persisted-fold format and signatures.
        assignments, split_info, signature = fold_assignments(frame,strategy,config,root/"folds")
        if config["cv"]["repetitions"] != 1:
            raise ValueError("RA-QKL currently requires cv.repetitions=1; use separate seeded runs")
        write_json(directory/"split_info.json",{"info":split_info,"signature":signature})
        groups = groups_for(frame,strategy)
        predictions, fold_metrics = [], []
        for fold, part in assignments.groupby("fold"):
            test = part.row_index.to_numpy()
            train = np.setdiff1d(np.arange(len(frame)),test)
            fold_seed = config["seed"]+97*int(fold)
            fold_dir = directory/f"fold_{fold}"
            fold_dir.mkdir(exist_ok=True)
            if settings.get('resume') and completed(fold_dir):
                predictions.extend(pd.read_csv(fold_dir/'fold_predictions.csv',dtype={'compound_id':str,'structure_id':str},engine='python').to_dict(orient='records'))
                fold_metrics.extend(json.loads((fold_dir/'fold_results.json').read_text()))
                LOG.info('Reusing completed %s fold %s',strategy,fold)
                continue
            fold_prediction_start, fold_metric_start = len(predictions),len(fold_metrics)
            LOG.info("%s fold %s: train=%s test=%s",strategy,fold,len(train),len(test))
            teacher = cross_fit(fingerprints[train],y[train],groups[train],settings,fold_seed,train)
            pd.DataFrame({"row_index":train,"label":y[train],"OOF_probability":teacher.probabilities,
                          "residual":teacher.residuals,"teacher_fold":teacher.folds}).to_csv(fold_dir/"teacher_oof.csv",index=False)
            write_json(fold_dir/"teacher_audit.json",{"OOF":teacher.audit,"split_info":teacher.split_info,
                "final_teacher_train":train,"outer_test":test,
                "OOF_brier":float(np.mean(teacher.residuals**2)),"residual_mean":float(teacher.residuals.mean()),
                "residual_std":float(teacher.residuals.std())})
            teacher_probability = teacher.teacher.predict_proba(fingerprints[test])
            teacher_logit = clipped_logit(teacher_probability)
            similarity = tanimoto_kernel(fingerprints[test],fingerprints[train[y[train]==1]]).max(axis=1)
            needs_tasks = (any(m in models for m in ["M3","M4","M5","M6"]) or
                           (any(m != "M0" for m in models) and
                            (settings["selection_enabled"] or len(settings["correction_scales"]) > 1)))
            tasks = prepare_tasks(fingerprints[train],descriptors[train],y[train],groups[train],settings,fold_seed,train) if needs_tasks else []
            for task_id,task in enumerate(tasks):
                write_json(fold_dir/f"meta_{task_id}_audit.json",task.audit)
            dimensions = settings['representation']['components'] if settings['representation']['compression'] != 'none' else descriptors.shape[1]
            base_map = new_feature_map(dimensions,settings,fold_seed)
            family_settings, family_selection = {}, {}
            for model_id in models:
                LOG.info("%s fold %s model %s",strategy,fold,model_id)
                model_dir = fold_dir/model_id
                model_dir.mkdir(exist_ok=True)
                if settings.get('resume') and completed(model_dir):
                    predictions.extend(pd.read_csv(model_dir/'predictions.csv',dtype={'compound_id':str,'structure_id':str},engine='python').to_dict(orient='records'))
                    fold_metrics.append(json.loads((model_dir/'metrics.json').read_text()))
                    LOG.info('Reusing %s fold %s model %s',strategy,fold,model_id)
                    continue
                history, correction, learner = [],np.zeros(len(test)),None
                if model_id != "M0":
                    feature_map = None if model_id=="M1" else deepcopy(base_map)
                    family = "classical" if model_id=="M1" else "quantum"
                    if family not in family_settings:
                        if settings["selection_enabled"]:
                            family_settings[family],family_selection[family] = select_kernel_settings(feature_map,tasks,settings)
                            write_json(fold_dir/f"kernel_selection_{family}.json",family_selection[family])
                        else:
                            family_settings[family],family_selection[family] = deepcopy(settings),{"criterion":"Fixed in config"}
                    model_settings = deepcopy(family_settings[family])
                    if model_id in ("M3","M5","M6"):
                        history += train_alignment(feature_map,tasks,model_settings,fold_seed,labels=model_id=="M6")
                    if model_id in ("M4","M5"):
                        history += train_bilevel(feature_map,tasks,model_settings)
                    scale,scale_selection = select_correction_scale(feature_map,tasks,model_settings)
                    model_settings["correction_scale"] = scale
                    LOG.info("%s fold %s model %s gamma=%s lambda=%s scale=%s",strategy,fold,model_id,
                             model_settings["gamma"],model_settings["alpha_regularization"],scale)
                    learner, landmarks = refit_correction(descriptors[train],y[train],teacher.probabilities,
                                                         feature_map,model_settings,fold_seed)
                    correction = learner.predict(descriptors[test])
                    write_json(model_dir/"refit_audit.json",{"preprocessing_fit":train,"landmarks":train[landmarks],
                        "representation_transform":learner.scaler.diagnostics() if hasattr(learner.scaler,'diagnostics') else {'compression':'none'},
                        "selected_settings":model_settings,"kernel_selection":family_selection[family],
                        "scale_selection":scale_selection,"fit_diagnostics":learner.fit_diagnostics,
                        "alignment_selection":getattr(feature_map,"alignment_selection",None),
                        "bilevel_selection":getattr(feature_map,"bilevel_selection",None),"selection":"Internal meta loss/CKA; no outer-test labels",
                        "fit_rows":train,"outer_test":test})
                    plot_training(history,model_dir)
                    # Fixed training-only subset, before/after kernel and alignment diagnostics.
                    size = min(64,len(train))
                    idx = np.random.default_rng(fold_seed).choice(len(train),size,replace=False)
                    with torch.no_grad():
                        z = tensor(learner.scaler.transform(descriptors[train[idx]]),model_settings)
                        before = z if feature_map is None else base_map.project(z,model_settings["quantum_block_size"])
                        after = learner.features(descriptors[train[idx]])
                        kb, ka = rbf(before,before,model_settings["gamma"]),rbf(after,after,model_settings["gamma"])
                        from .alignment import cka
                        residuals = tensor(teacher.residuals[idx],model_settings)
                        target = residuals[:,None]*residuals[None,:]
                        diagnostic = {"before":kernel_diagnostics(kb.cpu().numpy()),"after":kernel_diagnostics(ka.cpu().numpy()),
                            "train_residual_CKA_before":float(cka(kb,target)),"train_residual_CKA_after":float(cka(ka,target))}
                    with torch.no_grad():
                        held = np.random.default_rng(fold_seed+17).choice(len(test),min(64,len(test)),replace=False)
                        zh = tensor(learner.scaler.transform(descriptors[test[held]]),model_settings)
                        fh0 = zh if feature_map is None else base_map.project(zh,model_settings["quantum_block_size"])
                        fh1 = learner.features(descriptors[test[held]])
                        rh = tensor(y[test[held]]-teacher_probability[held],model_settings)
                        target_h = rh[:,None]*rh[None,:]
                        diagnostic["heldout_residual_CKA_before"] = float(cka(rbf(fh0,fh0,model_settings["gamma"]),target_h))
                        diagnostic["heldout_residual_CKA_after"] = float(cka(rbf(fh1,fh1,model_settings["gamma"]),target_h))
                        diagnostic["sampling"] = {"method":"Uniform without labels, up to 64 rows per partition",
                                                   "train_rows":train[idx],"test_rows":test[held],
                                                   "train_positives":int(y[train[idx]].sum()),"test_positives":int(y[test[held]].sum())}
                        diagnostic["heldout_CKA_usage"] = "Reporting only, never training or selection"
                    write_json(model_dir/"kernel_diagnostics.json",diagnostic)
                    np.savez_compressed(model_dir/"kernel_samples.npz",before=kb.cpu().numpy(),after=ka.cpu().numpy())
                    plot_kernel(ka.cpu().numpy(),model_dir)
                    joblib.dump(learner,model_dir/"correction.joblib")
                probabilities = expit(teacher_logit+correction)
                values = metrics(y[test],probabilities,settings["top_k"])
                metrics_row = {"fold":int(fold),"model":model_id,**values}
                fold_metrics.append(metrics_row)
                model_predictions = []
                for position,i in enumerate(test):
                    model_predictions.append({"row_index":int(i),"compound_id":frame.iloc[i].compound_id,
                        "structure_id":frame.iloc[i].structure_id,"scaffold":frame.iloc[i].scaffold,
                        "label":int(y[i]),"fold":int(fold),"model":model_id,
                        "tanimoto_score":float(teacher_logit[position]),"tanimoto_probability":float(teacher_probability[position]),
                        "quantum_correction":float(correction[position]),"correction_type":"classical_RBF" if model_id=="M1" else "quantum" if model_id!="M0" else "none",
                        "combined_score":float(teacher_logit[position]+correction[position]),"combined_probability":float(probabilities[position]),
                        "probability_is_calibrated":False,"max_tanimoto_to_training_hits":float(similarity[position])})
                predictions.extend(model_predictions)
                atomic_csv(model_dir/'predictions.csv',pd.DataFrame(model_predictions))
                atomic_json(model_dir/'metrics.json',metrics_row)
                marker_files = ['predictions.csv','metrics.json']
                if model_id != 'M0':
                    marker_files += ['correction.joblib','refit_audit.json']
                mark_complete(model_dir,marker_files,model=model_id,fold=int(fold),rows=len(test))
            joblib.dump(teacher.teacher,fold_dir/"teacher.joblib")
            atomic_csv(fold_dir/'fold_predictions.csv',pd.DataFrame(predictions[fold_prediction_start:]))
            atomic_json(fold_dir/'fold_results.json',fold_metrics[fold_metric_start:])
            mark_complete(fold_dir,['fold_predictions.csv','fold_results.json','teacher.joblib'],fold=int(fold))
        table = export_results(predictions,fold_metrics,directory,settings,config["seed"])
        table.insert(0,"strategy",strategy)
        all_tables.append(table)
    result = pd.concat(all_tables,ignore_index=True)
    atomic_csv(root/'results.csv',result)
    marker_files = ['results.csv']+[f'{s}/ranked_validation.csv' for s in config['cv']['strategies']]
    mark_complete(root,marker_files,rows=len(frame),models=models)
    return result


def plot_kernel(kernel,root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(6,4))
    ax.hist(kernel[~np.eye(len(kernel),dtype=bool)],bins=25)
    ax.set(xlabel="Off-diagonal kernel similarity",ylabel="Count")
    fig.tight_layout(); fig.savefig(root/"kernel_similarities.png",dpi=140); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    table = run(load_config(args.config))
    print(table[["strategy","model","AP","ROC_AUC","brier"]].to_string(index=False))


if __name__ == "__main__":
    main()
