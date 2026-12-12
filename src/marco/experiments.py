"""Nested PCA8 / quantum feature experiments and independently selected correctors."""
from copy import deepcopy
from pathlib import Path
import argparse
import importlib.metadata
import json
import logging
import time
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from threadpoolctl import threadpool_limits

from dreamq.cross_validation import make_splits, fold_assignments
from dreamq.residual_quantum_kernel.checkpoints import atomic_csv, atomic_json, completed, mark_complete
from dreamq.residual_quantum_kernel.data import load_labeled, synthetic_frame
from dreamq.residual_quantum_kernel.run_experiment import development_subset
from dreamq.residual_quantum_kernel.splits import groups_for
from dreamq.residual_quantum_kernel.teacher import cross_fit, clipped_logit
from dreamq.residual_quantum_kernel.tanimoto import tanimoto_kernel
from dreamq.utils import digest, file_digest, versions, configure_logging
from marco.backends import Corrector, ResidualPredictor
from marco.config import load_config, check_dependencies
from marco.diagnostics import centered_alignment, feature_kernel, feature_diagnostics, shot_diagnostics
from marco.inputs import input_banks, input_jobs, FeatureTransformer
from marco.selection import select_head, selection_key, teacher_record

LOG = logging.getLogger(__name__)


def _dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)


def _arrays(path, **values):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **values)
    temporary.replace(path)


def _read_partition_predictions(frame, directory):
    choices = json.loads((directory/"all_selections.json").read_text())
    records = {record["model"]: record for record in choices}
    records.update(json.loads((directory/"selected_models.json").read_text()))
    meta = json.loads((directory/"prediction_metadata.json").read_text())
    with np.load(directory/"predictions.npz") as stored:
        valid = stored["row_index"]
        task = {"valid_probability": stored["teacher_probability"]}
        return pd.concat([_prediction_rows(frame, valid, task, stored["probability"][i], str(name),
            records[str(name)], meta["seed"], meta["strategy"], meta["fold"])
            for i, name in enumerate(stored["models"])], ignore_index=True)


def _prepare_task(train, valid, fingerprints, y, groups, settings, seed, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if settings["resume"] and completed(directory):
        return joblib.load(directory/"task.joblib")
    teacher = cross_fit(fingerprints[train], y[train], groups[train], settings["teacher"], seed, row_ids=train)
    probability = teacher.teacher.predict_proba(fingerprints[valid]) if len(valid) else np.empty(0)
    task = {"train": train, "valid": valid, "cross_fit": teacher, "valid_probability": probability,
            "training_labels": y[train].copy()}
    audit = {"train": train, "valid": valid, "teacher_cross_fit": teacher.audit,
             "teacher_split_info": teacher.split_info, "final_teacher_calibration": teacher.teacher.calibration_audit}
    atomic_json(directory/"audit.json", audit)
    atomic_csv(directory/"teacher_oof.csv", pd.DataFrame({"row_index": train,
        "label": y[train], "probability": teacher.probabilities, "residual": teacher.residuals, "fold": teacher.folds}))
    _dump(directory/"task.joblib", task)
    mark_complete(directory, ["task.joblib", "audit.json", "teacher_oof.csv"])
    return task


def _feature_cache(task, X, fingerprints, job, feature, settings, seed, directory, full_diagnostics=False):
    directory.mkdir(parents=True, exist_ok=True)
    if settings["resume"] and completed(directory):
        with np.load(directory/"features.npz") as stored:
            return stored["train"], stored["valid"]
    train, valid = task["train"], task["valid"]
    start = time.perf_counter()
    training_y = task["training_labels"]
    transformer = FeatureTransformer(job, feature, settings, seed).fit(X[train], task["cross_fit"].residuals, y=training_y)
    fit_seconds = time.perf_counter()-start
    start = time.perf_counter()
    training = transformer.transform(X[train])
    validation = transformer.transform(X[valid]) if len(valid) else np.empty((0, training.shape[1]))
    transform_seconds = time.perf_counter()-start
    indices = np.random.default_rng(seed).choice(len(train), min(settings["diagnostic_samples"], len(train)), replace=False)
    kernel = tanimoto_kernel(fingerprints[train[indices]], fingerprints[train[indices]])
    diagnostics = feature_diagnostics(training[indices], task["cross_fit"].residuals[indices],
        kernel, seed, settings["permutations"])
    diagnostics.update(transformer.diagnostics())
    diagnostics.update({"fit_seconds": fit_seconds, "transform_seconds": transform_seconds,
        "preprocessing_fit_rows": train, "outer_or_inner_valid_rows": valid,
        "diagnostic_rows": train[indices], "full_training_feature_mib": training.nbytes/1024**2})
    if feature.startswith("quantum"):
        aligned = getattr(transformer.extractor_, "alignment_indices_", [])
        diagnostics["alignment_positives"] = int(training_y[aligned].sum()) if len(aligned) else None
        diagnostics["alignment_training_rows"] = train[aligned] if len(aligned) else []
    if full_diagnostics:
        _stability(diagnostics, transformer, X[train], training, indices, task["cross_fit"].residuals, settings, seed, training_y)
    temporary = directory/"features.tmp.npz"
    np.savez_compressed(temporary, train=training, valid=validation)
    temporary.replace(directory/"features.npz")
    _dump(directory/"transformer.joblib", transformer)
    atomic_json(directory/"diagnostics.json", diagnostics)
    mark_complete(directory, ["features.npz", "transformer.joblib", "diagnostics.json"])
    return training, validation


def _stability(diagnostics, transformer, X, transformed, indices, residuals, settings, seed, y=None):
    # Perturb only selected coordinates in their training standard-deviation units.
    local = indices[:min(8, len(indices))]
    base = X[local].toarray().astype(float) if sparse.issparse(X) else np.array(X[local], dtype=float, copy=True)
    selected = transformer.selector_.indices_
    selected_training = transformer.selector_.transform(X)
    if sparse.issparse(selected_training):
        deviation = np.sqrt(np.asarray(selected_training.power(2).mean(0)-np.square(selected_training.mean(0))).ravel().clip(0))
    else:
        z = np.asarray(selected_training)
        finite = np.isfinite(z)
        count = np.maximum(finite.sum(0), 1)
        clean = np.where(finite, z, 0.)
        deviation = np.sqrt(((clean**2).sum(0)/count-(clean.sum(0)/count)**2).clip(0))
    noise = np.random.default_rng(seed+1).normal(size=(len(local), len(selected)))
    base[:, selected] += settings["perturbation"]*noise*deviation
    noisy = transformer.transform(base)
    original = transformed[local]
    diagnostics["perturbation_relative_output_rmse"] = float(
        np.sqrt(np.mean((noisy-original)**2))/max(np.sqrt(np.mean(original**2)), 1e-12))
    diagnostics["perturbation_kernel_CKA"] = centered_alignment(feature_kernel(noisy), feature_kernel(original))
    if transformer.feature.startswith("quantum"):
        diagnostics["shot_stability"] = shot_diagnostics(transformer.quantum_values(transformed[indices]), settings["shots"], seed)
        diagnostics["shot_stability"]["scope"] = "Quantum observables only; classical scores are not sampled"
        if settings["feature_seed_stability"]:
            alternate = FeatureTransformer(transformer.job, transformer.feature, settings, seed+1).fit(X, residuals, y=y)
            other = alternate.transform(X[local])
            diagnostics["seed_kernel_CKA"] = centered_alignment(feature_kernel(other), feature_kernel(original))
            diagnostics["alternate_seed"] = seed+1


def _prediction_rows(frame, valid, task, probability, model, record, seed, strategy, fold):
    return pd.DataFrame({"row_index": valid, "compound_id": frame.iloc[valid].compound_id.to_numpy(),
        "structure_id": frame.iloc[valid].structure_id.to_numpy(), "scaffold": frame.iloc[valid].scaffold.to_numpy(),
        "label": frame.iloc[valid].label.to_numpy(), "seed": seed, "strategy": strategy, "fold": fold,
        "model": model, "teacher_probability": task["valid_probability"], "probability": probability,
        "mode": record["mode"], "feature": record.get("feature"), "backend": record.get("backend"),
        "input_family": record["job"]["family"] if record.get("job") else None,
        "input_budget": record["job"]["budget"] if record.get("job") else None,
        "scale": record["scale"], "source_model": record["model"], "probability_is_calibrated": False})


def _final_model(record, task, banks, fingerprints, y, settings, seed, threads, feature_root, prepared=None):
    if record["model"] == "teacher" or record["scale"] == 0:
        return ResidualPredictor(task["cross_fit"].teacher, mode=record["mode"])
    job, feature = record["job"], record["feature"]
    if prepared is None:
        directory = feature_root/job["name"]/feature
        ztrain, _ = _feature_cache(task, banks[job["family"]], fingerprints, job, feature,
            settings, seed, directory, full_diagnostics=True)
        transformer = joblib.load(directory/"transformer.joblib")
    else:
        ztrain, transformer = prepared
    offset = clipped_logit(task["cross_fit"].probabilities) if record["mode"] == "residual" else np.zeros(len(ztrain))
    head = Corrector(record["backend"], record["params"], seed, threads,
        settings.get("xgboost_device", "cpu")).fit(ztrain, y[task["train"]], offset,
                                                  standalone=record["mode"] == "standalone")
    return ResidualPredictor(task["cross_fit"].teacher, transformer, head, record["scale"], record["mode"])


def _partition(frame, fingerprints, banks, jobs, groups, train, valid, settings, config,
               seed, strategy, fold, directory, evaluation=True):
    directory.mkdir(parents=True, exist_ok=True)
    compact = settings.get("compressed_checkpoints", False)
    prediction_file = "predictions.npz" if compact else "predictions.csv"
    inner_file = "inner_predictions.npz" if compact else "inner_predictions.csv"
    if settings["resume"] and completed(directory):
        return (_read_partition_predictions(frame, directory) if compact else pd.read_csv(directory/prediction_file)) if evaluation else None
    y = frame.label.to_numpy()
    split_seed = seed+97*fold
    inner, info = make_splits(y[train], groups[train], config["cv"]["inner_folds"], split_seed,
                              config["cv"]["split_attempts"])
    atomic_json(directory/"inner_split_info.json", info)
    tasks = [_prepare_task(train[a], train[b], fingerprints, y, groups, settings,
        split_seed+13*i, directory/"tasks"/f"inner_{i}") for i, (a, b) in enumerate(inner)]
    final = _prepare_task(train, valid, fingerprints, y, groups, settings, split_seed+7919, directory/"tasks"/"final")
    baseline = teacher_record(tasks, y)
    choices, predictions = [baseline], []
    if evaluation:
        predictions.append(_prediction_rows(frame, valid, final, final["valid_probability"],
            "teacher", baseline, seed, strategy, fold))
    for job in jobs:
        X = banks[job["family"]]
        for feature in settings["features"]:
            LOG.info("%s seed=%d fold=%d inputs=%s feature=%s", strategy, seed, fold, job["name"], feature)
            arrays = [_feature_cache(task, X, fingerprints, job, feature, settings, split_seed,
                directory/"features"/f"inner_{i}"/job["name"]/feature) for i, task in enumerate(tasks)]
            if evaluation:
                final_arrays = _feature_cache(final, X, fingerprints, job, feature, settings, split_seed,
                    directory/"features"/"final"/job["name"]/feature, full_diagnostics=True)
                final_transformer = joblib.load(directory/"features"/"final"/job["name"]/feature/"transformer.joblib")
            for backend in settings["backends"]:
                for mode in settings["modes"]:
                    model_id = f"{job['name']}__{feature}__{backend}__{mode}"
                    cell = directory/"models"/model_id
                    cell.mkdir(parents=True, exist_ok=True)
                    if settings["resume"] and completed(cell):
                        record = json.loads((cell/"selection.json").read_text())
                        if evaluation:
                            if compact:
                                with np.load(cell/prediction_file) as saved:
                                    rows = _prediction_rows(frame, valid, final, saved["probability"], model_id,
                                                            record, seed, strategy, fold)
                                predictions.append(rows)
                            else:
                                predictions.append(pd.read_csv(cell/prediction_file))
                    else:
                        record, search, inner_predictions = select_head(tasks, arrays, y, backend, mode,
                            settings, split_seed, config["threads"], model_id)
                        record.update(job=job, feature=feature)
                        atomic_csv(cell/"search.csv", search)
                        if compact:
                            _arrays(cell/inner_file, **{c: inner_predictions[c].to_numpy() for c in inner_predictions})
                        else:
                            atomic_csv(cell/inner_file, inner_predictions)
                        atomic_json(cell/"selection.json", record)
                        files = ["search.csv", inner_file, "selection.json"]
                        if evaluation:
                            model = _final_model(record, final, banks, fingerprints, y, settings, split_seed,
                                config["threads"], directory/"features"/"final", prepared=(final_arrays[0], final_transformer))
                            offset = clipped_logit(final["valid_probability"]) if mode == "residual" else np.zeros(len(valid))
                            correction = model.corrector.correction(final_arrays[1]) if model.corrector is not None else np.zeros(len(valid))
                            probability = expit(offset+record["scale"]*correction)
                            rows = _prediction_rows(frame, valid, final, probability, model_id, record, seed, strategy, fold)
                            predictions.append(rows)
                            if compact:
                                _arrays(cell/prediction_file, probability=probability)
                            else:
                                atomic_csv(cell/prediction_file, rows)
                            # Share teacher / feature-transform snapshots across
                            # heads; only selected pipelines bundle all pieces.
                            _dump(cell/"head.joblib", model.corrector)
                            files += [prediction_file, "head.joblib"]
                        mark_complete(cell, files)
                    choices.append(record)
    winners = {"selected_any_residual": min([r for r in choices if r["mode"] == "residual"], key=selection_key)}
    quantum = [baseline]+[r for r in choices if r["mode"] == "residual" and str(r.get("feature")).startswith("quantum")]
    if len(quantum) > 1:
        winners["selected_quantum_residual"] = min(quantum, key=selection_key)
    standalone = [r for r in choices if r["mode"] == "standalone"]
    if standalone:
        winners["selected_standalone"] = min(standalone, key=selection_key)
    atomic_json(directory/"selected_models.json", winners)
    atomic_json(directory/"all_selections.json", choices)
    marker_files = ["selected_models.json", "all_selections.json", "inner_split_info.json"]
    if evaluation:
        all_predictions = pd.concat(predictions, ignore_index=True)
    for name, record in winners.items():
        if evaluation:
            rows = all_predictions[all_predictions.model == record["model"]].copy()
            rows["model"] = name
            predictions.append(rows)
            if record["model"] == "teacher":
                model = ResidualPredictor(final["cross_fit"].teacher)
            else:
                head = joblib.load(directory/"models"/record["model"]/"head.joblib")
                transformer = None
                if head is not None:
                    transformer = joblib.load(directory/"features"/"final"/record["job"]["name"]/record["feature"]/"transformer.joblib")
                model = ResidualPredictor(final["cross_fit"].teacher, transformer, head, record["scale"], record["mode"])
        else:
            model = _final_model(record, final, banks, fingerprints, y, settings, split_seed,
                config["threads"], directory/"features"/"final")
        _dump(directory/f"{name}.joblib", model)
        marker_files.append(f"{name}.joblib")
    if evaluation:
        result = pd.concat(predictions, ignore_index=True)
        if compact:
            model_groups = list(result.groupby("model", sort=False))
            _arrays(directory/prediction_file, row_index=valid, teacher_probability=final["valid_probability"],
                models=np.asarray([name for name, _ in model_groups]),
                probability=np.stack([part.probability.to_numpy() for _, part in model_groups]))
            atomic_json(directory/"prediction_metadata.json", {"seed": seed, "strategy": strategy, "fold": fold})
            marker_files.append("prediction_metadata.json")
        else:
            atomic_csv(directory/prediction_file, result)
        marker_files.append(prediction_file)
    mark_complete(directory, marker_files)
    return result if evaluation else None


def _provenance(config, frame, root):
    # Include every shared implementation that can change folds or predictions.
    source_root = Path(__file__).parents[1]
    paths = sorted(Path(__file__).parent.glob("*.py"))
    paths += sorted((source_root/"dreamq"/"residual_quantum_kernel").glob("*.py"))
    paths += [source_root/"dreamq"/name for name in ("data.py", "features.py", "metrics.py", "cross_validation.py", "utils.py", "model_zoo.py")]
    installed = versions()
    for name in ("qiskit", "rustworkx"):
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed[name] = "not-installed"
    source = Path(config["data_dir"])/config["data"]["labeled"]["file"]
    execution = {"quantum_device": config["marco"].get("quantum_device", "cpu"),
                 "xgboost_device": config["marco"].get("xgboost_device", "cpu")}
    if execution["quantum_device"] != "cpu" or execution["xgboost_device"] != "cpu":
        from marco.simulation import cuda_info
        execution["cuda"] = cuda_info(execution["quantum_device"] if execution["quantum_device"] != "cpu" else execution["xgboost_device"])
    if "xgboost" in config["marco"]["backends"]:
        import xgboost
        execution["xgboost_build"] = xgboost.build_info()
    value = {"config": config, "execution": execution, "sources": {str(p.relative_to(source_root)): file_digest(p) for p in paths},
        "versions": installed, "dataset": digest(frame[["compound_id", "structure_id", "label"]].values.tolist()),
        "source_sha256": None if config["marco"]["synthetic"] else file_digest(source),
        "rows": len(frame), "positives": int(frame.label.sum()),
        "development": config["marco"]["synthetic"] or config["marco"]["max_samples"] is not None,
        "protocol": "Nested grouped CV; all teacher cross-fitting/calibration and feature fitting occur inside each permitted training partition",
        "selection": "Mean inner-fold AP, then inner log loss, then smaller correction scale; outer labels only evaluate",
        "alignment": "Discrete angle/coupling scale optimization on training OOF residual CKA; sampling declared in config; not gradient or bilevel training",
        "probabilities": "Combined outputs are not claimed calibrated"}
    path = root/"provenance.json"
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("Output directory has different configuration, source code, data or versions; use a new artifact_dir")
    atomic_json(path, value)


def run(config):
    from marco.reporting import export
    settings = deepcopy(config["marco"])
    check_dependencies(settings)
    LOG.info("Execution: quantum=%s; XGBoost=%s; PCA/PLS, SVM, logistic, Ridge and LightGBM=CPU",
             settings.get("quantum_device", "cpu"), settings.get("xgboost_device", "cpu"))
    frame = synthetic_frame() if settings["synthetic"] else load_labeled(config)
    frame = development_subset(frame, settings["max_samples"], config["seed"])
    root = Path(config["artifact_dir"])
    root.mkdir(parents=True, exist_ok=True)
    _provenance(config, frame, root)
    if settings["resume"] and completed(root):
        return pd.read_csv(root/"results.csv")
    with threadpool_limits(limits=config["threads"]):
        fingerprints, banks, metadata = input_banks(frame, config)
        jobs = input_jobs(metadata, settings)
        if not jobs:
            raise ValueError("No requested input budgets fit the available feature banks")
        atomic_json(root/"input_banks.json", metadata)
        atomic_json(root/"experiment_grid.json", {"jobs": jobs, "features": settings["features"],
            "backends": settings["backends"], "modes": settings["modes"], "seeds": settings["seeds"]})
        prediction_paths = []
        for seed in settings["seeds"]:
            for strategy in config["cv"]["strategies"]:
                local = deepcopy(config)
                local["seed"] = seed
                directory = root/f"seed_{seed}"/strategy
                assignments, info, signature = fold_assignments(frame, strategy, local, directory/"folds")
                atomic_json(directory/"split_info.json", {"folds": info, "signature": signature})
                groups = groups_for(frame, strategy)
                for fold, part in assignments.groupby("fold"):
                    valid = part.row_index.to_numpy()
                    train = np.setdiff1d(np.arange(len(frame)), valid)
                    partition_dir = directory/f"fold_{fold}"
                    _partition(frame, fingerprints, banks, jobs, groups, train, valid,
                        settings, config, seed, strategy, int(fold), partition_dir)
                    name = "predictions.npz" if settings.get("compressed_checkpoints", False) else "predictions.csv"
                    prediction_paths.append((seed, strategy, partition_dir/name))
        def prediction_groups():
            # Keep one seed/strategy group resident, rather than the entire grid.
            for seed in settings["seeds"]:
                for strategy in config["cv"]["strategies"]:
                    paths = [path for s, t, path in prediction_paths if s == seed and t == strategy]
                    yield (seed, strategy), pd.concat([_read_partition_predictions(frame, path.parent)
                        if settings.get("compressed_checkpoints", False) else pd.read_csv(path) for path in paths], ignore_index=True)
        table = export(prediction_groups(), root, settings, config)
        if settings.get("refit_final", False):
            strategy = settings.get("refit_strategy", "scaffold")
            seed = settings["seeds"][0]
            LOG.info("Full-data refit with fresh internal selection, strategy=%s seed=%d", strategy, seed)
            _partition(frame, fingerprints, banks, jobs, groups_for(frame, strategy),
                np.arange(len(frame)), np.empty(0, dtype=int), settings, config, seed, strategy, 0,
                root/"refit"/strategy, evaluation=False)
    files = ["results.csv", "results_by_seed.csv", "fold_metrics.csv", "oof_predictions.csv.gz",
             "oof_storage.json", "feature_diagnostics.csv", "paired_uncertainty.json", "input_banks.json", "experiment_grid.json"]
    if settings.get("refit_final", False):
        files.append(f"refit/{settings.get('refit_strategy', 'scaffold')}/selected_any_residual.joblib")
    mark_complete(root, files)
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/marco_qfe.yaml")
    parser.add_argument("--artifact-dir", help="Use a separate output directory")
    parser.add_argument("--dry-run", action="store_true", help="Print configured grid without fitting or dependency checks")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.artifact_dir:
        config["artifact_dir"] = str(Path(args.artifact_dir).resolve())
    if args.dry_run:
        print(json.dumps({"artifact_dir": config["artifact_dir"], "cv": config["cv"], "experiments": config["marco"]}, indent=2))
        return
    configure_logging(Path(config["artifact_dir"])/"run.log")
    result = run(config)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
