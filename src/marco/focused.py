"""Prespecified small-grid QFE ablation and fully cross-fitted incremental study.

Each Node is one permitted training partition. Its validation labels are used
only by its parent for tuning or by the outer evaluator. In the incremental
study a training offset is OOF for the *whole tuned classical pipeline*, not
just the teacher. This requires additional nested training partitions.
"""
from copy import deepcopy
from pathlib import Path
import argparse
import json
import logging
import shutil

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss
from threadpoolctl import threadpool_limits

from dreamq.cross_validation import make_splits, fold_assignments
from dreamq.residual_quantum_kernel.checkpoints import atomic_csv, atomic_json, completed, mark_complete
from dreamq.residual_quantum_kernel.data import load_labeled, prepare_frame
from dreamq.residual_quantum_kernel.run_experiment import development_subset
from dreamq.residual_quantum_kernel.splits import groups_for
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.utils import configure_logging
from marco.backends import Corrector, ResidualPredictor
from marco.config import load_config, check_dependencies
from marco.experiments import _prepare_task, _feature_cache, _dump, _arrays, _provenance, _prediction_rows
from marco.focused_features import FourierAugmentation, QuantumOnlyView
from marco.focused_models import IncrementalPredictor
from marco.selection import selection_key

LOG = logging.getLogger(__name__)
CLASSICAL = "pls_residual12_scores"
FIXED = "quantum_pls_residual12_fixed_z_concat"
ALIGNED = "quantum_pls_residual12_residual_z_concat"
DIRECT = {
    "C": (CLASSICAL, "logistic"), "R": (CLASSICAL, "ridge"),
    "QF_concat": (FIXED, "logistic"), "QA_concat": (ALIGNED, "logistic"),
    "QF_only": (FIXED, "logistic"), "QA_only": (ALIGNED, "logistic"),
    "N": ("fourier_concat", "logistic"),
}
INCREMENTAL = {"QF_incremental": (FIXED, "logistic"),
               "QA_incremental": (ALIGNED, "logistic"),
               "N_incremental": ("fourier_concat", "logistic")}


def focused_synthetic_frame():
    # More identities than the legacy fixture: the incremental study has three
    # additional nested splits, and still needs >=12 training rows and enough
    # positive identities for teacher calibration at the deepest level.
    smiles = ["C"*n+suffix for suffix in ["O", "N", "C(=O)O", "Cl"] for n in range(1, 97)]
    return prepare_frame(pd.DataFrame({"compound_id": [f"focused_fixture_{i}" for i in range(len(smiles))],
        "smiles": smiles, "label": np.tile([0, 0, 1], len(smiles)//3)}))


def load_focused_config(path):
    config = load_config(path)
    settings = config["marco"]
    settings["backends"] = {key: settings["backends"][key] for key in ("logistic", "ridge")}
    focused = config["focused"]
    if not focused["stages"] or not set(focused["stages"]) <= {"direct", "incremental"}:
        raise ValueError("Focused stages must be direct and/or incremental")
    if settings["modes"] != ["residual"] or settings["features"] != [CLASSICAL, FIXED, ALIGNED]:
        raise ValueError("Focused protocol requires the three fixed PLS12 representations and residual mode")
    if not 0 < focused["min_positive_fraction"] <= 1 or focused["min_inner_gain"] < 0:
        raise ValueError("Invalid conservative decision rule")
    if focused["minimum_free_gib"] <= 0 or not isinstance(focused["random_feature_seed"], int):
        raise ValueError("Invalid storage reserve or Fourier seed")
    return config


def gate(candidate, reference, settings):
    gains = np.asarray(candidate["fold_AP"])-np.asarray(reference["fold_AP"])
    minimum = int(np.ceil(len(gains)*settings["min_positive_fraction"]-1e-12))
    accepted = bool(gains.mean() >= settings["min_inner_gain"] and np.sum(gains > 0) >= minimum)
    return {"accepted": accepted, "reference": reference["model"], "fold_delta_AP": gains.tolist(),
            "mean_delta_AP": float(gains.mean()), "positive_folds": int(np.sum(gains > 0)),
            "required_positive_folds": minimum, "required_mean_delta_AP": settings["min_inner_gain"]}


class Study:
    def __init__(self, frame, fingerprints, X, job, groups, config):
        self.frame, self.fingerprints, self.X, self.job, self.groups = frame, fingerprints, X, job, groups
        self.y, self.config = frame.label.to_numpy(), config
        self.settings, self.focused = config["marco"], config["focused"]

    def reserve(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(directory).free
        if free < self.focused["minimum_free_gib"]*1024**3:
            raise RuntimeError("Storage reserve reached; checkpoints are resumable after freeing space")

    def node(self, train, valid, seed, directory):
        return Node(self, np.asarray(train, dtype=int), np.asarray(valid, dtype=int), seed, Path(directory))


class Node:
    def __init__(self, study, train, valid, seed, directory):
        self.s, self.train, self.valid, self.seed, self.directory = study, train, valid, int(seed), directory
        self.s.reserve(directory)
        if set(study.groups[train]) & set(study.groups[valid]):
            raise ValueError("Group overlap in focused training partition")

    def task(self):
        return _prepare_task(self.train, self.valid, self.s.fingerprints, self.s.y,
            self.s.groups, self.s.settings, self.seed+7919, self.directory/"teacher")

    def children(self):
        splits, info = make_splits(self.s.y[self.train], self.s.groups[self.train],
            self.s.config["cv"]["inner_folds"], self.seed, self.s.config["cv"]["split_attempts"])
        atomic_json(self.directory/"inner_split_info.json", info)
        return [self.s.node(self.train[a], self.train[b], self.seed+13*(i+1),
                    self.directory/"inner"/str(i)) for i, (a, b) in enumerate(splits)]

    def features(self, feature):
        directory = self.directory/"features"/feature
        if feature == "fourier_concat":
            if not completed(directory):
                self.s.reserve(directory)
                _, classical = self.features(CLASSICAL)
                transformer = FourierAugmentation(classical, self.s.focused["random_feature_seed"]).fit(self.s.X[self.train])
                training = transformer.transform(self.s.X[self.train])
                validation = transformer.transform(self.s.X[self.valid]) if len(self.valid) else np.empty((0, 36))
                _arrays(directory/"features.npz", train=training, valid=validation)
                _dump(directory/"transformer.joblib", transformer)
                atomic_json(directory/"diagnostics.json", {"output_dimensions": 36, "classical_dimensions": 12,
                    "fourier_dimensions": 24, "seed": transformer.seed, "gamma": transformer.gamma_,
                    "median_squared_distance": transformer.median_squared_distance_, "fit_rows": self.train,
                    "valid_rows": self.valid, "bandwidth_rule": "median positive squared training distance"})
                mark_complete(directory, ["features.npz", "transformer.joblib", "diagnostics.json"])
        else:
            _feature_cache(self.task(), self.s.X, self.s.fingerprints, self.s.job, feature,
                self.s.settings, self.seed, directory, full_diagnostics=False)
        with np.load(directory/"features.npz") as saved:
            arrays = (saved["train"], saved["valid"])
        return arrays, joblib.load(directory/"transformer.joblib")

    def candidate_features(self, name):
        feature, _ = {**DIRECT, **INCREMENTAL}[name]
        arrays, transformer = self.features(feature)
        if name.endswith("_only"):
            return tuple(z[:, 12:] for z in arrays), QuantumOnlyView(transformer)
        return arrays, transformer

    def offsets(self, kind):
        if kind == "teacher":
            task = self.task()
            return task["cross_fit"].probabilities, task["valid_probability"]
        model = self.classical_model()
        valid = model.predict_proba(self.s.fingerprints[self.valid], self.s.X[self.valid])[:, 1] if len(self.valid) else np.empty(0)
        return self.classical_oof(), valid

    def baseline_record(self, kind):
        aps, losses = [], []
        for child in self.children():
            if kind == "teacher":
                p = child.task()["valid_probability"]
            else:
                model = child.classical_model()
                p = model.predict_proba(self.s.fingerprints[child.valid], self.s.X[child.valid])[:, 1]
            aps.append(float(average_precision_score(self.s.y[child.valid], p)))
            losses.append(float(log_loss(self.s.y[child.valid], p, labels=[0, 1])))
        return {"model": "teacher" if kind == "teacher" else "C", "mode": "residual", "scale": 0.,
                "params": {}, "backend": None, "feature": None, "job": None, "fold_AP": aps,
                "inner_AP": float(np.mean(aps)), "inner_log_loss": float(np.mean(losses))}

    def tune(self, name, kind="teacher"):
        directory = self.directory/"tuning"/name
        if completed(directory):
            return json.loads((directory/"selection.json").read_text())
        self.s.reserve(directory)
        LOG.info("Tune %s base=%s train=%d positives=%d node=%s", name, kind, len(self.train),
                 self.s.y[self.train].sum(), self.directory)
        _, backend = {**DIRECT, **INCREMENTAL}[name]
        baseline = self.baseline_record(kind)
        children = self.children()
        # Fit each permitted representation once, shared across head hyperparameters.
        data = []
        for child in children:
            arrays, _ = child.candidate_features(name)
            train_p, valid_p = child.offsets(kind)
            data.append((child, arrays, train_p, valid_p))
        best, best_rows, history = None, None, []
        for params in self.s.settings["backends"][backend]:
            corrections = []
            for child, arrays, train_p, valid_p in data:
                head = Corrector(backend, params, child.seed, self.s.config["threads"]).fit(
                    arrays[0], self.s.y[child.train], clipped_logit(train_p))
                corrections.append(head.correction(arrays[1]))
            for scale in self.s.settings["correction_scales"]:
                aps, losses, rows = [], [], []
                for fold, ((child, _, _, valid_p), correction) in enumerate(zip(data, corrections)):
                    p = valid_p.copy() if scale == 0 else expit(clipped_logit(valid_p)+scale*correction)
                    labels = self.s.y[child.valid]
                    aps.append(float(average_precision_score(labels, p)))
                    losses.append(float(log_loss(labels, p, labels=[0, 1])))
                    rows.extend({"row_index": int(i), "inner_fold": fold, "label": int(label),
                        "baseline_probability": float(base), "probability": float(value)}
                        for i, label, base, value in zip(child.valid, labels, valid_p, p))
                feature = {**DIRECT, **INCREMENTAL}[name][0]
                record = {"model": name, "mode": "residual", "feature": feature, "backend": backend,
                    "params": dict(params), "scale": float(scale), "job": self.s.job, "baseline": kind,
                    "fold_AP": aps, "inner_AP": float(np.mean(aps)), "inner_log_loss": float(np.mean(losses)),
                    "inner_delta_AP": float(np.mean(aps)-baseline["inner_AP"])}
                history.append({**record, "params": json.dumps(params), "fold_AP": json.dumps(aps), "job": json.dumps(self.s.job)})
                if best is None or selection_key(record) < selection_key(best):
                    best, best_rows = record, rows
        atomic_json(directory/"selection.json", best)
        atomic_csv(directory/"search.csv", pd.DataFrame(history))
        atomic_csv(directory/"inner_predictions.csv.gz", pd.DataFrame(best_rows), compression="gzip")
        mark_complete(directory, ["selection.json", "search.csv", "inner_predictions.csv.gz"])
        return best

    def fitted(self, name, kind="teacher"):
        record = self.tune(name, kind)
        arrays, transformer = self.candidate_features(name)
        # Scale zero returns the reference exactly and avoids a redundant fit.
        head = None
        if record["scale"] != 0:
            train_p, _ = self.offsets(kind)
            head = Corrector(record["backend"], record["params"], self.seed, self.s.config["threads"]).fit(
                arrays[0], self.s.y[self.train], clipped_logit(train_p))
        if kind == "teacher":
            model = ResidualPredictor(self.task()["cross_fit"].teacher, transformer, head, record["scale"])
        else:
            model = IncrementalPredictor(self.classical_model(), transformer, head, record["scale"])
        return record, model

    def classical_model(self):
        directory = self.directory/"classical"
        if completed(directory):
            return joblib.load(directory/"model.joblib")
        self.s.reserve(directory)
        _, model = self.fitted("C")
        _dump(directory/"model.joblib", model)
        mark_complete(directory, ["model.joblib"])
        return model

    def classical_oof(self):
        directory = self.directory/"classical_oof"
        if completed(directory):
            with np.load(directory/"predictions.npz") as saved:
                if not np.array_equal(saved["row_index"], self.train):
                    raise ValueError("Classical OOF row mismatch")
                return saved["probability"]
        self.s.reserve(directory)
        result = np.full(len(self.train), np.nan)
        positions = {int(row): i for i, row in enumerate(self.train)}
        audit = []
        for fold, child in enumerate(self.children()):
            model = child.classical_model()
            p = model.predict_proba(self.s.fingerprints[child.valid], self.s.X[child.valid])[:, 1]
            result[[positions[int(row)] for row in child.valid]] = p
            audit.append({"fold": fold, "train": child.train, "valid": child.valid,
                "pipeline_selection": child.tune("C"), "pipeline_directory": str(child.directory),
                "excludes_parent_validation": not bool(set(self.valid) & set(child.train))})
        if not np.isfinite(result).all():
            raise ValueError("Incomplete whole-pipeline classical OOF coverage")
        _arrays(directory/"predictions.npz", row_index=self.train, probability=result)
        atomic_json(directory/"audit.json", {"scope": "OOF of complete tuned teacher+PLS+offset-logistic pipeline",
            "train_rows": self.train, "excluded_validation_rows": self.valid, "folds": audit})
        mark_complete(directory, ["predictions.npz", "audit.json"])
        return result


def _read_predictions(frame, directory):
    records = json.loads((directory/"selections.json").read_text())
    meta = json.loads((directory/"metadata.json").read_text())
    with np.load(directory/"predictions.npz") as saved:
        task = {"valid_probability": saved["teacher_probability"]}
        return pd.concat([_prediction_rows(frame, saved["row_index"], task, saved["probability"][i],
            str(name), records[str(name)], meta["seed"], meta["strategy"], meta["fold"])
            for i, name in enumerate(saved["models"])], ignore_index=True)


def evaluate_partition(node, stage, seed, strategy, fold, directory, evaluation=True):
    directory.mkdir(parents=True, exist_ok=True)
    if completed(directory):
        return _read_predictions(node.s.frame, directory) if evaluation else None
    candidates = DIRECT if stage == "direct" else INCREMENTAL
    kind = "teacher" if stage == "direct" else "classical"
    baseline = node.baseline_record("teacher")
    records = {"teacher": baseline}
    models = {"teacher": ResidualPredictor(node.task()["cross_fit"].teacher)}
    if stage == "incremental":
        records["C"] = node.tune("C")
        models["C"] = node.classical_model()
    for name in candidates:
        LOG.info("%s seed=%d strategy=%s fold=%d candidate=%s", stage, seed, strategy, fold, name)
        records[name], model = node.fitted(name, kind)
        models[name] = model
        # Compact heads; feature snapshots and teacher are stored once per node.
        _dump(directory/f"{name}_head.joblib", getattr(model, "head", getattr(model, "corrector", None)))
    decision = {}
    if stage == "direct":
        decision["C"] = gate(records["C"], baseline, node.s.focused)
        classical_choice = "C" if decision["C"]["accepted"] else "teacher"
        chosen = [classical_choice]
        for name in ("QA_concat", "QF_concat", "N"):
            decision[name] = gate(records[name], records["C"], node.s.focused)
            if decision["C"]["accepted"] and decision[name]["accepted"]:
                chosen.append(name)
        winners = {"selected_classical": classical_choice,
            "selected_quantum_residual": "QA_concat" if "QA_concat" in chosen else classical_choice,
            "selected_any_residual": min(chosen, key=lambda n: selection_key(records[n]))}
    else:
        reference = node.baseline_record("classical")
        decision["reference"] = reference
        for name in candidates:
            decision[name] = gate(records[name], reference, node.s.focused)
        quantum_choice = "QA_incremental" if decision["QA_incremental"]["accepted"] else "C"
        accepted = ["C"]+[name for name in candidates if decision[name]["accepted"]]
        # The C score here must be its nested baseline score on these same folds.
        ranks = {**records, "C": reference}
        winners = {"selected_quantum_residual": quantum_choice,
            "selected_any_residual": min(accepted, key=lambda n: selection_key(ranks[n]))}
    for alias, name in winners.items():
        records[alias] = {**records[name], "source_model": name}
        _dump(directory/f"{alias}.joblib", models[name])
    atomic_json(directory/"decisions.json", {"stage": stage, "gates": decision, "winners": winners})
    atomic_json(directory/"selections.json", records)
    files = (["decisions.json", "selections.json"]+[f"{name}.joblib" for name in winners]
             +[f"{name}_head.joblib" for name in candidates])
    if evaluation:
        probabilities = {name: model.predict_proba(node.s.fingerprints[node.valid], node.s.X[node.valid])[:, 1]
                         for name, model in models.items()}
        for alias, name in winners.items():
            probabilities[alias] = probabilities[name]
        _arrays(directory/"predictions.npz", row_index=node.valid,
            teacher_probability=node.task()["valid_probability"], models=np.asarray(list(probabilities)),
            probability=np.stack(list(probabilities.values())))
        atomic_json(directory/"metadata.json", {"seed": seed, "strategy": strategy, "fold": fold, "stage": stage})
        files += ["predictions.npz", "metadata.json"]
    mark_complete(directory, files)
    return _read_predictions(node.s.frame, directory) if evaluation else None


def run(config):
    from marco.inputs import input_banks, input_jobs
    from marco.focused_reporting import export_stage
    settings, focused = config["marco"], config["focused"]
    check_dependencies(settings)
    root = Path(config["artifact_dir"])
    root.mkdir(parents=True, exist_ok=True)
    frame = focused_synthetic_frame() if settings["synthetic"] else load_labeled(config)
    frame = development_subset(frame, settings["max_samples"], config["seed"])
    _provenance(config, frame, root)
    if completed(root):
        return {stage: pd.read_csv(root/stage/"results.csv") for stage in focused["stages"]}
    # Freeze the complete comparison list before fitting any supervised model.
    atomic_json(root/"protocol.json", {"config": config, "direct": DIRECT, "incremental": INCREMENTAL,
        "status": "Exploratory development data; no untouched confirmatory set",
        "primary": {"split": "scaffold", "metric": "mean seed-level pooled OOF AP", "contrasts": [["QA_concat", "C"], ["C", "teacher"]]},
        "incremental_offsets": "OOF complete classical pipeline, including feature fitting, calibration and inner tuning",
        "quantum_alignment_target": "training OOF teacher residuals, unchanged between direct and incremental studies",
        "selection": "Inner AP then logloss then lower scale; operational gate uses paired inner-fold gains",
        "interpretation": "Seed repeats share molecules. Bootstrap intervals condition on fitted predictions; no fold-independent p-values."})
    paths = {stage: [] for stage in focused["stages"]}
    with threadpool_limits(limits=config["threads"]):
        fingerprints, banks, metadata = input_banks(frame, config)
        jobs = input_jobs(metadata, settings)
        if len(jobs) != 1:
            raise ValueError("Focused experiment requires exactly one input family/budget")
        job = jobs[0]
        atomic_json(root/"input_banks.json", metadata)
        for stage in focused["stages"]:
            LOG.info("START STAGE %s: %d seeds, %s", stage, len(settings["seeds"]), config["cv"]["strategies"])
            for seed in settings["seeds"]:
                for strategy in config["cv"]["strategies"]:
                    local = deepcopy(config)
                    local["seed"] = seed
                    assignments, info, signature = fold_assignments(frame, strategy, local, root/"folds"/f"seed_{seed}")
                    atomic_json(root/"folds"/f"seed_{seed}"/f"{strategy}_info.json", {"info": info, "signature": signature})
                    study = Study(frame, fingerprints, banks[job["family"]], job, groups_for(frame, strategy), config)
                    for fold, part in assignments.groupby("fold"):
                        valid = part.row_index.to_numpy()
                        train = np.setdiff1d(np.arange(len(frame)), valid)
                        node = study.node(train, valid, seed+97*int(fold), root/"nodes"/f"seed_{seed}"/strategy/f"fold_{fold}")
                        directory = root/stage/f"seed_{seed}"/strategy/f"fold_{fold}"
                        evaluate_partition(node, stage, seed, strategy, int(fold), directory)
                        paths[stage].append((seed, strategy, directory))
                        LOG.info("COMPLETE %s seed=%d strategy=%s fold=%d", stage, seed, strategy, fold)
            def prediction_groups():
                for seed in settings["seeds"]:
                    for strategy in config["cv"]["strategies"]:
                        yield (seed, strategy), pd.concat([_read_predictions(frame, path) for s, t, path in paths[stage]
                            if s == seed and t == strategy], ignore_index=True)
            export_stage(prediction_groups, root/stage, settings, config, stage)
            if settings.get("refit_final"):
                seed, strategy = settings["seeds"][0], settings["refit_strategy"]
                study = Study(frame, fingerprints, banks[job["family"]], job, groups_for(frame, strategy), config)
                node = study.node(np.arange(len(frame)), np.empty(0, dtype=int), seed, root/"nodes"/"refit"/strategy)
                evaluate_partition(node, stage, seed, strategy, 0, root/stage/"refit"/strategy, evaluation=False)
            mark_complete(root/stage, ["results.csv", "results_by_seed.csv", "fold_metrics.csv", "oof_predictions.csv.gz",
                "paired_contrasts_by_seed.csv", "paired_contrasts_summary.csv", "paired_contrasts_by_fold.csv", "contrast_bootstrap.json"])
    files = ["protocol.json", "provenance.json", "input_banks.json"]+[f"{stage}/complete.json" for stage in focused["stages"]]
    mark_complete(root, files)
    return {stage: pd.read_csv(root/stage/"results.csv") for stage in focused["stages"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/marco_focused.yaml")
    parser.add_argument("--artifact-dir")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_focused_config(args.config)
    if args.artifact_dir:
        config["artifact_dir"] = str(Path(args.artifact_dir).resolve())
    if args.dry_run:
        print(json.dumps({"config": config, "direct": DIRECT, "incremental": INCREMENTAL}, indent=2))
        return
    configure_logging(Path(config["artifact_dir"])/"run.log")
    result = run(config)
    for stage, table in result.items():
        print(stage, table.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
