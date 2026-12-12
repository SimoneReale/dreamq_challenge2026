"""Efficient collaborator representation experiments, isolated from legacy runs.

Run python -m dreamq.embedding_benchmark --help. No command launches neural work.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import logging
from pathlib import Path
import re
import threading
import time

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .cross_validation import fold_assignments, fold_signature, make_splits
from .data import audit
from .embedding_data import load_embeddings, require_coverage
from .embedding_kernels import KernelBank
from .embedding_models import model_catalog, select_late_fusion, select_representation
from .embedding_reporting import report_strategy, summary_table
from .features import feature_signature
from .inference import training_signature
from .utils import configure_logging, digest, file_digest, read_config, versions, write_json

LOG = logging.getLogger(__name__)
IMPLEMENTATION_VERSION = 1


class Measurement:
    """Linux process RSS sampled during this model, including shared cache/data."""
    def __enter__(self):
        self.start, self.peak, self.stop = time.perf_counter(), 0.0, threading.Event()
        self.sample()
        self.worker = threading.Thread(target=self.monitor, daemon=True)
        self.worker.start()
        return self

    def sample(self):
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    self.peak = max(self.peak, int(line.split()[1]) / 1024)
        except OSError:
            pass

    def monitor(self):
        while not self.stop.wait(0.05):
            self.sample()

    def __exit__(self, *args):
        self.stop.set()
        self.worker.join()
        self.sample()
        self.seconds = time.perf_counter()-self.start


def output_root(config, run_name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
        raise ValueError("Run name must contain letters, digits, underscores or hyphens")
    return Path(config["artifact_dir"]) / "embeddings_benchmark" / config["embeddings"]["stage"] / run_name


def original_folds(frame, strategy, config, directory):
    signature = fold_signature(frame, strategy, config)
    settings = config["embeddings"]
    source = Path(config["artifact_dir"]) / "folds"
    if settings.get("reuse_original_folds", True):
        if not (source / f"{strategy}-{signature}.csv").exists() or not (source / f"{strategy}-{signature}.json").exists():
            raise FileNotFoundError(f"Original {strategy} fold artifacts unavailable for signature {signature}; direct comparability cannot be claimed. Restore artifacts/folds or explicitly use a separate noncomparable dev configuration.")
    else:
        source = directory / "folds"
        LOG.warning("Generating separate folds: this run is not directly comparable to historical experiments")
    assignments, metadata, signature = fold_assignments(frame, strategy, config, source)
    # Verify persisted IDs and labels' group mappings, not just counts.
    expected_reps = set(range(config["cv"]["repetitions"]))
    if set(assignments.repetition) != expected_reps:
        raise ValueError("Original fold repetitions are incomplete")
    for _, part in assignments.groupby("repetition"):
        ordered = part.sort_values("row_index")
        for column in ["compound_id", "structure_id", "scaffold"]:
            if not np.array_equal(ordered[column].to_numpy(), frame[column].to_numpy()):
                raise ValueError(f"Original fold {column} differs from current data")
    wanted = settings.get("outer_repetitions", list(range(config["cv"]["repetitions"])))
    if not wanted or not set(wanted) <= expected_reps or len(set(wanted)) != len(wanted):
        raise ValueError("outer_repetitions must be a distinct nonempty subset of original repetitions")
    return assignments[assignments.repetition.isin(wanted)].copy(), {
        "signature": signature, "source": str(source), "original_folds_reused": settings.get("reuse_original_folds", True),
        "evaluated_repetitions": wanted, "splits": metadata}


def morgan_inputs(frame, config):
    """Reuse the legacy Morgan cache without extracting unrelated fingerprints."""
    expected = feature_signature(config["features"])
    for path in sorted((Path(config["cache_dir"]) / "features").glob("*.joblib"), key=lambda p: p.stat().st_size):
        cache = joblib.load(path)
        if cache.signature == expected and set(frame.structure_id) <= set(cache.structure_ids):
            LOG.info("Reusing legacy Morgan features: %s", path)
            return cache.for_frame(frame).ecfp.toarray()
    LOG.info("Computing only Morgan binary features with original configuration")
    settings = config["features"]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=settings["morgan_radius"], fpSize=settings["morgan_bits"])
    return np.stack([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in frame.canonical_smiles])


def prepare(config, root):
    # Audit reuses its versioned molecular cache; direct reports go into this run.
    audit_config = deepcopy(config)
    audit_config["artifact_dir"] = str(root)
    tables, audit_report = audit(audit_config)
    settings = config["embeddings"]
    table = load_embeddings(settings["input"], tables["labeled"], trusted_sha256=settings.get("trusted_sha256", ""),
        prediction_ids=tables["unlabeled"].compound_id.tolist()+tables["leaderboard"].compound_id.tolist(),
        max_uncompressed_mb=settings.get("max_uncompressed_mb", 2048))
    table.report["leaderboard_rows_present"] = len(set(table.compound_ids) & set(tables["leaderboard"].compound_id))
    table.report["leaderboard_rows_expected"] = len(tables["leaderboard"])
    write_json(root / "coverage.json", table.report)
    pd.DataFrame.from_dict(table.report["representations"], orient="index").rename_axis("representation").to_csv(root / "coverage.csv")
    return tables, audit_report, table


def requested(settings):
    names = settings["enabled"]
    if not names or len(set(names)) != len(names) or set(names)-set(model_catalog())-{"LF"}:
        raise ValueError("Unknown, empty or duplicate embedding model list")
    if not {"M0", "M14"} <= set(names):
        raise ValueError("Include M0 and M14 for equivalent-population comparisons")
    if "LF" in names:
        candidates = settings.get("late_candidates", [])
        if not candidates or not set(candidates) <= set(names)-{"M0", "M14", "LF"}:
            raise ValueError("late_candidates must be an explicit subset of enabled new models")
    return names


def required_representations(names):
    return sorted({rep for name in names if name != "LF" for rep in model_catalog()[name]["components"]})


def historical_inner(frame, strategy, repetition, fold, train, inner, config):
    """Verify exact persisted inner memberships when the reference run is present."""
    if not config["embeddings"].get("reuse_original_folds", True):
        return "development folds; no historical comparison"
    reference = config["embeddings"].get("reference_run", "comparison/all_models")
    path = Path(config["artifact_dir"]) / reference / strategy / f"repeat{repetition}_fold{fold}" / "inner_folds.csv"
    if not path.exists():
        LOG.warning("Historical inner artifacts unavailable: %s; using original deterministic inner protocol", path)
        return "historical inner artifact unavailable; regenerated using unchanged protocol and seed"
    old = pd.read_csv(path).sort_values(["inner_fold", "row_index"]).reset_index(drop=True)
    new = pd.DataFrame([{"inner_fold": i, "row_index": int(train[j])} for i, (_, va) in enumerate(inner) for j in va])
    new = new.sort_values(["inner_fold", "row_index"]).reset_index(drop=True)
    if not old[["inner_fold", "row_index"]].equals(new):
        raise ValueError("Inner folds differ from original artifacts; investigate environment/protocol before claiming comparability")
    return "exact historical inner memberships verified"


def fit_suite(bank, train, y, groups, inner, config, names, seed):
    models, logits, selections, timings = {}, {}, {}, []
    with threadpool_limits(limits=config.get("threads", 2)):
        for name in names:
            if name == "LF":
                continue
            LOG.info("Selecting %s on %d training rows", name, len(train))
            with Measurement() as measurement:
                models[name], logits[name], selections[name] = select_representation(
                    name, bank, train, y, inner, groups, config, seed)
            timings.append({"model": name, "seconds": measurement.seconds,
                            "sampled_process_peak_rss_mb": measurement.peak,
                            "scope": "inner grid selection plus outer-training refit"})
        if "LF" in names:
            with Measurement() as measurement:
                models["LF"], logits["LF"], selections["LF"] = select_late_fusion(models, logits, y[train],
                    config["embeddings"]["late_candidates"], config["embeddings"].get("late_alphas", [0, 0.25, 0.5, 0.75, 1]))
            timings.append({"model": "LF", "seconds": measurement.seconds, "sampled_process_peak_rss_mb": measurement.peak,
                            "scope": "fusion selection only; base-model fitting timed separately"})
    return models, logits, selections, timings


def compare(frame, matrices, config, root, signature):
    names = requested(config["embeddings"])
    bank = KernelBank(matrices, signature, Path(config["cache_dir"]) / "embedding_kernels" / signature,
        cache_mb=config["embeddings"].get("kernel_cache_mb", 2048), memory_mb=config["embeddings"].get("kernel_memory_mb", 2048),
        batch_size=config["embeddings"].get("batch_size", 128))
    y, results, timings = frame.label.to_numpy(), [], []
    for strategy in config["cv"]["strategies"]:
        directory = root / strategy
        assignments, provenance = original_folds(frame, strategy, config, root)
        directory.mkdir(parents=True, exist_ok=True)
        assignments.to_csv(directory / "outer_folds.csv", index=False)
        groups = frame["structure_id" if strategy == "stratified" else "scaffold"].to_numpy()
        predictions, selections = [], []
        for (repetition, fold), rows in assignments.groupby(["repetition", "fold"]):
            valid = rows.row_index.to_numpy()
            train = np.setdiff1d(np.arange(len(frame)), valid)
            seed = config["seed"]+int(repetition)*1009+int(fold)*97
            inner, info = make_splits(y[train], groups[train], config["cv"]["inner_folds"], seed, config["cv"]["split_attempts"])
            info["historical_alignment"] = historical_inner(frame, strategy, repetition, fold, train, inner, config)
            LOG.info("Embedding benchmark %s repeat=%d fold=%d", strategy, repetition, fold)
            models, inner_logits, details, runtime = fit_suite(bank, train, y, groups, inner, config, names, seed)
            fold_dir = directory / f"repeat{repetition}_fold{fold}"
            fold_dir.mkdir()
            pd.DataFrame({"row_index": train, "compound_id": frame.compound_id.to_numpy()[train], **inner_logits}).to_csv(fold_dir / "inner_oof.csv", index=False)
            pd.DataFrame([{"inner_fold": i, "row_index": int(train[j]), "compound_id": frame.iloc[train[j]].compound_id}
                for i, (_, va) in enumerate(inner) for j in va]).to_csv(fold_dir / "inner_folds.csv", index=False)
            selections.append({"repetition": int(repetition), "fold": int(fold), "inner_split": info, "models": details})
            for name in names:
                started = time.perf_counter()
                with threadpool_limits(limits=config.get("threads", 2)):
                    logits = models[name].decision_indices(bank, valid)
                for timing in runtime:
                    if timing["model"] == name:
                        timing["outer_inference_seconds"] = time.perf_counter()-started
                if logits.shape != (len(valid),) or not np.isfinite(logits).all():
                    raise ValueError(f"Invalid outer predictions from {name}")
                predictions.extend({"model": name, "row_index": int(i), "compound_id": frame.iloc[i].compound_id,
                    "structure_id": frame.iloc[i].structure_id, "label": int(y[i]), "repetition": int(repetition),
                    "fold": int(fold), "logit": float(z), "score": float(expit(z))} for i, z in zip(valid, logits))
            timings.extend({"strategy": strategy, "repetition": int(repetition), "fold": int(fold), **row} for row in runtime)
            write_json(directory / "model_selection.json", selections)
            pd.DataFrame(predictions).to_csv(directory / "oof_partial.csv", index=False)
            pd.DataFrame(timings).to_csv(root / "runtime.csv", index=False)
            del models
        oof = pd.DataFrame(predictions)
        results.extend(report_strategy(oof, frame, directory, config, strategy, [r for r in timings if r["strategy"] == strategy]))
        (directory / "oof_partial.csv").unlink()
        provenance.update(config=config, versions=versions(), representation_signature=signature,
            requested_models=names, kernel_cache={"hits": bank.hits, "misses": bank.misses},
            uncertainty_groups="canonical chemical entity, matching historical intervals",
            preprocessing="imputer and scaler fitted separately on each inner/outer training partition",
            upstream_provenance="Precomputed embeddings frozen; Descriptors_030 selection/normalization undocumented",
            comparability="full repetitions only in full stage; screening is a subset, dev uses separate folds")
        write_json(directory / "provenance.json", provenance)
        pd.DataFrame(results).to_csv(root / "results.csv", index=False)
    summary_table(pd.DataFrame(results)).to_csv(root / "summary.csv", index=False)
    write_json(root / "complete.json", {"models": names, "strategies": config["cv"]["strategies"]})
    return pd.DataFrame(results)


def predict_checkpoint(checkpoint, table, tables, config, root, prediction_set):
    # Checkpoints, like the input pickle, must be local trusted artifacts.
    predictor = joblib.load(checkpoint)
    metadata = predictor["metadata"]
    if (metadata["training_signature"] != training_signature(tables["labeled"])
            or metadata["features"] != feature_signature(config["features"])):
        raise ValueError("Checkpoint training data or original Morgan configuration differs")
    query = tables[prediction_set]
    values = table.align(query.compound_id)
    values["Morgan"] = morgan_inputs(query, config)
    required = metadata["needed"]
    require_coverage(values, required, config["embeddings"].get("missing_policy", "error"))
    if any(values[name].shape[1] != metadata["dimensions"][name] for name in required):
        raise ValueError("Query representation dimensions differ from fitted models")
    for name, model in predictor["models"].items():
        with threadpool_limits(limits=config.get("threads", 2)):
            scores = expit(model.decision_function(values))
        if scores.shape != (len(query),) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid query scores from {name}")
        pd.DataFrame({"CatalogID": query.compound_id, "ActivityScore": scores}).to_csv(root/f"{name}_submission.csv", index=False)
    write_json(root/"prediction_metadata.json", {"rows": len(query), "calibrated": False, "official_schema_verified": False,
        "checkpoint_sha256": file_digest(checkpoint), "query_source_sha256": table.report["source"]["sha256"],
        "training_source_sha256": metadata["source_sha256"],
        "requirement": "query arrays must use the same upstream representation/normalization definitions as training"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inspect", "compare", "fit", "predict"])
    parser.add_argument("--config", default="configs/embeddings_screening.yaml")
    parser.add_argument("--input", help="Provenance-confirmed .pkl or .pkl.zip; overrides config")
    parser.add_argument("--trusted-sha256", help="Only supply after verifying source; overrides config hash")
    parser.add_argument("--run-name", default="run")
    parser.add_argument("--models", help="Explicit comma-separated shortlist, including M0 and M14")
    parser.add_argument("--checkpoint", help="Final predictor.joblib for predict")
    parser.add_argument("--prediction-set", choices=["leaderboard", "unlabeled"], default="leaderboard")
    args = parser.parse_args(argv)
    config = read_config(args.config)
    settings = config["embeddings"]
    if args.input:
        settings["input"] = args.input
    settings["input"] = str((Path(args.config).resolve().parent / config.get("project_root", "..") / settings["input"]).resolve())
    if args.trusted_sha256:
        settings["trusted_sha256"] = args.trusted_sha256
    if args.models:
        settings["enabled"] = args.models.split(",")
    root = output_root(config, args.run_name)
    if root.exists():
        raise FileExistsError(f"Output exists: {root}; choose a new --run-name. No results overwritten.")
    root.mkdir(parents=True)
    configure_logging(root / "execution.jsonl")
    write_json(root / "resolved_config.json", config)
    tables, audit_report, table = prepare(config, root)
    if args.command == "inspect":
        LOG.info("Representation coverage:\n%s", pd.read_csv(root / "coverage.csv").to_string(index=False))
        return
    if args.command == "predict":
        if not args.checkpoint:
            parser.error("predict requires --checkpoint from an explicit fit command")
        predict_checkpoint(args.checkpoint, table, tables, config, root, args.prediction_set)
        return
    names = requested(settings)
    frame = tables["labeled"]
    matrices = table.align(frame.compound_id)
    matrices["Morgan"] = morgan_inputs(frame, config)
    needed = required_representations(names)
    require_coverage(matrices, needed, settings.get("missing_policy", "error"))
    matrices = {name: matrices[name] for name in needed}
    signature = digest({"version": IMPLEMENTATION_VERSION, "archive_sha256": table.report["source"]["sha256"],
        "training": training_signature(frame), "feature_signature": feature_signature(config["features"]),
        "rdkit": rdBase.rdkitVersion, "versions": versions()})
    write_json(root / "run_manifest.json", {"representation_signature": signature, "audit_signature": audit_report["signature"],
        "models": names, "source_hash": table.report["source"]["sha256"]})
    if args.command == "compare":
        compare(frame, matrices, config, root, signature)
    elif args.command == "fit":
        train = np.arange(len(frame)); y = frame.label.to_numpy()
        groups = frame.structure_id.to_numpy()
        inner, info = make_splits(y, groups, config["cv"]["inner_folds"], config["seed"], config["cv"]["split_attempts"])
        bank = KernelBank(matrices, signature, Path(config["cache_dir"])/"embedding_kernels"/signature,
            cache_mb=settings.get("kernel_cache_mb", 2048), memory_mb=settings.get("kernel_memory_mb", 2048),
            batch_size=settings.get("batch_size", 128))
        models, logits, details, timing = fit_suite(bank, train, y, groups, inner, config, names, config["seed"])
        joblib.dump({"models": models, "metadata": {"training_signature": training_signature(frame),
            "features": feature_signature(config["features"]), "needed": needed, "source_sha256": table.report["source"]["sha256"],
            "dimensions": {name: values.shape[1] for name, values in matrices.items()}, "config": config}}, root/"predictor.joblib", compress=3)
        pd.DataFrame({"row_index": train, **logits}).to_csv(root/"inner_oof.csv", index=False)
        write_json(root/"model_selection.json", details); write_json(root/"inner_splits.json", info)
        pd.DataFrame(timing).to_csv(root/"runtime.csv", index=False)


if __name__ == "__main__":
    main()
