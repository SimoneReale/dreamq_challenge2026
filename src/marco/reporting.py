"""OOF comparisons, paired uncertainty, calibration and feature-quality tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_recall_curve, auc
from dreamq.metrics import evaluate_metrics, top_k_metrics, plot_predictions
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.residual_quantum_kernel.checkpoints import atomic_csv, atomic_json


def metrics(y, probability, top_k):
    result = evaluate_metrics(y, probability, top_k)
    precision, recall, _ = precision_recall_curve(y, probability)
    result.update(log_loss=float(log_loss(y, probability, labels=[0, 1])),
        brier=float(brier_score_loss(y, probability)), PR_AUC=float(auc(recall, precision)))
    for k in top_k:
        result[f"hits@{k}"] = top_k_metrics(y, probability, k)["precision"]*min(k, len(y))
    result.pop("confusion_matrix")
    return result


def _paired_uncertainty(frame, samples, seed, strategy):
    teacher = frame[frame.model == "teacher"].sort_values("row_index")
    y = teacher.label.to_numpy()
    grouping = teacher["scaffold" if strategy == "scaffold" else "structure_id"].to_numpy()
    groups = np.unique(grouping)
    members = [np.flatnonzero(grouping == group) for group in groups]
    names = [name for name in ("selected_any_residual", "selected_quantum_residual") if name in set(frame.model)]
    predictions = {name: frame[frame.model == name].sort_values("row_index").probability.to_numpy() for name in names}
    baseline = teacher.probability.to_numpy()
    estimates = {name: [] for name in names}
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        indices = np.concatenate([members[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(y[indices])) < 2:
            continue
        teacher_AP = average_precision_score(y[indices], baseline[indices])
        for name in names:
            estimates[name].append(float(average_precision_score(y[indices], predictions[name][indices])-teacher_AP))
    return {name: {"delta_AP_95": np.quantile(values, [.025, .975]).tolist() if values else None,
                   "valid_replicates": len(values)} for name, values in estimates.items()}


def export(predictions, root, settings, config):
    root = Path(root)
    import gzip
    output = root/"oof_predictions.csv.gz"
    temporary = root/"oof_predictions.tmp.csv.gz"
    groups_iterator = predictions.groupby(["seed", "strategy"], sort=True) if isinstance(predictions, pd.DataFrame) else predictions
    fold_rows, seed_rows, uncertainty, calibration = [], [], {}, []
    first = True
    for (seed, strategy), part in groups_iterator:
        saved_oof = part if settings.get("export_all_oof", True) else part[part.model.eq("teacher") | part.model.str.startswith("selected_")]
        with gzip.open(temporary, "wt" if first else "at") as stream:
            saved_oof.to_csv(stream, index=False, header=first)
        first = False
        teacher = part[part.model == "teacher"].sort_values("row_index")
        teacher_stats = metrics(teacher.label.to_numpy(), teacher.probability.to_numpy(), settings["top_k"])
        expected = teacher.row_index.to_numpy()
        teacher_folds = {fold: metrics(group.label.to_numpy(), group.probability.to_numpy(), settings["top_k"])
                         for fold, group in teacher.groupby("fold")}
        for model, subset in part.groupby("model", sort=True):
            subset = subset.sort_values("row_index")
            if not np.array_equal(subset.row_index.to_numpy(), expected) or subset.row_index.duplicated().any():
                raise ValueError(f"OOF coverage differs for {model}")
            stats = metrics(subset.label.to_numpy(), subset.probability.to_numpy(), settings["top_k"])
            APs = []
            for fold, group in subset.groupby("fold"):
                measured = metrics(group.label.to_numpy(), group.probability.to_numpy(), settings["top_k"])
                APs.append(measured["AP"])
                measured["delta_AP"] = measured["AP"]-teacher_folds[fold]["AP"]
                for k in settings["top_k"]:
                    measured[f"delta_hits@{k}"] = measured[f"hits@{k}"]-teacher_folds[fold][f"hits@{k}"]
                fold_rows.append({"seed": int(seed), "strategy": strategy, "fold": int(fold), "model": model, **measured})
            stats.update(delta_AP=stats["AP"]-teacher_stats["AP"], fold_AP_mean=float(np.mean(APs)),
                         fold_AP_sd=float(np.std(APs)), mode=subset["mode"].iloc[0])
            for k in settings["top_k"]:
                stats[f"delta_hits@{k}"] = stats[f"hits@{k}"]-teacher_stats[f"hits@{k}"]
            seed_rows.append({"seed": int(seed), "strategy": strategy, "model": model, **stats})
            if model == "teacher" or model.startswith("selected_"):
                for lower, upper in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
                    selected = subset[(subset.probability >= lower)&(subset.probability <= upper if upper == 1 else subset.probability < upper)]
                    if len(selected):
                        calibration.append({"seed": int(seed), "strategy": strategy, "model": model,
                            "low": lower, "high": upper, "n": len(selected),
                            "mean_probability": float(selected.probability.mean()), "observed_rate": float(selected.label.mean())})
        uncertainty[f"{strategy}/seed_{seed}"] = _paired_uncertainty(part, settings["bootstrap_samples"], int(seed), strategy)
        selected = part[part.model.eq("teacher") | part.model.str.startswith("selected_")]
        plot_predictions(teacher.label.to_numpy(), {name: clipped_logit(group.sort_values("row_index").probability.to_numpy())
            for name, group in selected.groupby("model")}, root/"plots"/f"seed_{seed}"/strategy)
    temporary.replace(output)
    atomic_json(root/"oof_storage.json", {"root_csv_scope": "all models" if settings.get("export_all_oof", True) else "teacher and inner-selected pipelines",
        "all_model_predictions": "seed_*/{strategy}/fold_*/predictions.npz" if settings.get("compressed_checkpoints", False) else "seed_*/{strategy}/fold_*/predictions.csv",
        "npz_layout": "models[i], probability[i, :], row_index[:]; teacher_probability[:]; metadata in prediction_metadata.json and all_selections.json"})
    folds, seeds = pd.DataFrame(fold_rows), pd.DataFrame(seed_rows)
    atomic_csv(root/"fold_metrics.csv", folds)
    atomic_csv(root/"results_by_seed.csv", seeds)
    atomic_csv(root/"calibration.csv", pd.DataFrame(calibration))
    numeric = [column for column in seeds.select_dtypes(include="number").columns if column != "seed"]
    aggregate = seeds.groupby(["strategy", "model"], as_index=False)[numeric].mean()
    sensitivity = seeds.groupby(["strategy", "model"]).AP.agg(lambda x: float(np.std(x, ddof=0)))
    aggregate["AP_seed_sd"] = [sensitivity.loc[(row.strategy, row.model)] for row in aggregate.itertuples()]
    aggregate["seeds"] = len(settings["seeds"])
    aggregate = aggregate.sort_values(["strategy", "AP"], ascending=[True, False])
    atomic_csv(root/"results.csv", aggregate)
    atomic_json(root/"paired_uncertainty.json", {"method": "Paired cluster percentile bootstrap of fixed OOF predictions",
        "cluster": "Chemical identity for stratified; Murcko scaffold for scaffold holdout",
        "requested_replicates": settings["bootstrap_samples"], "selected_pipelines_only": True,
        "limitations": "Conditional on fitted models; excludes training/selection uncertainty. Few positives and large scaffold groups can make intervals unstable.",
        "results": uncertainty})
    diagnostics = []
    for path in sorted(root.glob("seed_*/*/fold_*/features/final/*/*/diagnostics.json")):
        data = json.loads(path.read_text())
        parts = path.relative_to(root).parts
        row = {"seed": int(parts[0].removeprefix("seed_")), "strategy": parts[1],
               "fold": int(parts[2].removeprefix("fold_")), "diagnostics_file": str(path.relative_to(root))}
        row.update({name: value for name, value in data.items() if isinstance(value, (str, int, float, bool)) or value is None})
        for item in data.get("shot_stability", {}).get("results", []):
            row[f"shot_rmse_{item['shots_per_observable']}"] = item["rmse_mean"]
            row[f"shot_kernel_CKA_{item['shots_per_observable']}"] = item["kernel_CKA_mean"]
        diagnostics.append(row)
    atomic_csv(root/"feature_diagnostics.csv", pd.DataFrame(diagnostics))
    selected = aggregate[aggregate.model.isin(["teacher", "selected_any_residual", "selected_quantum_residual"])]
    report = ["# PCA / PLS / quantum feature experiments", "",
        "Synthetic or reduced-data runs are implementation checks, not estimates at the full-data prevalence.",
        "Model selection uses inner folds only. Outer OOF results evaluate the complete selection procedure.",
        "AP below averages seed-level pooled OOF AP; fold means and seed sensitivity are reported separately.", "",
        "| Strategy | Pipeline | AP | Delta AP vs teacher |", "|---|---|---:|---:|"]
    report += [f"| {r.strategy} | {r.model} | {r.AP:.6f} | {r.delta_AP:+.6f} |" for r in selected.itertuples()]
    report += ["", "Feature CKA/rank diagnostics do not establish predictive benefit. Shot diagnostics model independent ideal Pauli measurements, not noisy hardware.",
               "Fresh full-data refits, if configured, select using internal CV and have no independent performance estimate."]
    (root/"report.md").write_text("\n".join(report)+"\n")
    return aggregate
