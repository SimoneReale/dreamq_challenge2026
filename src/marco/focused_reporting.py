"""Paired contrasts on identical OOF rows, with cluster-conditional intervals."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from dreamq.residual_quantum_kernel.checkpoints import atomic_csv, atomic_json
from marco.reporting import export, metrics


def paired_contrasts(part, contrasts, samples, seed, strategy, top_k):
    grouped = {str(name): group.sort_values("row_index") for name, group in part.groupby("model")}
    teacher = grouped["teacher"]
    expected = teacher.row_index.to_numpy()
    for name, group in grouped.items():
        if (group.row_index.duplicated().any() or not np.array_equal(group.row_index.to_numpy(), expected)
                or not np.array_equal(group.label.to_numpy(), teacher.label.to_numpy())
                or not np.array_equal(group.fold.to_numpy(), teacher.fold.to_numpy())):
            raise ValueError(f"Unpaired predictions for {name}")
    labels = teacher.label.to_numpy()
    cluster = teacher["scaffold" if strategy == "scaffold" else "structure_id"].to_numpy()
    members = [np.flatnonzero(cluster == value) for value in np.unique(cluster)]
    estimates = {f"{a}-{b}": [] for a, b in contrasts}
    probabilities = {name: group.probability.to_numpy() for name, group in grouped.items()}
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        rows = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        if len(np.unique(labels[rows])) < 2:
            continue
        needed = {name for pair in contrasts for name in pair}
        aps = {name: average_precision_score(labels[rows], probabilities[name][rows]) for name in needed}
        for a, b in contrasts:
            estimates[f"{a}-{b}"].append(float(aps[a]-aps[b]))
    records, folds, intervals = [], [], {}
    for a, b in contrasts:
        key = f"{a}-{b}"
        stat_a = metrics(labels, probabilities[a], top_k)
        stat_b = metrics(labels, probabilities[b], top_k)
        row = {"seed": seed, "strategy": strategy, "candidate": a, "reference": b,
               "AP_candidate": stat_a["AP"], "AP_reference": stat_b["AP"],
               "delta_AP": stat_a["AP"]-stat_b["AP"], "pool_size": len(labels)}
        for k in top_k:
            row[f"delta_hits@{k}"] = stat_a[f"hits@{k}"]-stat_b[f"hits@{k}"]
        records.append(row)
        for fold in np.unique(teacher.fold):
            rows = teacher.fold.to_numpy() == fold
            fa = metrics(labels[rows], probabilities[a][rows], top_k)
            fb = metrics(labels[rows], probabilities[b][rows], top_k)
            folds.append({"seed": seed, "strategy": strategy, "fold": int(fold), "candidate": a,
                "reference": b, "delta_AP": fa["AP"]-fb["AP"], "pool_size": int(rows.sum()),
                **{f"delta_hits@{k}": fa[f"hits@{k}"]-fb[f"hits@{k}"] for k in top_k}})
        values = estimates[key]
        # A simultaneous conservative interval is diagnostic only; the tiny
        # extreme tails can be poorly resolved with the configured finite B.
        adjusted_tail = .05/(2*len(contrasts))
        intervals[key] = {"delta_AP_95": np.quantile(values, [.025, .975]).tolist() if values else None,
            "bonferroni_percentile_interval": np.quantile(values, [adjusted_tail, 1-adjusted_tail]).tolist() if values else None,
            "family_size": len(contrasts), "valid_replicates": len(values)}
    return records, folds, intervals


def export_stage(prediction_groups, root, settings, config, stage):
    root = Path(root)
    # The focused bootstrap below includes every prespecified contrast, rather
    # than duplicating the older selected-vs-teacher-only bootstrap.
    reporting_settings = {**settings, "bootstrap_samples": 0}
    table = export(prediction_groups(), root, reporting_settings, config)
    contrasts = [list(pair) for pair in config["focused"]["contrasts"][stage]]
    if stage == "direct":
        contrasts += [["selected_any_residual", "teacher"], ["selected_quantum_residual", "teacher"]]
    else:
        contrasts += [["selected_any_residual", "C"], ["selected_quantum_residual", "C"]]
    rows, folds, intervals = [], [], {}
    for (seed, strategy), part in prediction_groups():
        measured, per_fold, conditional = paired_contrasts(part, contrasts,
            settings["bootstrap_samples"], int(seed), strategy, settings["top_k"])
        rows.extend(measured)
        folds.extend(per_fold)
        intervals[f"{strategy}/seed_{seed}"] = conditional
    seeds, fold_table = pd.DataFrame(rows), pd.DataFrame(folds)
    summary = seeds.groupby(["strategy", "candidate", "reference"], as_index=False).agg(
        delta_AP_mean=("delta_AP", "mean"), delta_AP_min=("delta_AP", "min"),
        delta_AP_max=("delta_AP", "max"), positive_seeds=("delta_AP", lambda v: int((v > 0).sum())),
        seeds=("seed", "nunique"))
    atomic_csv(root/"paired_contrasts_by_seed.csv", seeds)
    atomic_csv(root/"paired_contrasts_by_fold.csv", fold_table)
    atomic_csv(root/"paired_contrasts_summary.csv", summary)
    atomic_json(root/"contrast_bootstrap.json", {"method": "Paired cluster percentile bootstrap of fixed OOF predictions",
        "cluster": "scaffold for scaffold, chemical identity for stratified", "requested_replicates": settings["bootstrap_samples"],
        "multiplicity": "Bonferroni percentile bounds within the prespecified stage contrast family, separately per seed/split",
        "limitations": "Exploratory; no untouched test. Fixed-prediction intervals exclude retraining/selection uncertainty. Seeds reuse rows. Extreme adjusted tails have limited Monte Carlo resolution. No independent-fold p-values.",
        "contrasts": contrasts, "results": intervals})
    atomic_json(root/"oof_storage.json", {"root_csv_scope": "all evaluated candidates and operational selectors",
        "all_model_predictions": "seed_*/{strategy}/fold_*/predictions.npz",
        "metadata": "metadata.json; selections.json; decisions.json in each fold directory",
        "features_and_training_audits": "../nodes/seed_*/{strategy}/fold_* (shared across studies)"})
    atomic_json(root/"paired_uncertainty.json", {"see": "contrast_bootstrap.json", "selected_pipelines_only": False})
    lines = [f"# Focused PLS12 study: {stage}", "", "Exploratory evaluation on reused development data; no confirmatory holdout.",
        "AP averages pooled OOF AP across seeds. Seeds and folds are not independent samples.",
        "Hits@30/100 in results.csv refer to the full OOF pool; fold_metrics.csv uses each outer fold's pool.", "",
        "| Split | Model | AP | Delta AP vs teacher |", "|---|---|---:|---:|"]
    lines += [f"| {r.strategy} | {r.model} | {r.AP:.6f} | {r.delta_AP:+.6f} |" for r in table.itertuples()]
    lines += ["", "Paired ablations and classical controls: paired_contrasts_summary.csv / paired_contrasts_by_seed.csv.",
        "Conditional cluster bootstrap: contrast_bootstrap.json. The two primary direct contrasts are QA_concat-C and C-teacher on scaffold.",
        "Only operational selectors apply the prespecified conservative gate. Individual candidates use their own inner-selected shrinkage.",
        "Incremental offsets cross-fit the complete tuned classical pipeline. Zero incremental scale exactly returns C.",
        "Final full-data refits have no additional independent performance estimate."]
    (root/"report.md").write_text("\n".join(lines)+"\n")
    return table
