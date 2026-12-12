"""Aligned OOF reports and paired, chemical-entity bootstrap comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score

from .metrics import cluster_bootstrap, evaluate_metrics, plot_predictions, top_k_metrics
from .utils import write_json


def aligned_oof(oof, frame):
    required = {"model", "row_index", "compound_id", "structure_id", "label", "repetition", "fold", "logit"}
    if not required <= set(oof):
        raise ValueError("Incomplete OOF schema")
    if oof.duplicated(["model", "repetition", "row_index"]).any():
        raise ValueError("Duplicate OOF model/repetition/entity")
    expected_repetitions = set(oof.repetition)
    for _, rows in oof.groupby("model"):
        if set(rows.repetition) != expected_repetitions:
            raise ValueError("Models have different repetition populations")
    for _, rows in oof.groupby(["model", "repetition"]):
        rows = rows.sort_values("row_index")
        if not np.array_equal(rows.row_index, np.arange(len(frame))):
            raise ValueError("OOF evaluation populations differ")
        for col in ["compound_id", "structure_id", "label"]:
            if not np.array_equal(rows[col].to_numpy(), frame[col].to_numpy()):
                raise ValueError(f"OOF {col} alignment differs")
        if not np.isfinite(rows.logit).all():
            raise ValueError("Nonfinite OOF logits")
    pooled = oof.groupby(["model", "row_index"], as_index=False).agg(logit=("logit", "mean"), label=("label", "first"))
    pooled["compound_id"] = frame.compound_id.to_numpy()[pooled.row_index]
    pooled["structure_id"] = frame.structure_id.to_numpy()[pooled.row_index]
    pooled["score"] = expit(pooled.logit)
    return pooled


def top_membership(scores, k):
    """Expected membership at boundary ties, matching existing top-k metrics."""
    scores = np.asarray(scores)
    k = min(k, len(scores))
    boundary = np.partition(scores, len(scores)-k)[len(scores)-k]
    above, tied = scores > boundary, scores == boundary
    return above.astype(float) + tied * ((k-above.sum()) / tied.sum())


def paired_bootstrap(y, baseline, candidate, groups, *, samples, seed, top_k):
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    names = ["AP", *[f"recall@{k}" for k in top_k]]
    estimates = []
    for _ in range(samples):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))])
        if len(np.unique(y[idx])) != 2:
            continue
        delta = [average_precision_score(y[idx], candidate[idx])-average_precision_score(y[idx], baseline[idx])]
        delta.extend(top_k_metrics(y[idx], candidate[idx], k)["recall"] - top_k_metrics(y[idx], baseline[idx], k)["recall"] for k in top_k)
        estimates.append(delta)
    return {"valid_replicates": len(estimates), "requested_replicates": samples,
            "intervals_95": {name: np.quantile(np.asarray(estimates)[:, i], [0.025, 0.975]).tolist()
                             for i, name in enumerate(names)} if estimates else {},
            "method": "paired chemical-entity cluster bootstrap, fixed aligned OOF predictions",
            "limitations": "Conditional on fitted OOF models; no retraining or multiple-comparison correction. Exploratory, not independent-test evidence."}


def report_strategy(oof, frame, directory, config, strategy, runtime):
    directory.mkdir(parents=True, exist_ok=True)
    pooled = aligned_oof(oof, frame)
    oof.to_csv(directory / "oof_predictions.csv", index=False)
    pooled.to_csv(directory / "pooled_oof_predictions.csv", index=False)
    y, top_k = frame.label.to_numpy(), config["metrics"]["top_k"]
    logits = {name: part.sort_values("row_index").logit.to_numpy() for name, part in pooled.groupby("model")}
    metrics, results, fold_metrics = {}, [], []
    for (name, repetition, fold), rows in oof.groupby(["model", "repetition", "fold"]):
        fold_metrics.append({"model": name, "repetition": int(repetition), "fold": int(fold),
                             **evaluate_metrics(rows.label.to_numpy(), rows.score.to_numpy(), top_k)})
    for name, values in logits.items():
        stats = evaluate_metrics(y, expit(values), top_k, config["metrics"]["threshold"])
        uncertainty = cluster_bootstrap(y, expit(values), frame.structure_id.to_numpy(),
                                      config["cv"]["bootstrap_samples"], config["seed"], top_k)
        fold_ap = [row["AP"] for row in fold_metrics if row["model"] == name]
        repetition_ap = [evaluate_metrics(rows.label.to_numpy(), rows.score.to_numpy(), top_k)["AP"]
                         for _, rows in oof[oof.model == name].groupby("repetition")]
        metrics[name] = {"pooled": stats, "bootstrap": uncertainty,
                         "fold_AP_std": float(np.std(fold_ap, ddof=1)), "repetition_AP": repetition_ap}
        low, high = uncertainty["intervals_95"].get("AP", [None, None])
        times = [row for row in runtime if row["model"] == name]
        results.append({"strategy": strategy, "model": name,
            "development": config["embeddings"]["stage"] == "dev",
            "exploratory": config["embeddings"]["stage"] != "full" or name == "Descriptors_030_LR",
            **{key: stats[key] for key in ["AP", "ROC_AUC", "EF@1%", "EF@5%", *[f"recall@{k}" for k in top_k]]},
            "AP_fold_std": metrics[name]["fold_AP_std"], "AP_CI_low": low, "AP_CI_high": high,
            "runtime_seconds": sum(x["seconds"] for x in times),
            "sampled_process_peak_rss_mb": max((x["sampled_process_peak_rss_mb"] for x in times), default=0)})
    comparisons, recovered, paired = [], [], {}
    baseline = logits["M14"]
    for name, values in logits.items():
        if name == "M14":
            continue
        paired[name] = paired_bootstrap(y, expit(baseline), expit(values), frame.structure_id.to_numpy(),
            samples=config["cv"]["bootstrap_samples"], seed=config["seed"], top_k=top_k)
        base_stats, new_stats = metrics["M14"]["pooled"], metrics[name]["pooled"]
        low, high = paired[name]["intervals_95"].get("AP", [None, None])
        row = {"model": name, "strategy": strategy,
            "spearman": float(pd.Series(baseline).corr(pd.Series(values), method="spearman")) if np.std(values) and np.std(baseline) else None,
            "delta_AP": new_stats["AP"]-base_stats["AP"], "delta_AP_CI_low": low, "delta_AP_CI_high": high,
            "exploratory": True}
        for k in top_k:
            a, b = top_membership(expit(baseline), k), top_membership(expit(values), k)
            row[f"delta_recall@{k}"] = new_stats[f"recall@{k}"]-base_stats[f"recall@{k}"]
            for i in np.flatnonzero(y == 1):
                if a[i] != b[i]:
                    direction = ("new_only" if a[i] == 0 else "M14_only" if b[i] == 0
                                 else "new_higher_tie_membership" if b[i] > a[i] else "M14_higher_tie_membership")
                    recovered.append({"model": name, "k": k, "compound_id": frame.iloc[i].compound_id,
                        "M14_membership": a[i], "new_membership": b[i],
                        "direction": direction})
        comparisons.append(row)
    write_json(directory / "metrics.json", metrics)
    write_json(directory / "fold_metrics.json", fold_metrics)
    write_json(directory / "paired_bootstrap.json", paired)
    pd.DataFrame(comparisons).to_csv(directory / "complementarity.csv", index=False)
    pd.DataFrame(recovered, columns=["model", "k", "compound_id", "M14_membership", "new_membership", "direction"]).to_csv(directory / "complementary_positives.csv", index=False)
    plot_predictions(y, logits, directory / "plots")
    return results


def summary_table(results):
    keys = ["AP", "ROC_AUC", "recall@10", "recall@50", "recall@100", "EF@1%", "EF@5%", "runtime_seconds"]
    result = results.pivot(index="model", columns="strategy", values=[k for k in keys if k in results])
    result.columns = [f"{strategy}_{metric}" for metric, strategy in result.columns]
    if "scaffold_AP" in result:
        result = result.sort_values("scaffold_AP", ascending=False)
    for strategy in ["stratified", "scaffold"]:
        col = f"{strategy}_AP"
        if col in result and "M14" in result.index:
            result[f"{strategy}_delta_AP_vs_M14"] = result[col]-result.loc["M14", col]
    deltas = [f"{s}_delta_AP_vs_M14" for s in ["stratified", "scaffold"]]
    if set(deltas) <= set(result):
        result["AP_improves_both_splits"] = (result[deltas] > 0).all(axis=1)
    return result.reset_index()
