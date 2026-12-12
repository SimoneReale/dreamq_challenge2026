"""Paired evaluation, calibration/ranking diagnostics, CSVs, and plots."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, average_precision_score
from dreamq.metrics import evaluate_metrics, top_k_metrics, plot_predictions
from dreamq.utils import write_json


def metrics(y, probabilities, top_k):
    result = evaluate_metrics(y, probabilities, top_k)
    result["brier"] = float(brier_score_loss(y, probabilities))
    for k in top_k:
        result[f"hits@{k}"] = top_k_metrics(y, probabilities, k)["precision"]*min(k,len(y))
    return result


def paired_bootstrap(frame, samples, seed):
    """Resample identities with the SAME draw for every model and its teacher."""
    rng = np.random.default_rng(seed)
    base = frame[frame.model == "M0"].sort_values("row_index")
    identities = base.structure_id.to_numpy()
    unique = np.unique(identities)
    members = [np.flatnonzero(identities == group) for group in unique]
    y = base.label.to_numpy()
    probabilities = {model: group.sort_values("row_index").combined_probability.to_numpy()
                     for model, group in frame.groupby("model")}
    rows = {name: [] for name in probabilities}
    for _ in range(samples):
        idx = np.concatenate([members[i] for i in rng.integers(0,len(unique),len(unique))])
        if len(np.unique(y[idx])) < 2:
            continue
        baseline = average_precision_score(y[idx], probabilities["M0"][idx])
        for name, values in probabilities.items():
            rows[name].append(average_precision_score(y[idx],values[idx])-baseline)
    return {name:{"AP_delta_95": np.quantile(values,[.025,.975]).tolist() if values else None,
                  "valid_replicates":len(values)} for name,values in rows.items()}


def residual_diagnostics(frame, top_k):
    rows, calibration, similarity = [], [], []
    for (fold, model), group in frame.groupby(["fold", "model"]):
        y = group.label.to_numpy()
        true_residual = y-group.tanimoto_probability.to_numpy()
        predicted_residual = group.combined_probability-group.tanimoto_probability
        correlation = spearmanr(true_residual, predicted_residual).statistic if predicted_residual.std() > 1e-15 else None
        if correlation is not None and not np.isfinite(correlation):
            correlation = None
        teacher_top = set(group.nlargest(min(top_k,len(group)), "tanimoto_score").row_index)
        combined_top = set(group.nlargest(min(top_k,len(group)), "combined_score").row_index)
        hits = set(group.loc[group.label == 1,"row_index"])
        misses = set(group.loc[group.label == 0,"row_index"])
        rows.append({"fold":fold,"model":model,"spearman_probability_residual":correlation,
                     "top_k":min(top_k,len(group)), "teacher_missed_hits_recovered": sorted((combined_top-teacher_top)&hits),
                     "teacher_false_positives_demoted":sorted((teacher_top-combined_top)&misses),
                     "threshold_false_negatives_recovered":int(((group.tanimoto_probability<.5)&(group.combined_probability>=.5)&(group.label==1)).sum()),
                     "threshold_false_positives_demoted":int(((group.tanimoto_probability>=.5)&(group.combined_probability<.5)&(group.label==0)).sum())})
        # Fixed bins, not selected using validation labels.
        for low, high in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
            part = group[(group.combined_probability >= low)&((group.combined_probability < high) | ((high == 1)&(group.combined_probability == 1)))]
            if len(part):
                calibration.append({"fold":fold,"model":model,"low":low,"high":high,"n":len(part),
                    "mean_probability":part.combined_probability.mean(),"observed_rate":part.label.mean()})
        for low, high in [(0,.2),(.2,.4),(.4,.6),(.6,1.000001)]:
            part = group[(group.max_tanimoto_to_training_hits>=low)&(group.max_tanimoto_to_training_hits<high)]
            if len(part):
                similarity.append({"fold":fold,"model":model,"low":low,"high":high,"n":len(part),
                    "positives":int(part.label.sum()), "AP":float(average_precision_score(part.label,part.combined_probability)) if part.label.nunique()==2 else None})
    return rows, pd.DataFrame(calibration), pd.DataFrame(similarity)


def export_results(predictions, fold_metrics, root, settings, seed):
    root = Path(root)
    frame = pd.DataFrame(predictions)
    frame.sort_values("combined_score",ascending=False).to_csv(root/"ranked_validation.csv",index=False)
    folds = pd.DataFrame(fold_metrics)
    folds.to_csv(root/"fold_metrics.csv",index=False)
    uncertainty = paired_bootstrap(frame, settings["bootstrap_samples"],seed)
    write_json(root/"paired_uncertainty.json", {"estimates":uncertainty,
        "method":"Paired chemical-identity percentile bootstrap on fixed OOF predictions",
        "limitations":"Conditions on trained models; excludes refit/selection uncertainty and scaffold dependence. Correlated folds do not establish statistical significance."})
    baseline = folds[folds.model=="M0"].set_index("fold").AP
    aggregate = []
    for model, group in frame.groupby("model"):
        values = metrics(group.label.to_numpy(),group.combined_probability.to_numpy(),settings["top_k"])
        part = folds[folds.model==model].set_index("fold")
        values.update(model=model, fold_AP_mean=float(part.AP.mean()),fold_AP_sd=float(part.AP.std(ddof=0)),
                      paired_fold_AP_deltas=(part.AP-baseline).tolist(), **uncertainty[model])
        aggregate.append(values)
    table = pd.DataFrame(aggregate)
    table.to_csv(root/"results.csv",index=False)
    write_json(root/"results.json",aggregate)
    write_json(root/"residual_diagnostics.json",residual_diagnostics(frame,settings["top_k"][0])[0])
    _, calibration, similarity = residual_diagnostics(frame,settings["top_k"][0])
    calibration.to_csv(root/"calibration.csv",index=False)
    similarity.to_csv(root/"similarity_metrics.csv",index=False)
    sorted_frame = frame.sort_values("row_index")
    first = sorted_frame[sorted_frame.model=="M0"]
    plot_predictions(first.label.to_numpy(),{model:group.combined_score.to_numpy() for model,group in sorted_frame.groupby("model")},root)
    plot_diagnostics(frame,folds,calibration,similarity,root)
    return table


def plot_diagnostics(frame, folds, calibration, similarity, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name in ["teacher_residuals", "corrections", "residual_scatter", "similarity_performance", "calibration", "fold_comparison"]:
        fig, ax = plt.subplots(figsize=(7,5))
        if name == "teacher_residuals":
            data = frame[frame.model=="M0"]
            ax.hist(data.label-data.tanimoto_probability,bins=30)
            ax.set(xlabel="Held-out teacher probability residual",ylabel="Count")
        elif name in ("corrections", "residual_scatter"):
            for model, data in frame.groupby("model"):
                if model == "M0":
                    continue
                if name == "corrections":
                    ax.hist(data.quantum_correction,bins=30,alpha=.35,label=model)
                    ax.set(xlabel="Additive logit correction",ylabel="Count")
                else:
                    ax.scatter(data.label-data.tanimoto_probability,data.combined_probability-data.tanimoto_probability,s=7,alpha=.3,label=model)
                    ax.set(xlabel="True probability residual",ylabel="Predicted probability correction")
            ax.legend()
        elif name == "similarity_performance":
            for model,data in similarity.groupby("model"):
                means = data.groupby("low").AP.mean()
                ax.plot(means.index,means.values,"o-",label=model)
            ax.set(xlabel="Similarity bin lower bound (to training hits)",ylabel="Mean fold AP"); ax.legend()
        elif name == "calibration":
            for model,data in calibration.groupby("model"):
                ax.scatter(data.mean_probability,data.observed_rate,s=10,label=model)
            ax.plot([0,1],[0,1],"--",c="grey"); ax.legend()
            ax.set(xlabel="Mean predicted sigmoid output",ylabel="Observed hit rate")
        else:
            folds.pivot(index="fold",columns="model",values="AP").plot.bar(ax=ax)
            ax.set(ylabel="Average precision")
        fig.tight_layout(); fig.savefig(root/f"{name}.png",dpi=140); plt.close(fig)


def plot_training(history, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = pd.DataFrame(history)
    data.to_csv(root/"training_curves.csv",index=False)
    if data.empty:
        return
    for phase, part in data.groupby("phase"):
        fig,ax = plt.subplots(figsize=(6,4))
        columns = (["outer_loss","outer_AP"] if "outer_AP" in part else ["outer_loss"]) if phase == "bilevel" else ["train_CKA","valid_CKA"]
        for column in columns:
            ax.plot(part.step,part[column],label=column)
        ax.set(xlabel="Optimization step",ylabel=phase); ax.legend()
        fig.tight_layout(); fig.savefig(root/f"{phase}.png",dpi=140); plt.close(fig)
