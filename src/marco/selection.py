"""Select heads / shrinkage using inner folds only, never outer-test labels."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from marco.backends import Corrector


def selection_key(record):
    # AP is primary. Log loss breaks ties, followed by smaller corrections.
    return (-record["inner_AP"], record["inner_log_loss"], record.get("scale", 0.), record["model"])


def teacher_record(tasks, y):
    aps, losses = [], []
    for task in tasks:
        target = y[task["valid"]]
        probabilities = task["valid_probability"]
        aps.append(float(average_precision_score(target, probabilities)))
        losses.append(float(log_loss(target, probabilities, labels=[0, 1])))
    return {"model": "teacher", "mode": "residual", "scale": 0.,
            "inner_AP": float(np.mean(aps)), "inner_log_loss": float(np.mean(losses)),
            "inner_delta_AP": 0., "params": {}, "backend": None, "feature": None, "job": None}


def select_head(tasks, features, y, backend, mode, settings, seed, threads, model_id):
    baseline = teacher_record(tasks, y)
    history, best, best_predictions = [], None, None
    scales = settings["correction_scales"] if mode == "residual" else [1.]
    for params in settings["backends"][backend]:
        fold_predictions = []
        for task, arrays in zip(tasks, features):
            offset = clipped_logit(task["cross_fit"].probabilities) if mode == "residual" else np.zeros(len(task["train"]))
            learner = Corrector(backend, params, seed, threads,
                settings.get("xgboost_device", "cpu")).fit(arrays[0], y[task["train"]], offset,
                                                          standalone=mode == "standalone")
            correction = learner.correction(arrays[1])
            valid_offset = clipped_logit(task["valid_probability"]) if mode == "residual" else np.zeros(len(task["valid"]))
            fold_predictions.append((valid_offset, correction))
        for scale in scales:
            aps, losses, rows = [], [], []
            for fold, (task, (offset, correction)) in enumerate(zip(tasks, fold_predictions)):
                probabilities = expit(offset+scale*correction)
                target = y[task["valid"]]
                aps.append(float(average_precision_score(target, probabilities)))
                losses.append(float(log_loss(target, probabilities, labels=[0, 1])))
                rows.extend({"row_index": int(i), "inner_fold": fold, "label": int(label),
                    "teacher_probability": float(teacher), "probability": float(probability)}
                    for i, label, teacher, probability in zip(task["valid"], target, task["valid_probability"], probabilities))
            record = {"model": model_id, "mode": mode, "backend": backend, "params": dict(params),
                "scale": float(scale), "inner_AP": float(np.mean(aps)),
                "inner_log_loss": float(np.mean(losses)), "inner_delta_AP": float(np.mean(aps)-baseline["inner_AP"]),
                "fold_AP": aps}
            history.append({**record, "params": json.dumps(params, sort_keys=True), "fold_AP": json.dumps(aps)})
            if best is None or selection_key(record) < selection_key(best):
                best, best_predictions = record, rows
    return best, pd.DataFrame(history), pd.DataFrame(best_predictions)
