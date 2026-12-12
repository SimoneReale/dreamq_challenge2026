"""Explicit grids for nested PCA/PLS and quantum feature experiments."""
from copy import deepcopy
import importlib.util
import math
import re
from dreamq.utils import read_config
from marco.preprocessing import feature_spec


FEATURES = ("raw", "pca8", "quantum_fixed_z", "quantum_fixed_rich",
            "quantum_residual_z", "quantum_residual_rich")
BACKENDS = ("logistic", "ridge", "xgboost", "lightgbm")


def load_config(path):
    config = read_config(path)
    q = config["marco"]
    defaults = {"resume": True, "synthetic": False, "max_samples": None,
        "families": ["rdkit", "extended", "pharm2d", "morgan"],
        "input_budgets": [64, 128, 256, 512, 2048, None], "pharm2d_bits": 2048,
        "features": list(FEATURES), "modes": ["residual", "standalone"],
        "seeds": [config["seed"]], "correction_scales": [0., .25, .5, 1.],
        "alignment_scales": [[1., 1.], [.5, 1.], [2., 1.], [1., .5], [1., 2.]],
        "alignment_samples": 64, "alignment_penalty": .0001,
        "quantum_block_size": 64, "diagnostic_samples": 128, "permutations": 20,
        "shots": [256, 1024, 4096], "perturbation": .01,
        "feature_seed_stability": True, "max_dense_mb": 1024,
        "quantum_device": "cpu", "xgboost_device": "cpu", "alignment_sampling": "uniform",
        "compressed_checkpoints": False,
        "bootstrap_samples": 500, "top_k": [10, 30, 50, 100],
        "teacher": {"teacher_C": 1., "teacher_folds": 3, "calibration_folds": 3,
                    "calibration_strategy": "sigmoid", "calibration_C": 1000.},
        "backends": {"logistic": [{"regularization": .001}, {"regularization": .01}],
            "ridge": [{"alpha": 1.}, {"alpha": 10.}],
            "xgboost": [{"n_estimators": 100, "max_depth": 2, "learning_rate": .03, "reg_lambda": 10.},
                        {"n_estimators": 200, "max_depth": 3, "learning_rate": .03, "reg_lambda": 10.}],
            "lightgbm": [{"n_estimators": 100, "num_leaves": 7, "learning_rate": .03, "reg_lambda": 10.},
                         {"n_estimators": 200, "num_leaves": 15, "learning_rate": .03, "reg_lambda": 10.}]}}
    for name, value in defaults.items():
        q.setdefault(name, deepcopy(value))
    q["teacher"] = {**defaults["teacher"], **q["teacher"]}
    if not q["families"] or not set(q["families"]) <= {"rdkit", "extended", "pharm2d", "morgan"}:
        raise ValueError("Unknown or empty input families")
    if not q["features"] or len(set(q["features"])) != len(q["features"]):
        raise ValueError("Unknown or empty feature variants")
    specs = [feature_spec(name) for name in q["features"]]
    if any(b is not None and b < max((s["components"] or 0) for s in specs) for b in q["input_budgets"]):
        raise ValueError("Input budgets must accommodate every requested component count")
    for key in ("quantum_device", "xgboost_device"):
        if q[key] != "cpu" and not re.fullmatch(r"cuda(?::[0-9]+)?", q[key]):
            raise ValueError(f"Invalid {key}")
    if q["alignment_sampling"] not in ("uniform", "active_hard_random"):
        raise ValueError("Unknown alignment sampling")
    if not q["modes"] or not set(q["modes"]) <= {"residual", "standalone"}:
        raise ValueError("Unknown or empty model modes")
    if "residual" not in q["modes"]:
        raise ValueError("The experiment must include residual correctors")
    if not q["backends"] or not set(q["backends"]) <= set(BACKENDS) or any(not v for v in q["backends"].values()):
        raise ValueError("Unknown backend or empty backend grid")
    if not q["input_budgets"] or any(b is not None and (not isinstance(b, int) or b < 8) for b in q["input_budgets"]):
        raise ValueError("Input budgets must be at least eight")
    if (not q["correction_scales"] or 0 not in q["correction_scales"] or
            any(not math.isfinite(s) or s < 0 for s in q["correction_scales"])):
        raise ValueError("Correction scales must be nonnegative and include zero")
    if not q["alignment_scales"] or any(len(s) != 2 or any(not math.isfinite(v) or v <= 0 for v in s) for s in q["alignment_scales"]):
        raise ValueError("Alignment needs positive angle/coupling scale pairs")
    if (not q["seeds"] or len(set(q["seeds"])) != len(q["seeds"]) or
            not all(isinstance(s, int) and 0 <= s < 2**32-100000 for s in q["seeds"])):
        raise ValueError("Seeds must be distinct nonnegative integers below 2**32-100000")
    for name in ("quantum_block_size", "alignment_samples", "diagnostic_samples", "max_dense_mb"):
        if q[name] < 1:
            raise ValueError(f"{name} must be positive")
    if q["alignment_samples"] < 2 or q["diagnostic_samples"] < 2:
        raise ValueError("Alignment and diagnostics require at least two samples")
    if (not math.isfinite(q["alignment_penalty"]) or q["alignment_penalty"] < 0 or
            not math.isfinite(q["perturbation"]) or q["perturbation"] < 0):
        raise ValueError("Alignment penalty and perturbation must be finite and nonnegative")
    if q["pharm2d_bits"] < 8 or not q["top_k"] or any(k < 1 for k in q["top_k"]):
        raise ValueError("Invalid fingerprint width or screening budgets")
    if q.get("refit_strategy", "scaffold") not in ("stratified", "scaffold"):
        raise ValueError("Invalid full-data refit strategy")
    if q["permutations"] < 0 or q["bootstrap_samples"] < 0 or any(s < 1 for s in q["shots"]):
        raise ValueError("Invalid diagnostic sampling budget")
    if config["cv"]["repetitions"] != 1:
        raise ValueError("Use marco.seeds for repetition; cv.repetitions must equal one")
    if not config["cv"]["strategies"] or not set(config["cv"]["strategies"]) <= {"stratified", "scaffold"}:
        raise ValueError("Unknown or empty split strategies")
    return config


def check_dependencies(settings):
    required = {name for name in settings["backends"] if name in ("xgboost", "lightgbm")}
    if any(f.startswith("quantum") for f in settings["features"]):
        required.add("qiskit")
    missing = sorted(name for name in required if importlib.util.find_spec(name) is None)
    if missing:
        raise ImportError(f"Missing experiment dependencies: {', '.join(missing)}. Install pip install -e '.[quantum,trees]'")
    for key in ("quantum_device", "xgboost_device"):
        if settings.get(key, "cpu") != "cpu":
            from marco.simulation import cuda_info
            cuda_info(settings[key])
    if settings.get("xgboost_device", "cpu") != "cpu":
        import xgboost
        if not xgboost.build_info().get("USE_CUDA", False):
            raise RuntimeError("CUDA XGBoost requested but installed XGBoost has no CUDA support")
