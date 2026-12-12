"""Configuration inherits the repository schema and supports YAML extends."""
from dreamq.utils import read_config


def load_config(path):
    config = read_config(path)
    q = config["ra_qkl"]
    defaults = {"inner_solver":"sgd","landmark_strategy":"uniform","landmark_positive_fraction":.25,
                "selection_enabled":False,"gamma_candidates":[q["gamma"]],
                "alpha_regularization_candidates":[q["alpha_regularization"]],"correction_scales":[1.],
                "bilevel_min_delta":q["min_delta"],"bilevel_min_steps":0,
                "bilevel_theta_regularization":q["theta_regularization"],"bilevel_selection_metric":"BCE",
                "resume":False,"representation":{"kind":"compact","compression":"none","components":8}}
    for name,value in defaults.items():
        q.setdefault(name,value)
    representation = q['representation']
    representation.setdefault('compression','none')
    representation.setdefault('components',8)
    if representation['kind'] not in ('compact','extended','pharm2d','clamp'):
        raise ValueError('Unknown residual representation')
    if representation['compression'] not in ('none','pca','svd') or representation['components'] < 1:
        raise ValueError('Invalid representation compression')
    if q['bilevel_selection_metric'] not in ('BCE','AP'):
        raise ValueError('bilevel_selection_metric must be BCE or AP')
    if q["inner_solver"] not in ("sgd","newton") or q["landmark_strategy"] not in ("uniform","class_aware"):
        raise ValueError("Invalid inner solver or landmark strategy")
    if not 0 < q["landmark_positive_fraction"] < 1:
        raise ValueError("landmark_positive_fraction must be between zero and one")
    import math
    for name in ("gamma_candidates","alpha_regularization_candidates"):
        if not q[name] or any(not math.isfinite(v) or v <= 0 for v in q[name]):
            raise ValueError(f"{name} must contain positive finite candidates")
    if not q["correction_scales"] or any(not math.isfinite(v) or v < 0 for v in q["correction_scales"]):
        raise ValueError("correction_scales must contain nonnegative finite values")
    if q["bilevel_min_delta"] < 0 or q["bilevel_min_steps"] < 0 or q["bilevel_theta_regularization"] < 0:
        raise ValueError("Bilevel stopping/regularization settings must be nonnegative")
    if q["device"] == "auto":
        import torch
        q["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if q["calibration_strategy"] not in ("sigmoid", "isotonic"):
        raise ValueError("Unknown teacher calibration strategy")
    if q["class_weight"] not in ("none", "balanced"):
        raise ValueError("class_weight must be none or balanced")
    if not set(q["models"]) <= {f"M{i}" for i in range(7)}:
        raise ValueError("Unknown RA-QKL model")
    if q["gamma"] <= 0 or q["landmarks"] < 1 or q["inner_steps"] < 1:
        raise ValueError("gamma, landmarks and inner_steps must be positive")
    return config
