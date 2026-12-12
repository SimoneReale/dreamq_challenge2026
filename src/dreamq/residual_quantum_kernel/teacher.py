"""Group-safe cross-fitting with explicit, training-only sigmoid calibration.

SVC margins are calibrated with logistic regression on group-OOF margins INSIDE
its training partition. This avoids SVC(probability=True)'s identity-unsafe
internal random folds. C is fixed in config, never selected using held-out data.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logit
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from .splits import make_splits
from .tanimoto import tanimoto_kernel


def clipped_logit(probabilities):
    return logit(np.clip(probabilities, 1e-7, 1-1e-7))


class Teacher:
    def __init__(self, C=1., folds=3, seed=2035, calibration_strategy="sigmoid", calibration_C=1e3):
        self.C, self.folds, self.seed = C, folds, seed
        if calibration_strategy not in ("sigmoid", "isotonic"):
            raise ValueError("Unknown teacher calibration strategy")
        self.calibration_strategy, self.calibration_C = calibration_strategy, calibration_C

    def fit(self, fingerprints, y, groups, row_ids=None):
        self.reference = fingerprints.copy()
        self.row_ids = np.asarray(row_ids if row_ids is not None else np.arange(len(y)))
        kernel = tanimoto_kernel(fingerprints, fingerprints)
        splits, self.calibration_split_info = make_splits(y, groups, self.folds, self.seed)
        margins = np.zeros(len(y))
        self.calibration_audit = []
        for train, valid in splits:
            svm = SVC(C=self.C, kernel="precomputed", random_state=self.seed)
            svm.fit(kernel[np.ix_(train, train)], y[train])
            margins[valid] = svm.decision_function(kernel[np.ix_(valid, train)])
            self.calibration_audit.append({"train": self.row_ids[train], "valid": self.row_ids[valid]})
        if self.calibration_strategy == "sigmoid":
            self.calibrator = LogisticRegression(C=self.calibration_C, solver="lbfgs", random_state=self.seed)
            self.calibrator.fit(margins[:, None], y)
        else:
            self.calibrator = IsotonicRegression(out_of_bounds="clip").fit(margins, y)
        self.svm = SVC(C=self.C, kernel="precomputed", random_state=self.seed)
        self.svm.fit(kernel, y)
        return self

    def decision_function(self, fingerprints):
        return self.svm.decision_function(tanimoto_kernel(fingerprints, self.reference))

    def predict_proba(self, fingerprints):
        margins = self.decision_function(fingerprints)
        probabilities = (self.calibrator.predict_proba(margins[:, None])[:, 1] if self.calibration_strategy == "sigmoid"
                         else self.calibrator.predict(margins))
        return np.clip(probabilities, 1e-7, 1-1e-7)


@dataclass
class CrossFit:
    probabilities: np.ndarray
    residuals: np.ndarray
    folds: np.ndarray
    teacher: Teacher
    audit: list
    split_info: dict


def _cross_fit(fingerprints, y, groups, settings, seed, row_ids=None):
    row_ids = np.asarray(row_ids if row_ids is not None else np.arange(len(y)))
    splits, info = make_splits(y, groups, settings["teacher_folds"], seed)
    probabilities, assignments = np.zeros(len(y)), np.full(len(y), -1)
    audit = []
    for fold, (train, valid) in enumerate(splits):
        model = Teacher(settings["teacher_C"], settings["calibration_folds"], seed+fold,
                        settings.get("calibration_strategy", "sigmoid"), settings.get("calibration_C", 1e3)).fit(
            fingerprints[train], y[train], groups[train], row_ids[train])
        probabilities[valid] = model.predict_proba(fingerprints[valid])
        assignments[valid] = fold
        audit.append({"fold": fold, "train": row_ids[train], "valid": row_ids[valid],
                      "calibration": model.calibration_audit})
    teacher = Teacher(settings["teacher_C"], settings["calibration_folds"], seed,
                      settings.get("calibration_strategy", "sigmoid"), settings.get("calibration_C", 1e3)).fit(fingerprints, y, groups, row_ids)
    return CrossFit(probabilities, y-probabilities, assignments, teacher, audit, info)


def cross_fit(fingerprints, y, groups, settings, seed, row_ids=None):
    cache_dir = settings.get('teacher_cache_dir')
    if not cache_dir:
        return _cross_fit(fingerprints,y,groups,settings,seed,row_ids)
    from pathlib import Path
    import hashlib, os, uuid, joblib
    import scipy, sklearn
    from dreamq.utils import digest, file_digest
    matrix = fingerprints.tocsr()
    matrix_hash = hashlib.sha256()
    for array in (matrix.data,matrix.indices,matrix.indptr):
        matrix_hash.update(array.tobytes())
    source = Path(__file__)
    key = digest({'fingerprints':matrix_hash.hexdigest(),'shape':matrix.shape,'y':np.asarray(y).tolist(),
                  'groups':np.asarray(groups).tolist(),'rows':None if row_ids is None else np.asarray(row_ids).tolist(),
                  'seed':seed,'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},'settings':{k:settings[k] for k in ['teacher_C','teacher_folds','calibration_folds',
                                                               'calibration_strategy','calibration_C']},
                  'teacher_source':file_digest(source),'kernel_source':file_digest(source.parents[1]/'model_zoo.py'),
                  'split_source':file_digest(source.parents[1]/'cross_validation.py')})
    directory = Path(cache_dir); directory.mkdir(parents=True,exist_ok=True)
    path = directory/f'{key}.joblib'
    if path.exists():
        return joblib.load(path)
    result = _cross_fit(fingerprints,y,groups,settings,seed,row_ids)
    temporary = directory/f'{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp'
    joblib.dump(result,temporary,compress=3); temporary.replace(path)
    return result
