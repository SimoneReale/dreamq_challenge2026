"""Versioned 2D features; scaling/imputation is always partition-local."""
from pathlib import Path
import joblib
import os
import uuid
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdFingerprintGenerator
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from dreamq.features import DESCRIPTORS
from dreamq.utils import digest

NAMES = ["HBD", "HBA", "TPSA", "LogP", "FormalCharge", "AromaticRings",
         "RotatableBonds", "FractionCSP3", "ChargeMin", "ChargeMax", "ChargeStd"]


def descriptor_row(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    functions = dict(DESCRIPTORS)
    values = []
    for name in NAMES[:8]:
        try:
            values.append(float(functions[name](mol)))
        except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
            values.append(np.nan)
    try:
        AllChem.ComputeGasteigerCharges(mol)
        charges = np.array([float(a.GetProp("_GasteigerCharge")) for a in mol.GetAtoms()])
        values += [charges.min(), charges.max(), charges.std()]
    except (ValueError, RuntimeError, KeyError):
        values += [np.nan] * 3
    result = np.asarray(values, dtype=float)
    result[~np.isfinite(result)] = np.nan
    return result


def molecular_inputs(frame, config):
    settings = config["features"]
    cache = Path(config["cache_dir"]) / "ra_qkl"
    cache.mkdir(parents=True, exist_ok=True)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=settings["morgan_radius"],
                                                         fpSize=settings["morgan_bits"])
    rows, desc = [], []
    for smiles in frame.canonical_smiles:
        key = digest({"smiles": smiles, "rdkit": rdBase.rdkitVersion, "names": NAMES, "version": 1})
        path = cache / f"{key}.joblib"
        if path.exists():
            values = joblib.load(path)
        else:
            values = descriptor_row(smiles)
            temporary = path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
            joblib.dump(values,temporary)
            temporary.replace(path)
        desc.append(values)
        rows.append(generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles)))
    return sparse.csr_matrix(np.stack(rows)), np.stack(desc)


class AngleScaler:
    """Training medians + standard deviations, then pi*tanh(z/3).

    Keeps all descriptor coordinates, including all-missing/constant columns.
    No learned dimensionality reduction: the circuit reuploads every coordinate.
    """
    def fit(self, values):
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        clean = self.imputer.fit_transform(self._clean(values))
        self.scaler = StandardScaler().fit(clean)
        return self

    @staticmethod
    def _clean(values):
        x = np.array(values, dtype=float, copy=True)
        x[~np.isfinite(x)] = np.nan
        return x

    def transform(self, values):
        return np.pi * np.tanh(self.scaler.transform(self.imputer.transform(self._clean(values))) / 3)
