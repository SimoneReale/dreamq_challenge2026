"""Molecular input banks and fold-local input selection / PCA / PLS."""
from copy import deepcopy
from pathlib import Path
import joblib
import numpy as np
from scipy import sparse
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from dreamq.utils import digest, file_digest
from dreamq.residual_quantum_kernel.descriptors import molecular_inputs
from dreamq.residual_quantum_kernel.representations import representation_inputs, dense
from marco.main import QuantumFeatureExtractor
from marco.preprocessing import feature_spec, make_preprocessor, fit_preprocessor, reduced_scores


def input_banks(frame, config):
    fingerprints, compact = molecular_inputs(frame, config)
    banks, metadata = {}, {}
    for kind in config["marco"]["families"]:
        if kind == "morgan":
            banks[kind] = fingerprints
            metadata[kind] = {"dimensions": fingerprints.shape[1], "kind": kind}
        elif kind in ("extended", "pharm2d"):
            local = deepcopy(config)
            local["ra_qkl"] = {"representation": {"kind": kind,
                "pharm2d_bits": config["marco"]["pharm2d_bits"]}}
            banks[kind], metadata[kind] = representation_inputs(frame, local, compact)
        elif kind == "rdkit":
            functions = list(Descriptors.descList)
            names = [name for name, _ in functions]
            key = digest({"smiles": frame.canonical_smiles.tolist(), "names": names,
                          "rdkit": rdBase.rdkitVersion, "source": file_digest(__file__)})
            cache = Path(config["cache_dir"])/"marco"/f"rdkit-{key}.joblib"
            if cache.exists():
                values = joblib.load(cache)
            else:
                values = np.empty((len(frame), len(names)))
                for row, smiles in enumerate(frame.canonical_smiles):
                    mol = Chem.MolFromSmiles(smiles)
                    for column, (_, function) in enumerate(functions):
                        try:
                            values[row, column] = float(function(mol))
                        except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
                            values[row, column] = np.nan
                values[~np.isfinite(values)] = np.nan
                cache.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_suffix(".tmp")
                joblib.dump(values, temporary, compress=3)
                temporary.replace(cache)
            banks[kind], metadata[kind] = values, {"kind": kind, "dimensions": len(names), "names": names}
        else:
            raise ValueError(f"Unknown input bank: {kind}")
    return fingerprints, banks, metadata


def input_jobs(metadata, settings):
    jobs = []
    for kind in settings["families"]:
        dimensions = metadata[kind]["dimensions"]
        budgets = sorted({dimensions if b is None else b for b in settings["input_budgets"]
                          if b is None or b <= dimensions})
        for budget in budgets:
            jobs.append({"family": kind, "budget": budget, "name": f"{kind}_{budget}"})
    return jobs


class InputSelector:
    """Keep the highest-variance input coordinates, using training rows only."""
    def __init__(self, budget):
        self.budget = budget

    def fit(self, X):
        if not 8 <= self.budget <= X.shape[1]:
            raise ValueError("An input budget must be between eight and the available dimension")
        if sparse.issparse(X):
            variance = np.asarray(X.power(2).mean(0)-np.square(X.mean(0))).ravel()
        else:
            z = np.asarray(X, dtype=float)
            clean = np.where(np.isfinite(z), z, 0.)
            count = np.maximum(np.isfinite(z).sum(0), 1)
            variance = (clean**2).sum(0)/count - (clean.sum(0)/count)**2
        order = np.lexsort((np.arange(X.shape[1]), -variance))
        self.indices_ = np.sort(order[:self.budget])
        self.input_dimensions_ = X.shape[1]
        return self

    def transform(self, X):
        if X.shape[1] != self.input_dimensions_:
            raise ValueError("Input dimension differs from training")
        return X[:, self.indices_]


class FeatureTransformer:
    def __init__(self, job, feature, settings, seed):
        self.job, self.feature, self.settings, self.seed = dict(job), feature, dict(settings), seed

    def fit(self, X, residuals, y=None):
        spec = feature_spec(self.feature)
        self.spec_ = spec
        self.selector_ = InputSelector(self.job["budget"]).fit(X)
        selected = self.selector_.transform(X)
        if self.feature == "raw":
            clean = dense(selected, self.settings["max_dense_mb"])
            clean = np.where(np.isfinite(clean), clean, np.nan)
            self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(clean)
            self.scaler_ = StandardScaler().fit(self.imputer_.transform(clean))
        elif not spec["quantum"]:
            self.extractor_ = make_preprocessor(spec["reduction"], spec["components"], self.seed,
                                                self.settings["max_dense_mb"])
            fit_preprocessor(self.extractor_, selected, spec["reduction"], y, residuals)
        else:
            self.extractor_ = QuantumFeatureExtractor(seed=self.seed,
                observables=spec["observables"], reduction=spec["reduction"], components=spec["components"],
                device=self.settings.get("quantum_device", "cpu"),
                alignment_sampling=self.settings.get("alignment_sampling", "uniform"),
                block_size=self.settings["quantum_block_size"],
                alignment_scales=self.settings["alignment_scales"] if spec["trained"] else None,
                alignment_samples=self.settings["alignment_samples"],
                alignment_penalty=self.settings["alignment_penalty"],
                max_dense_mb=self.settings["max_dense_mb"]).fit(selected, y=y, residuals=residuals)
        return self

    def transform(self, X):
        selected = self.selector_.transform(X)
        if self.feature == "raw":
            z = dense(selected, self.settings["max_dense_mb"])
            return self.scaler_.transform(self.imputer_.transform(np.where(np.isfinite(z), z, np.nan)))
        spec = getattr(self, "spec_", feature_spec(self.feature))
        if spec.get("unbounded_scores"):
            return reduced_scores(self.extractor_, selected)
        quantum = self.extractor_.transform(selected)
        if spec.get("concatenate"):
            classical = reduced_scores(self.extractor_.preprocessor_, selected)
            return np.column_stack([classical, quantum])
        return quantum

    def quantum_values(self, values):
        """Exclude classical coordinates from Pauli shot diagnostics."""
        spec = getattr(self, "spec_", feature_spec(self.feature))
        return values[:, spec["components"]:] if spec.get("concatenate") else values

    def diagnostics(self):
        result = {"family": self.job["family"], "input_budget": self.job["budget"],
                  "feature": self.feature, "selected_columns": self.selector_.indices_}
        if self.feature != "raw" and not self.spec_["quantum"]:
            result.update(self.extractor_.diagnostics())
            result["classical_encoding"] = "unbounded_scores" if self.spec_.get("unbounded_scores") else "bounded_angles"
        elif self.feature.startswith("quantum"):
            q = self.extractor_
            result.update(q.preprocessor_.diagnostics())
            result.update({"qubits": q.n_qubits_, "observables": len(q.observables_),
                "coupling_map": q.coupling_map_, "angle_scale": q.angle_scale_,
                "coupling_scale": q.coupling_scale_, "alignment_history": q.alignment_history_,
                "alignment_rows_local": getattr(q, "alignment_indices_", []),
                "circuit_depth": q.circuit_.depth(), "circuit_operations": dict(q.circuit_.count_ops()),
                "simulation": "Batched exact real statevectors; checked against Qiskit",
                "quantum_device": q.execution_["device"], "quantum_device_name": q.execution_["name"],
                "alignment_sampling": q.alignment_sampling,
                "alignment_objective_population": "enriched training sample" if q.alignment_sampling != "uniform" else "uniform training sample",
                "statevector_mib_per_sample": 2**q.n_qubits_*8/1024**2})
            classical_dimensions = self.spec_["components"] if self.spec_.get("concatenate") else 0
            result.update({"concatenated": bool(classical_dimensions),
                "classical_dimensions": classical_dimensions, "quantum_dimensions": len(q.observables_),
                "output_dimensions": classical_dimensions + len(q.observables_),
                "classical_encoding": "unbounded_scores" if classical_dimensions else None})
        return result
