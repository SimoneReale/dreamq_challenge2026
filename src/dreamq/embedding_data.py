"""Provenance-gated collaborator data; alignment is always by compound ID."""
from __future__ import annotations

from dataclasses import dataclass
import pickle
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from .utils import file_digest

REPRESENTATIONS = {
    "ECFP4": 1048, "FCFP4": None, "CLAMP": 768, "ELECTRO": 15,
    "PMATCH": 512, "SPECTRAL": 64, "USRCAT": 60,
    "Descriptors_030": 57, "Descriptors_all": None,
}
BINARY = {"ECFP4", "FCFP4", "Morgan"}


@dataclass
class EmbeddingTable:
    compound_ids: np.ndarray
    matrices: dict[str, np.ndarray]
    report: dict

    def align(self, ids) -> dict[str, np.ndarray]:
        """Preserve every requested row, inserting explicit missing values."""
        lookup = {value: i for i, value in enumerate(self.compound_ids)}
        positions = np.array([lookup.get(str(value), -1) for value in ids])
        result = {}
        for name, values in self.matrices.items():
            if np.all(positions >= 0):
                result[name] = values[positions]
                continue
            aligned = np.full((len(positions), values.shape[1]), np.nan, dtype=np.float32)
            found = positions >= 0
            aligned[found] = values[positions[found]]
            result[name] = aligned
        return result


def load_embeddings(path: str | Path, labeled: pd.DataFrame, *, trusted_sha256: str,
                    prediction_ids=(), max_uncompressed_mb: float = 2048) -> EmbeddingTable:
    """A hash is an explicit provenance assertion, NOT a pickle security sandbox.

    Only pass a hash after independently confirming the source. Check the same
    open file before deserialization; never extract ZIP members to the filesystem.
    """
    path = Path(path)
    if not trusted_sha256 or len(trusted_sha256) != 64:
        raise ValueError("Confirm pickle provenance and supply its trusted_sha256 before loading")
    if file_digest(path) != trusted_sha256.lower():
        raise ValueError("Embedding SHA-256 differs from the provenance-confirmed file")
    # Files are local, user-provided, and explicitly provenance-confirmed.
    member = None
    with path.open("rb") as stream:
        import hashlib
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != trusted_sha256.lower():
            raise ValueError("Embedding changed before loading")
        stream.seek(0)
        if zipfile.is_zipfile(stream):
            stream.seek(0)
            with zipfile.ZipFile(stream) as archive:
                members = [x for x in archive.infolist() if not x.is_dir() and x.filename.endswith(".pkl")]
                if len(members) != 1:
                    raise ValueError("ZIP must contain exactly one .pkl member")
                info = members[0]
                if info.file_size > max_uncompressed_mb * 1024**2:
                    raise ValueError("Pickle ZIP member exceeds configured uncompressed limit")
                member = info.filename
                with archive.open(info) as source:
                    records = pickle.load(source)
                    if source.read(1):
                        raise ValueError("Trailing data after pickle object")
        else:
            stream.seek(0)
            if path.stat().st_size > max_uncompressed_mb * 1024**2:
                raise ValueError("Pickle exceeds configured size limit")
            records = pickle.load(stream)
            if stream.read(1):
                raise ValueError("Trailing data after pickle object")
    return validate_records(records, labeled, prediction_ids=prediction_ids,
                            source={"path": str(path.resolve()), "sha256": actual, "zip_member": member})


def validate_records(records, labeled: pd.DataFrame, *, prediction_ids=(), source=None) -> EmbeddingTable:
    if not isinstance(records, list) or not records or not all(isinstance(x, dict) for x in records):
        raise ValueError("Expected a nonempty list of molecule dictionaries")
    if labeled.compound_id.duplicated().any():
        raise ValueError("Original labeled compound IDs must be unique")
    ids, labels = [], dict(zip(labeled.compound_id.astype(str), labeled.label))
    for row in records:
        if not {"compoundID", "y", "is_train"} <= row.keys():
            raise ValueError("Every molecule requires compoundID, y and is_train")
        value = row["compoundID"]
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError("compoundID must be a nonempty, unpadded string")
        if not isinstance(row["is_train"], (bool, np.bool_)):
            raise ValueError(f"is_train must be boolean: {value}")
        if value in labels:
            y = row["y"]
            if not np.isscalar(y) or y not in (0, 1) or y != labels[value]:
                raise ValueError(f"Label mismatch for {value}")
            if not row["is_train"]:
                raise ValueError(f"Known labeled molecule marked is_train=False: {value}")
        elif row["is_train"]:
            raise ValueError(f"Unknown compound marked is_train=True: {value}")
        ids.append(value)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate compoundID in embeddings")
    matrices, coverage, columns = {}, {}, {}
    for name, declared in REPRESENTATIONS.items():
        vectors, dimension, mapping_columns = [], None, None
        for row in records:
            value = row.get(name)
            if value is None:
                vectors.append(None)
                continue
            if isinstance(value, dict):
                if name != "Descriptors_all" or not all(isinstance(k, str) for k in value):
                    raise ValueError(f"Unexpected dictionary representation: {name}")
                names = sorted(value)
                if mapping_columns is not None and names != mapping_columns:
                    raise ValueError(f"Inconsistent descriptor names: {name}")
                mapping_columns = names
                value = [value[k] for k in names]
            try:
                raw = np.asarray(value)
                if raw.dtype.kind not in "biuf" or raw.ndim != 1 or raw.size == 0:
                    raise ValueError("expected nonempty numeric vector")
                with np.errstate(over="ignore", invalid="ignore"):
                    vector = raw.astype(np.float32)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid shape/type for {name} on {row['compoundID']}") from error
            if dimension is not None and vector.size != dimension:
                raise ValueError(f"Inconsistent dimensions for {name}: {vector.size} != {dimension}")
            dimension = vector.size
            if name in BINARY and not np.isin(vector[np.isfinite(vector)], [0, 1]).all():
                raise ValueError(f"Nonbinary values in {name}")
            vectors.append(vector)
        if dimension is None:
            coverage[name] = {"dimension": None, "present_rows": 0, "missing_rows": len(records)}
            continue
        values = np.full((len(records), dimension), np.nan, dtype=np.float32)
        for i, vector in enumerate(vectors):
            if vector is not None:
                values[i] = vector
        invalid = ~np.isfinite(values)
        coverage[name] = {
            "dimension": dimension, "declared_dimension": declared,
            "dimension_matches_declaration": None if declared is None else dimension == declared,
            "present_rows": sum(v is not None for v in vectors),
            "missing_rows": sum(v is None for v in vectors),
            "nonfinite_cells": int(invalid.sum()), "nonfinite_rows": int(invalid.any(axis=1).sum()),
            "nan_cells": int(np.isnan(values).sum()), "inf_cells": int(np.isinf(values).sum()),
            "complete_labeled_rows": int(sum(value in labels and not invalid[i].any() for i, value in enumerate(ids))),
        }
        matrices[name] = values.astype(np.uint8) if name in BINARY and not invalid.any() else values
        if mapping_columns is not None:
            columns[name] = mapping_columns
    found = set(ids)
    prediction_ids = set(map(str, prediction_ids))
    report = {
        "source": source or {}, "rows": len(ids), "labeled_rows_present": len(found & labels.keys()),
        "missing_labeled_ids": sorted(labels.keys() - found),
        "nonlabeled_rows": len(found - labels.keys()),
        "prediction_rows_present": len(found & prediction_ids),
        "prediction_rows_expected": len(prediction_ids),
        "missing_prediction_rows": len(prediction_ids - found),
        "unknown_ids": sorted(found - labels.keys() - prediction_ids),
        "representations": coverage, "descriptor_columns": columns,
        "upstream_preprocessing": "Unknown. Descriptors_030 selection/normalization and embedding training provenance must be supplied by collaborators.",
        "labels_verified_by": "compoundID against original labeled CSV; nonlabeled y never used",
    }
    return EmbeddingTable(np.array(ids), matrices, report)


def require_coverage(matrices: dict, names, missing_policy="error"):
    if missing_policy not in {"error", "impute"}:
        raise ValueError("missing_policy must be error or impute")
    for name in names:
        if name not in matrices:
            raise ValueError(f"Representation absent: {name}; see coverage report")
        if not np.isfinite(matrices[name]).all() and (missing_policy == "error" or name in BINARY):
            raise ValueError(f"Missing/nonfinite values in {name}; no molecules were removed. See coverage report.")
