"""Only the explicitly mapped labeled source can provide supervised targets."""
from pathlib import Path
import numpy as np
import pandas as pd
from dreamq.data import read_table, canonicalize


def load_labeled(config):
    frame = read_table(Path(config["data_dir"]) / config["data"]["labeled"]["file"],
                       config["data"]["labeled"], labeled=True)
    return prepare_frame(frame)


def prepare_frame(frame):
    frame = frame.reset_index(drop=True).copy()
    meta = pd.DataFrame([canonicalize(s) for s in frame.smiles])
    if meta.error.notna().any():
        raise ValueError("Invalid SMILES at rows " + str(np.flatnonzero(meta.error.notna()).tolist()))
    frame = pd.concat([frame, meta], axis=1)
    if (frame.groupby("structure_id").label.nunique() > 1).any():
        raise ValueError("Conflicting labels for the same canonical structure")
    return frame


def synthetic_frame():
    # Controlled fixture: these labels have no chemical/scientific interpretation.
    smiles = ["C" * n + suffix for suffix in ["O", "N", "C(=O)O", "Cl"] for n in range(1, 25)]
    return prepare_frame(pd.DataFrame({"compound_id": [f"synthetic_{i}" for i in range(len(smiles))],
        "smiles": smiles, "label": np.tile([0, 0, 1], len(smiles)//3)}))
