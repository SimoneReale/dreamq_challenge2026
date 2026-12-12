# DREAM-Q PGK2 — C10/ErG 30/15 replication package

This package reconstructs the 300 final scores, the top-30 list, the submitted-format CSV and the post-training QFE masking diagnostic **from the saved, fitted five-seed checkpoint**. It also recomputes reported cross-validation metrics and checks outer-fold group separation from saved held-out predictions. Separate scripts refit the C10 and ErG branches and the Atom Pair residual heads using the labeled data and previously fitted hybrid baseline checkpoints. **Full model training from raw labels, including reselecting and retraining the baseline QFE and Atom Pair correction, is not yet a tested, self-contained procedure in this package.** Do not describe checkpoint inference or saved-prediction metric verification as independent full retraining.

## Contents

- `model/model.joblib`: original complete C10/ErG ensemble; `model/selection.json` lists fixed weights and final seeds. `model/baseline_refits/` contains the five fitted hybrid-baseline members used by the original C10/ErG final refit, plus their saved training audits.
- `src/`, `configs/`: source and configuration snapshot used by this workspace when packaging. These are a snapshot of the workspace, including exploratory code, not a clean tagged public release or proof of historical source provenance.
- `data/`: provided labeled, unlabeled, leaderboard data and manifest; only the leaderboard CSV is required for checkpoint inference. Labels are needed to verify fold metrics and refit the C10/ErG branches. The unlabeled file is included to preserve the original manifest and original experiment context; it is not assigned negative labels or used as supervised training data for the final model. Original Synapse identifiers and MD5 hashes are in `data/manifest.csv`.
- `reference/`: original 300 score export including masking ablation, exact top-30 text file and final CSV. The revised write-up and its pre-package version are included.
- `evidence/hybrid_oof_models/`: 15 fitted hybrid fold models and audits used to reconstruct out-of-fold predictions for the Atom Pair refit.
- `evidence/evaluation/`: 30 outer-fold audits and held-out predictions; `evidence/summary.csv`, `fold_metrics.csv`, `paired_fold_deltas.csv`, `plan.json`, and `data_manifest.json` document the previously run confirmation.
- `environment_observed.json`, `environment_freeze_observed.txt` and `requirements-inference-observed.txt`: environment observed on this VM during package creation. These are **not verified historical training environment records or a fully resolved cross-platform lock**. The repository's other requirement files are preserved for context; they target older experiments and should not be assumed to reproduce this environment.
- `results/`: independently generated checkpoint-inference and metric-verification artifacts; `cache/` is generated on demand and is not required in the archive.

## Environment

The validated VM used Python 3.14.4, RDKit 2026.03.6, scikit-learn 1.9.1, SciPy 1.18.1, NumPy 2.5.4, pandas 3.1.1, Qiskit 2.6.2 and PyTorch 2.15.0+cu132. The environment also uses local override paths. See `environment_observed.json` for package metadata and path details. These particular versions may require a compatible package index, wheels, operating system and Python build; availability elsewhere is not guaranteed. `requirements-inference-observed.txt` is an inventory to help reconstruct an environment, not a tested one-command installer.

The inference script defaults to CPU and uses exact, noiseless real-amplitude statevector simulation implemented by this code; it changes the execution device of the saved QFE extractors but does not fit or change their parameters. The original model was fitted on an NVIDIA A2 using the CUDA path. `--device cuda:0` requires compatible CUDA PyTorch, driver and visible GPU.

On the original workspace/VM, from its repository root, the following commands use the already installed environment and override paths:

```bash
export PYTHONPATH="$PWD/.venv-pgk2-v2-overrides:$PWD/.venv-pqk-overrides:$PWD/.venv-cuda-overrides"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python replication_package/replicate_predictions.py --device cpu
.venv/bin/python replication_package/verify_cross_validation.py
```

In another environment with compatible dependencies installed, from inside this package use:

```bash
python replicate_predictions.py --device cpu
python verify_cross_validation.py
```

The first command verifies the checkpoint SHA-256, computes scores and ablated scores, compares them with the original 300-row export (default absolute tolerance `1e-8`), and requires the same ordered top30. It writes `results/final_submission_c10_erg_30_15.csv`, `results/submission_top30.txt`, and `results/verification.json`. The CSV contains `CatalogID,binding,SEL_30,score`; scores are the sigmoid of mean logits, `binding` is thresholded at 0.5, and `SEL_30` marks the first 30 by score with CatalogID tie breaks. There are 300 unique IDs, 30 selected, 13 predicted binding at that threshold.

The second command recomputes all saved outer-fold metrics, validates exact IDs, labels, structure/scaffold-group separation and writes `results/recomputed_summary.csv` and `results/cv_verification.json`. This checks the recorded predictions and held-out groups; it does not refit the cross-validation models or establish new independent evidence.

## Optional partial retraining

```bash
python refit_classical_branches.py --seeds 2055 2056 2057 2058 2059
```

This reconstructs Morgan/ErG training Gram matrices and refits the calibrated C10 teacher and ErG Nyström branch for the selected seeds, using the existing fitted hybrid baselines. It compares each reconstructed member's held-out leaderboard logits with the corresponding frozen member. It does **not** refit the hybrid baseline or run model selection from scratch. The full command may take substantial CPU, RAM and disk. The procedure was verified on the original VM for all five seeds: maximum logit difference for each member was zero. The result is recorded in `results/refitted_classical_branches/verification.json`.

The Atom Pair residual heads can also be refitted using the 15 saved hybrid out-of-fold models:

```bash
python refit_atom_pair_head.py --device cpu
# Or, with compatible CUDA PyTorch and an available GPU:
python refit_atom_pair_head.py --device cuda:0
```

On the original VM, the CUDA command passed for all five seeds, with maximum difference zero from the frozen heads' corrections. See `results/refitted_atom_pair/verification.json`. This uses previously fitted QFE/PLS fold models; it does not retrain them. It can be computationally expensive on CPU.

## Integrity check

```bash
python verify_integrity.py
```

`SHA256SUMS` records immutable package inputs, scripts, reference outputs and documentation. Generated `cache/` and `results/` are excluded because they can change when scripts run. The manifest detects accidental changes but does not authenticate the package's origin.

## Scientific and data-use limitations

- The leaderboard set uses the 300 `CatalogID`/SMILES supplied by the challenge. Access and redistribution are subject to the organizers' Synapse and challenge terms. This local package includes challenge files at the user's request; confirm permission before making the package public. The repository has no identified license in the copied workspace; confirm rights before redistribution.
- Checkpoint `.joblib` files use pickle and can execute arbitrary code when loaded. Use only a trusted, integrity-checked package.
- The QFE masking changes scores but not the selected top30; it is not a separately trained classical control and does not establish quantum criticality or advantage.
- The training set contains 39 positive and 6,541 negative-labeled records, with repeated model development on the same positives. CV folds are correlated and are not an independent experiment. Hardware/noisy-shot experiments were not conducted.
- Exact historical dependency versions and public repository/Synapse IDs have not been independently established. The number of original circuit evaluations and complete wall-clock runtime are not reconstructed here. Further archiving and a tested full retraining workflow are required for full from-scratch reproducibility.
