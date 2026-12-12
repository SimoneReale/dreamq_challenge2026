# Residual-Aware Molecular Quantum Kernel Learning — Level B

This experiment asks whether a trainable quantum representation can learn chemical information missed by a calibrated Morgan/Tanimoto SVM. It makes no claim of quantum advantage. Its M0–M6 identifiers are **local to RA-QKL**, independent of the existing model suite's identifiers.

## Overnight representation suite

A single launcher prepares, validates, executes and resumes the predeclared representation experiments (extended RDKit descriptors, Pharm2D, exploratory frozen CLAMP; complete and compressed classical controls; fixed/aligned/bilevel quantum maps; ranking, stronger anchoring and a second seed).

```bash
scripts/run_ra_qkl_overnight.sh --plan
scripts/run_ra_qkl_overnight.sh --check
scripts/run_ra_qkl_overnight.sh
```

See the [night-run guide](../../../docs/ra_qkl_overnight.md) for the detached launch command, exact 12-run matrix, output locations, device selection, runtime limits and leakage boundaries. The aggregate morning report is `artifacts/ra_qkl/overnight/REPORT.md`. Existing experiment outputs remain separate.

## Revised training preset (v2)

After the full-run analysis, `configs/ra_qkl_improved.yaml` introduces a revised, exploratory protocol. Original results remain under `artifacts/ra_qkl/full`; the revised full run writes to `artifacts/ra_qkl/full_v2`.

```bash
# Tiny synthetic regression run with the revised solver/selection:
PYTHONPATH=src .venv/bin/python -m dreamq.residual_quantum_kernel.run_experiment --config configs/ra_qkl_improved_smoke.yaml
# All seven controls on 240 real compounds, identity and scaffold splits:
PYTHONPATH=src .venv/bin/python -m dreamq.residual_quantum_kernel.run_experiment --config configs/ra_qkl_improved_real_small.yaml
# Teacher/classical control on all 6,580 compounds:
PYTHONPATH=src .venv/bin/python -m dreamq.residual_quantum_kernel.run_experiment --config configs/ra_qkl_improved_classical.yaml
# Revised full quantum comparison on all labels:
PYTHONPATH=src .venv/bin/python -m dreamq.residual_quantum_kernel.run_experiment --config configs/ra_qkl_improved.yaml
```

The v2 preset preserves 3 outer/internal folds, 1 repetition, 3 meta tasks, 8 qubits, 2 layers, 64 landmarks, all training rows, and both split strategies. It changes the following:

- **Checkpoint selection:** every strictly lower internal loss is saved. `bilevel_min_delta` controls patience and the scheduler, not checkpoint eligibility. The same distinction applies to alignment. Selection JSON now records initial/selected loss, iterations, and retained parameter displacement.
- **Inner optimization:** optional `inner_solver: newton` replaces SGD with differentiable damped Newton in whitened kernel coordinates. If `K_LL + 1e-6 I = LL^T`, use `V = K_AL L^{-T}`, optimize beta with penalty `lambda*||beta||^2`, then recover `alpha=L^{-T} beta`. This is the same stabilized RKHS objective, with better conditioning. Six finite Newton steps are unrolled during bilevel training, and 20 are used for the refit. Hessian solves use a `1e-10` damping term. Armijo backtracking chooses a piecewise-constant step length; differentiation follows the accepted branch. This remains an approximate finite unroll, not an exact implicit hypergradient. Tests compare the optimum to independent SciPy optimization and check the quantum hypergradient by finite differences.
- **Landmarks:** `landmark_strategy: class_aware` reserves up to 25% of the budget for training hits, with at least one per class when possible. Sampling is unique, deterministic, and strictly local to A during meta-training or to the outer-training partition during final refit. This changes the basis, not the BCE class weights; those remain unweighted.
- **Kernel selection:** a small grid (`gamma` 0.03/0.1/0.3; alpha regularization 0.0001/0.001/0.01) is evaluated with A-only inner fits and B-only validation scores. Mean internal AP selects a candidate, with unweighted BCE breaking ties. The classical and fixed quantum families get the same grid budget; the selected fixed-quantum settings are then shared by M2–M6 before circuit training. No outer-test labels enter selection. Candidate quantum features are cached/detached only for these fixed-map grid evaluations; circuit optimization retains its graph.
- **Correction shrinkage:** after circuit training, internal validation selects a coefficient from `[0, .25, .5, 1]`. Zero explicitly recovers the teacher when the correction does not help internally. This is applied to fitted alpha. The bilevel objective always optimizes the unshrunk corrector; shrinkage is a subsequent internal selection step. A zero-selected final correction can coexist with a successfully trained circuit and is recorded in audits.
- **Optimization scale:** phase B has a separate parameter anchor (`bilevel_theta_regularization=1e-4`), learning rate 0.001, up to 40 iterations, `bilevel_min_delta=1e-8`, minimum 10 iterations, and patience 15. Phase A retains its separate 0.01 anchor and runs up to 50 iterations.
- **Diagnostics:** refit objective reduction, coefficient-gradient norm, correction scale, and complete selection histories are saved. Training/test kernel diagnostics now both sample uniformly without labels, with positive counts and sampled row IDs recorded.

The source hash guard also rejects reusing an artifact directory created with a different implementation, even if its YAML is unchanged. Use a new directory for revised code. Existing presets keep uniform landmarks, fixed gamma/regularization, scale 1 and SGD unless overridden; their checkpoint-selection bug is corrected globally.

The revised preset is motivated by an analysis of the previous outer results. Its comparisons are exploratory, and the internal validation scores used to train/select the circuit are not unbiased evaluation estimates. The 240-row subset retains all 39 hits and has altered prevalence. See the [v2 changes and execution report](../../../docs/ra_qkl_improvements.md) for actual results and remaining limits.

## Run

Use the existing environment; no extra quantum dependency or QPU is needed. From the repository root:

```bash
PYTHONPATH=src .venv/bin/python -m dreamq.residual_quantum_kernel.run_experiment --config configs/ra_qkl_smoke.yaml
PYTHONPATH=src .venv/bin/python -m dreamq.residual_quantum_kernel.run_experiment --config configs/ra_qkl_real_small.yaml
PYTHONPATH=src .venv/bin/python -m dreamq.residual_quantum_kernel.run_experiment --config configs/ra_qkl_scaffold_small.yaml
PYTHONPATH=src .venv/bin/python -m dreamq.residual_quantum_kernel.run_experiment --config configs/ra_qkl_default.yaml
PYTHONPATH=src .venv/bin/python -m dreamq.residual_quantum_kernel.run_experiment --config configs/ra_qkl_full.yaml
.venv/bin/python -m pytest -q tests/ra_qkl
```

After `pip install -e .`, the equivalent entry point is `dreamq-ra-qkl --config configs/ra_qkl_full.yaml`.

| Preset | Data | Circuit | Training |
|---|---|---|---|
| smoke | 96 synthetic molecules, artificial labels | 3 qubits, 1 layer | 2 outer folds, 1 meta split, 4 landmarks, 3-step stages |
| real_small | 240 labeled molecules, all 39 hits retained | 4 qubits, 2 layers | 2 outer folds, 1 meta split, 8 landmarks, 4-step stages |
| default | All labeled molecules | 8 qubits, 2 layers | 3 outer folds, 2 meta splits, 32 landmarks; proportional 512-row inner/meta samples |
| full | All labeled molecules | 8 qubits, 2 layers | 3 outer folds, 3 meta splits, 64 landmarks; all inner/meta rows; both identity and scaffold splits |

The two development presets exercise the pipeline and cannot establish predictive benefit. The real development subset changes prevalence deliberately and is marked in provenance. The full preset is computationally expensive; begin with the default. The `ra_qkl_scaffold_small.yaml` preset repeats the 240-row development run with scaffold groups. New YAMLs can `extends: ra_qkl_default.yaml`. Set a separate `artifact_dir` for every scientifically distinct run; incompatible configurations/data cannot overwrite an existing run. Same-config reruns intentionally regenerate outputs.

All paths and columns inherit the repository's `configs/default.yaml`: labeled source `retrospective/retrospective_revealed_labels.csv`, ID `CatalogID`, SMILES `RDKit_SMILES`, activity `Label`. The loader uses the existing explicit mapping and reads only that source. Neither the unlabeled collection nor leaderboard supplies supervised examples, labels, or output rows.

## Mathematical model

The teacher uses binary Morgan fingerprints (radius 2, 2048 bits by default) and the existing binary Tanimoto kernel, including similarity 1 for two empty fingerprints. With calibrated probability clipped to `[1e-7, 1-1e-7]`, its offset is

\[
s_T(x)=\operatorname{logit}p_T(x),\qquad
p(x)=\sigma(s_T(x)+K_\theta(x,Z_L)\alpha).
\]

Every corrector starts at `alpha=0`, which exactly preserves the teacher. The model always retains the teacher; it does not concatenate quantum observables with fingerprints.

`teacher.py` uses `SVC(kernel="precomputed")` with configurable, fixed C. Inside **each** teacher training partition, group-safe cross-validation generates SVM margins for a sigmoid logistic calibrator (`calibration_C=1000`, unweighted). A separate SVM is then fitted on all of that partition. The default `calibration_strategy: sigmoid` is empirical sigmoid calibration, not a guarantee of well-calibrated probabilities. An optional `isotonic` strategy uses the same grouped OOF margins with clipped extrapolation; with few positives it can be unstable and is an ablation rather than the default. It uses grouped folds rather than `SVC(probability=True)`'s internal random folds so identical structures cannot cross calibration folds. This adds nested SVM fits but makes label boundaries explicit. Teacher C, fingerprint settings, fold counts, and seeds are configured; there is no implicit hyperparameter search.

The enclosing teacher cross-fit repeats this complete fitting procedure without each OOF block and records `r_i=y_i-p_T^OOF(x_i)`. A separate final teacher fits all of the allowed training partition for genuinely unseen predictions. No teacher is refitted during circuit optimization.

## Descriptors and angle encoding

`descriptors.py` reuses the repository's RDKit descriptor functions for HBD, HBA, TPSA, LogP, formal charge, aromatic rings, rotatable bonds, and fraction CSP3. It adds Gasteiger charge minimum, maximum, and standard deviation: 11 coordinates in total, independent of ECFP.

Canonical SMILES, descriptor names, implementation version, and RDKit version key deterministic descriptor caches. Missing/non-finite values become NaN. A training-fitted median imputer preserves all-missing columns as zero; constant columns remain zero after standardization. A training-fitted standard scaler followed by `pi*tanh(z/3)` bounds rotations. Invalid or atomless SMILES fail with row indices; no label-bearing row is silently removed. Conflicting activities on identical canonical structures fail explicitly.

Every coordinate is used by both the classical RBF and quantum controls. For more descriptors than qubits, commuting data gates reupload coordinate `k` onto wire `k mod n`; there is no supervised dimensionality reduction. This shared-wire encoding is an explicit capacity/aliasing heuristic, and changing it is a future ablation. Refit learns descriptor statistics on all outer-training rows; the circuit parameters transfer from A-fitted to outer-training-fitted coordinates, a conventional but imperfect refit approximation.

## Exact simulated quantum feature map

`quantum_feature_map.py` implements batched complex128 statevectors in native PyTorch, with little-endian wire indices and no sampling noise. It starts in `|+>^n` and applies diagonal single-wire Z and edge ZZ Hamiltonian terms, then noncommuting RX and RY mixers, in each layer:

\[
H_\ell(z)=\sum_k a_{k\bmod n}z_k Z_{k\bmod n}
+\sum_{(i,j)\in E}b_{ij}z_{(i+\ell)\bmod d}z_{(j+\ell)\bmod d}Z_iZ_j.
\]

`R_P(t)=exp(-i*t*P/2)`, so a Hamiltonian coefficient `c` uses a gate angle `2c`. Encoding `a,b` parameters are shared across layers; mixer angles vary by layer and wire. Default capacity with 8 qubits, a ring, and 2 layers is 48 parameters. The ring, linear chain, full graph, or an explicit edge list is configurable. All X/Y/Z single-wire expectations are measured. Set `zz_observables` to include or omit edge ZZ expectations. The implementation is verified against independent one-qubit matrix multiplication, and tests cover nonzero finite circuit derivatives.

The projected Gaussian kernel is

\[
K_\theta(x,x')=\exp[-\gamma\|\phi_\theta(x)-\phi_\theta(x')\|^2].
\]

It is PSD by construction, symmetric, and has unit diagonal up to roundoff. Gamma is fixed and configurable; it is never selected on outer-test labels. Blockwise projection retains autograd connectivity while avoiding population-size quantum Gram matrices. Kernel diagnostics use at most 64 training rows and at most 64 held-out rows. They include eigenvalues, jittered conditioning, variance, effective rank, off-diagonal quantiles, and before/after residual alignment. The held-out diagnostic is reporting only.

## Phase A: residual alignment

With `center(K)=HKH`, the implemented CKA is

\[
\frac{\langle HKH,HRH\rangle_F}{\|HKH\|_F\|HRH\|_F+10^{-12}},\qquad R=rr^T.
\]

The objective is `-CKA(K,rr^T) + mu*CKA(K,K_T) + lambda_theta*||theta-theta_0||^2`.

Each training batch contains both classes, sampled approximately half per class with replacement when the minority is scarce. **This objective is class-balanced sampled alignment, not full-population alignment.** Validation uses fixed balanced samples for comparable stopping diagnostics. Residual targets in A come exclusively from teacher cross-fitting inside A; B targets use the teacher fitted on A. B labels enter phase A only for validation/selection. `mu=0` by default; nonzero values are an optional redundancy ablation, not an orthogonality constraint.

Adam, plateau learning-rate reduction, gradient clipping, parameter anchoring, and validation early stopping limit capacity. Alignment curves report training-batch and held-out meta-validation CKA. Stronger alignment does not imply better screening.

## Phase B: differentiable bilevel training

Level A aligns a kernel once and fits a corrector. **Level B updates the circuit through validation loss after an inner corrector fit.** For each meta task, split the current outer-training partition into group-disjoint A and B:

1. Generate teacher OOF probabilities entirely inside A; separately fit the A teacher to predict B.
2. Fit imputation/scaling on A only; choose landmarks exclusively within A.
3. Start alpha at zero and unroll functional SGD on

\[
\frac1{|A|}\sum_{i\in A} w_i\,\operatorname{BCE}(s_{T,i}^{OOF}+K_{iL}\alpha,y_i)
+\lambda_\alpha\alpha^T(K_{LL}+10^{-6}I)\alpha.
\]

4. Evaluate unweighted B BCE using `s_T^(A)(B)+K_BL*alpha`. Differentiate through all inner updates with `torch.autograd.grad(create_graph=True)` and update circuit parameters.

The original presets use SGD; the revised preset uses the differentiable Newton solver described above. Both implement a **finite, truncated unroll**, not the exact `argmin_alpha` hypergradient or an implicit solve. Mean losses replace mathematical sums, so regularization weights follow the mean-loss convention. Configurable inner step sizes are capped by a differentiable conservative Hessian bound to keep nearly constant, large landmark kernels stable. Alpha is reset for every outer evaluation. No quantum features are detached during this optimization. The final refit can use more alpha steps than the unroll; that truncation/refit mismatch is an explicit approximation.

Optional `max_inner_samples` and `max_meta_samples` use proportional stratified samples inside their respective allowed partitions. They approximate the full objectives; the full preset disables both. Teacher cross-fitting and scaler fitting still use all A rows. Meta tasks have independently fitted teachers/scalers, and their outer losses are averaged. Multi-task sharing reduces reliance on a single split without exposing outer-test data. Choosing circuit parameters by B loss is model selection; B is not an unbiased evaluation set.

A fixed seed controls Python, NumPy, Torch, sampling, splits, and initialization. Exact simulation has no shot RNG. Set `device` to `cpu`, `cuda`, or `auto`; unsupported deterministic GPU operations raise. CUDA may require `CUBLAS_WORKSPACE_CONFIG=:4096:8`. GPU execution has not been benchmarked here.

Class weights default to none. Optional balanced weights are computed from the current inner partition alone. All combined sigmoid outputs are explicitly marked `probability_is_calibrated=false`; Brier scores and reliability plots measure them, and **no weighted output is claimed calibrated**. Post-hoc corrector calibration is not implemented.

Optional outer ranking loss uses at most 256 positive/negative B pairs, prioritizing teacher-misranked pairs. `ranking_weight=0` by default. These pairs enter only the outer objective; B labels cannot change alpha for fixed theta. A regularizer anchors bilevel parameters to their initialization (aligned theta for M5). The selected state minimizes internal objective across steps, and the chosen circuit is refitted with a new OOF teacher and alpha on all outer-training rows. The untouched outer fold is then evaluated.

## Controls

All controls share outer folds, teacher probabilities, descriptors, angle transforms, landmark policy, refit budget, and initialization seed. Original presets also share fixed gamma and alpha regularization; v2 selects those separately for the classical and fixed quantum families using the same internal grid budget, then shares the quantum settings across M2–M6.

| ID | Residual learner |
|---|---|
| M0 | Teacher alone |
| M1 | Classical RBF on the identical 11 scaled descriptors |
| M2 | Fixed projected quantum kernel |
| M3 | Residual-CKA initialization only |
| M4 | Bilevel optimization from initial circuit |
| M5 | Residual CKA followed by bilevel optimization (primary method) |
| M6 | Label CKA instead of residual CKA, same circuit and alignment budget as M3 |

M6 controls label-vs-residual alignment under the same budget as M3; it does not receive M5's extra bilevel budget. M5-vs-M4 isolates the added alignment stage. Every reported configuration is fixed in YAML; no ablation winner is chosen on outer-test labels. To study nonzero redundancy or ranking weights, create a new inherited YAML with a new output directory and run the same folds.

## Validation and reporting

The runner reuses `dreamq.cross_validation.fold_assignments` and `make_splits` (StratifiedGroupKFold). Identity splits group identical canonical structures; scaffold splits use the existing non-isomeric Murcko groups, including one conservative acyclic group. The extension preserves existing experiments and their files; it uses an explicit three-fold, one-repetition protocol instead of their five folds/three repetitions. Matching settings/data use the existing persisted-fold signature/format inside the isolated output directory. Fold counts may reduce if necessary, with limitations saved; infeasible scaffold splits raise rather than becoming random splits. Current runner supports one repetition; use separate seeded runs for sensitivity analyses.

AP is sklearn average precision, with prevalence reported as reference. Other metrics include ROC-AUC, EF@1/2/5/10%, precision/recall/hits at configured k, confusion metrics, Brier score, and reliability bins. Fractional screening budgets use `ceil(f*n)` clamped to `[1,n]`; ties receive expected hits under uniform tie ordering through the existing metrics implementation. Diagnostic identity lists use deterministic source order for ties, and should be read alongside those tie-adjusted aggregate metrics. False-negative recoveries and false-positive demotions are reported both at threshold 0.5 and at the first configured top-k.

Similarity analyses use only **training positive** fingerprints. Fixed similarity bins `[0,.2), [.2,.4), [.4,.6), [.6,1]` report AP and positive counts; single-class bins have undefined AP. Scaffold-holdout performance is the separate scaffold strategy, not a post-hoc regrouping of random folds. Results report pooled OOF AP and mean/SD fold AP: pooled ranking can change because of between-fold score scales even when within-fold rankings barely move.

Paired fold AP differences and a paired chemical-identity bootstrap of fixed OOF predictions quantify conditional uncertainty. The same sampled identities are used for every control/teacher pair. This does not include training/selection uncertainty or scaffold dependence and does not establish significance from correlated folds or 39 positives. Paired results on the development subset cannot be transferred to the challenge prevalence.

Outputs under each preset's artifact directory include:

- `provenance.json`: resolved configuration, seed, git commit, package versions, labeled-source checksum, dataset signature, approximations, development status.
- `folds/`: persisted assignments and split feasibility metadata.
- `{strategy}/fold_{k}/teacher_oof.csv`, teacher/calibration audit JSON, task-level A/B/OOF audits, serialized final teacher.
- `{strategy}/fold_{k}/M*/correction.joblib`: fitted scaler, trained circuit, landmark features, coefficients, and settings; usable with `.predict(raw_descriptors)` without refitting. Teacher and corrector are stored separately.
- Per-model refit audit (all training/landmark indices), selected settings, training curves, before/after kernel samples and diagnostics, alignment/bilevel/kernel plots.
- `{strategy}/ranked_validation.csv`: compound/structure/scaffold IDs, true activity, teacher logit/probability, correction, combined logit/sigmoid output, calibration flag, training-hit similarity, model and fold. `quantum_correction` is retained as the requested common schema; `correction_type` distinguishes M1's classical correction.
- `fold_metrics.csv`, `results.csv/json`, paired conditional uncertainty, calibration bins, similarity metrics, residual recovery/demotion diagnostics.
- PR, ROC, enrichment, teacher residual, correction, residual scatter, reliability, similarity performance, and fold comparison PNGs.
- Root `results.csv`: final M0–M6 comparison across requested strategies.

## Complexity and limitations

For q qubits, d descriptors, L layers, and E interactions, state simulation costs approximately `O(N*L*(d+E+q)*2^q)`. Retained autograd activations and higher-order gradients multiply memory use. Projection is batched, but graphs for a complete meta task remain live until backpropagation; block sizes alone do not make full-data hypergradient memory constant. Meta tasks backpropagate sequentially. The landmark learner stores `N*M` kernels and `M*M` landmark matrices, not an `N*N` quantum kernel. Alignment stores only batch-square kernels. Exact Tanimoto SVMs still need dense classical training kernels and nested calibration increases their runtime.

Implemented mathematical components are the additive logit model, projected Gaussian kernel, centered alignment, RKHS-inspired penalty, and differentiable finite-step bilevel objective. Numerical approximations are finite SGD unrolling/refit, clipping, bounded step sizes, and optional proportional subsampling. Experimental heuristics include shared-wire descriptor reuploading, class-balanced CKA batches, fixed bandwidth, uniform landmarks, tiny fixed circuit capacity, and internal early stopping. In the original presets, uniform landmarks can miss rare hits; residual learning remains possible through similarities, but landmark selection is a useful future ablation.

Not implemented: optional 3D conformer descriptors, QPU/noisy execution, implicit exact inner solves, standalone Nyström predictors, large or adaptive hyperparameter searches, post-hoc combined-probability calibration, repeated-CV pooling, and unlabeled challenge inference. The requested deliverable is labeled nested validation; no unlabeled activities are fabricated. The original full-data run was completed and is analyzed in the [full-run report](../../../docs/ra_qkl_full_analysis.md). The revised full quantum run has also completed; its results and remaining limits are documented in the [v2 results analysis](../../../docs/ra_qkl_v2_results.md). See [implementation report](../../../docs/ra_qkl_implementation.md) for actual executions.
