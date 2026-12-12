## Title

**Final submission ID:** [TO BE ADDED: Synapse submission ID associated with the final prediction CSV]

**Leaderboard submission IDs:** 9785611 - 9785664

**Challenge phase:** Phase 1 Retrospective Phase

**ML training confirmation (`trained_on_ASMS_data`):** Yes.

**External data usage (`external_data_used`):** No for the final C10/ErG model, which uses fingerprints and descriptors generated from the provided molecular structures. Pretrained representations and external software/checkpoints were used in exploratory comparisons, but not as inputs to the final prediction model. [TO BE CONFIRMED: whether the organizers require exploratory use of external pretrained models to be declared under this field.]

### Team

#### People

- Simone Reale, Politecnico di Milano
- Marco Garlini, Politecnico di Milano
- Oscar Belletti, Politecnico di Milano
- Domenico Piscitelli, Politecnico di Milano
- Valeria Benedetta Cecilia Visani, Politecnico di Milano
- Elisabetta Di Nitto, Politecnico di Milano
- Laura Belvisi, Università degli Studi di Milano
- Monica Civera, Università degli Studi di Milano
- Francesca Tanda, Università degli Studi di Milano
- Andrea Panzeri, Università degli Studi di Milano

#### Institutions

- Politecnico di Milano, 20133, Milan, Milan, Italy
- Università degli Studi di Milano, 20122, Milan, Milan, Italy

### Dataset

Models were trained on the provided `retrospective_revealed_labels.csv` file (Synapse ID: syn77901162). The labeled dataset contained 6,580 compound records: 39 labeled positive and 6,541 labeled negative. Predictions were generated for the 300 compounds in the retrospective leaderboard set; their labels were not used to fit the models.

Three pretrained molecular and pharmacophoric representations were available for exploratory comparisons as fixed feature extractors, with no fine-tuning in our experiments: CLAMP, CheMeleon, and PharmacoMatch. They were **not** inputs to the final C10/ErG model. The exact upstream generation and preprocessing of the supplied embedding files were not independently verified in our pipeline.

### ASMS Data and Labels

We used the binary `Label` values supplied in the retrospective labeled file as training targets: `1` as positive and `0` as negative. The final model was fitted to all 6,580 labeled records. The strongly imbalanced distribution was addressed through regularized models, group-aware cross-validation and calibration; the ErG landmark ridge branch additionally used class-balanced loss weights. The Atom Pair offset-logistic correction did not use class weights. No unlabeled compound was assigned an artificial negative label or used as a supervised training example.

The ASMS experimental definition of positive and negative, the relationship to SPR-confirmed positives, and the treatment of uncertain or potentially false-negative compounds in the organizers' label generation cannot be established from the binary CSV alone. In our supervised training, the supplied labels were consumed as provided; negative labels should not be interpreted as proof of absence of binding.

### Data Preparation

Raw molecular records were parsed from the provided SMILES using RDKit and converted to canonical isomeric SMILES for molecular identity and fingerprint generation. Invalid labeled and leaderboard structures and duplicate compound identifiers were checked; the pipeline did not silently remove training rows.

- **Duplicate handling:** the audit found 6,579 unique canonical structures among 6,580 labeled records, with one structure represented by two records and no conflicting labels for a structure. Both records were retained. Split procedures grouped by structure identity or scaffold to avoid separating identical structures between training and validation.
- **Molecular standardization and cleaning:** the final prediction pipeline used RDKit parsing and canonicalization of the supplied SMILES. We did not apply the CDPKit salt-stripping, protonation-standardization or conformer-generation pipeline to the final C10/ErG inputs.
- **Descriptors and fingerprints:** the final model used 2,048-bit Morgan fingerprints with radius 2 for Tanimoto similarity; RDKit Gobbi Pharm2D fingerprints folded to 2,048 bits; 4,096-dimensional 2D Atom Pair count fingerprints with chirality; and RDKit ErG reduced-graph descriptors. Atom Pair counts were transformed by `log1p` and L2-normalized. ErG features were transformed by `log1p`.
- **Quantum input and dimensionality reduction:** Pharm2D features were processed within the training partition and reduced to 12 components by PLS using the cross-fitted residuals of the Tanimoto teacher as the supervised target. The fitted scaling and angle transformation were applied to validation or prediction molecules without refitting on their labels.
- **Exploratory representations:** 3D conformers, pharmacophores, ECFP4/FCFP4 variants, selected 2D descriptors, SpectralScore, USRCAT, ElectroShape, CLAMP, CheMeleon, PharmacoMatch and a hybrid Coulomb adjacency representation were investigated or prepared separately. They were not inputs to the submitted C10/ErG prediction pipeline. Specific upstream preprocessing and pretrained-model provenance for the supplied embeddings require confirmation by the feature-generation team.
- **Validation splits:** we used scaffold-grouped and structure-identity-grouped stratified cross-validation, with supervised preprocessing and calibration confined to training partitions.

The difference between the supplied embedding and official labeled-file structures for `Z1139280676` was recorded in exploratory embedding experiments. The final C10/ErG model uses the structure in the official labeled CSV and does not use that supplied embedding; no correction of the official SMILES is claimed here.

### Model Architecture

The model consists of a hybrid and classical ensemble, named **C10/ErG 30/15**. Its molecular inputs are Morgan, Pharm2D, Atom Pair and ErG representations. Within each full-data member, the predicted probabilities of three branches are combined using fixed weights:

1. **55% hybrid baseline:** a Morgan–Tanimoto SVM teacher, corrected by an offset logistic model using Pharm2D-derived PLS12 and QFE features, followed by a regularized Atom Pair residual correction.
2. **30% C10:** a Morgan–Tanimoto SVM with `C = 10` and group-aware sigmoid calibration.
3. **15% ErG:** a class-balanced Nyström kernel ridge model using ErG features and generalized Tanimoto similarity; two regularization strengths are separately calibrated and their probabilities averaged.

The branch mixture is converted to a logit for each member. Five full-data members were fitted using seeds 2055–2059; the final logit is the mean of their logits. Applying the sigmoid gives the continuous final score used for ranking. The model was selected as a fixed hybrid ensemble from previously explored alternatives, using grouped validation and considering the first leaderboard result. The five-member full-refit ensemble is a deployment choice; the single-member outer-fold estimates do not directly evaluate this exact bagged ensemble.

### Quantum Approach

The quantum approach is based on digitized counterdiabatic feature extraction, where samples are embedded into a quantum circuit and expectation values are extracted. These expectation values are used as features by a classical residual classifier. The circuit is motivated by a counterdiabatic approximation to a feature-dependent Hamiltonian; an approximate ground state or predictive advantage is not guaranteed.

For this circuit, one qubit is used per reduced feature: 12 PLS components are encoded on 12 qubits. The circuit is composed as follows:

- A Hadamard gate is applied to each qubit.
- An RY gate parametrized by `-4 * feature[idx] * alpha` is applied to each qubit `idx`, after the fitted input scaling.
- RZY interactions are applied on the edges of a selected ring, with angles derived from the training-set mutual information between the corresponding features and the per-sample alpha. The gate is decomposed into rotations and CNOT gates.
- Interactions with reversed Z/Y roles are applied on the same edges.
- The Z expectation value is calculated on each qubit, and the two-body ZZ expectation value is calculated for each edge of the selected ring.

The alpha coefficient is computed analytically for each encoded sample from the input features and selected coupling matrix. The mutual information matrix is estimated on the training partition with scikit-learn's `mutual_info_regression`, using a fixed seed. The ring maximizing cumulative pairwise mutual information is selected classically; for 12 features the implementation uses exact Held–Karp dynamic programming.

The circuit produces **24 quantum expectation values**, comprising 12 Z and 12 ring-edge ZZ values. They are concatenated with the 12 classical PLS coordinates, giving 36 features to the regularized logistic residual corrector. The corrector is trained with cross-fitted teacher offsets. Circuit angle/coupling scale choices are selected from a finite training-only alignment grid; this is not gradient training of a variational circuit. For the inspected refits, the Qiskit reference circuit had depth 99 before hardware-specific transpilation, with 48 CNOT gates; the depth and count after routing depend on the target device. The quantum expectations were simulated without noise or finite shots.

### Quantum Criticality

The role of quantum feature extraction is to provide a nonlinear representation in which relationships between the reduced pharmacophore features can become more accessible to the downstream model. The circuit couples the 12 PLS components and measures both single-qubit Z observables and two-qubit ZZ correlations. These 24 observables, together with the original PLS coordinates, allow a simple regularized logistic residual model to use interactions that would not be directly available to a linear model using the PLS coordinates alone. This is a motivation for using QFE in our small-data setting, where a compact downstream classifier can help control model complexity.

In an earlier exploratory cross-validation comparison using Pharm2D/PLS12 and a residual logistic model, adding aligned QFE features increased mean pooled out-of-fold average precision on scaffold splits from **0.310388 to 0.322565** (ΔAP **+0.012177**, approximately **+3.9% relative**). The corresponding stratified result was **0.415833 without QFE versus 0.412753 with QFE** (ΔAP **−0.003080**). These are two-seed results for a related exploratory pipeline, not a matched ablation of the final C10/ErG ensemble; the scaffold improvement also varied between seeds.

For the final ensemble, masking the quantum expectation-value features after training changed the sigmoid-transformed scores of the selected 30 leaderboard compounds by a median of **1.70** and a mean of **2.24 percentage points in absolute value**, indicating that the features contribute to the scoring function. The selected set of 30 remained unchanged. This masking diagnostic does not retrain the classifier or measure a change in predictive accuracy; a matched classical retraining would be needed to isolate the QFE contribution in the final ensemble.

### Model Training and Selection

The Morgan–Tanimoto teachers were trained as SVMs; the separate C10 branch uses `C = 10`. Sigmoid calibration was fitted from group-aware out-of-fold margins. The hybrid residual logistic corrections use regularized logistic objectives and cross-fitted teacher offsets; the Atom Pair correction uses L2 regularization 0.1 and scale 0.5. The ErG branch uses training-only positive, hard-negative and random-negative landmarks, class-balanced Nyström ridge with regularization values 10 and 100, and group-aware sigmoid calibration. Its two calibrated probability outputs are averaged.

Pharm2D PLS and QFE coupling estimates were fitted inside the training portion of each evaluation fold. A finite set of circuit angle and coupling scales was compared on training residual alignment. The baseline, C10 and ErG probabilities were combined with fixed weights 0.55/0.30/0.15; five final model members used seeds 2055–2059. Logistic correction coefficients were optimized with L-BFGS-B.

We evaluated model alternatives during development. The first leaderboard submission (9785611) yielded eight hits, and that aggregate feedback was considered when choosing the final candidate. [TO BE COMPLETED: whether and how the result for leaderboard submission 9785664 influenced the final choice.] The labeled dataset was reused throughout development, so repeated model exploration may have introduced selection bias even when each split was group-safe.

### ASMS Evaluation

We evaluated the fixed C10/ErG recipe with five split seeds (3101–3105), three outer folds per seed, and two grouping strategies: scaffold and structure-identity-grouped stratified. Each outer validation fold was excluded from supervised preprocessing, model fitting and calibration. The same 39 labeled positives were reused across seeds; folds and seeds are not independent experimental datasets.

| Strategy | Mean average precision | Mean hits@10 | Mean hits@30 | Mean hits@100 |
|---|---:|---:|---:|---:|
| Scaffold | 0.4431 | 5.33 | 8.13 | 10.27 |
| Stratified by identity | 0.4632 | 5.60 | 8.07 | 10.33 |

Hits are averages over outer validation folds of approximately 2,193 molecules, not expected counts in the 300-compound leaderboard. For the five-seed scaffold and stratified evaluations, mean outside-family hits@30 were 0.27 and 0.40, respectively. Here “outside family” uses our operational SMARTS/graph rule for a secondary amide with aromatic groups on both disconnected sides; it is not a universal definition of all secondary amides. Under that rule, 9 of the 39 labeled positives were outside the motif family. The earlier five named SDF cases are a diagnostic subset, not the complete outside-family set.

The hybrid baseline and C10/ErG alternatives were compared on the same folds. The quantum masking analysis is described above; the available matched ablation does not retrain the complete classical workflow. The model may exploit the overrepresented aromatic secondary-amide family and miss structurally different binders. Predicted scores were generated for all 300 held-out compounds by the full-data ensemble.

### Quantum Execution

The quantum component was simulated without noise using batched exact real-valued statevector evolution implemented in PyTorch/CUDA on an NVIDIA A2 GPU. “Exact” here means no shot-sampling approximation, subject to finite-precision numerical error. Qiskit was used to construct the reference circuit and in independent checks of the simulator; production feature generation was not performed with Qiskit `StatevectorEstimator` on a CPU. No finite number of shots was used.

The inspected refit diagnostics record a 12-qubit circuit, depth 99 before hardware-specific transpilation and 24 expectation-value features.

### Scalability and Hardware Readiness

Before running the quantum component, Pharm2D is reduced to 12 features, which are embedded in 12 qubits. For this configuration the quantum output contains 24 expectation values; the residual classifier also receives the 12 classical PLS scores. Classical preprocessing and model inference scale with the number of compounds and input feature dimensions. An exact statevector simulation has memory scaling exponential in the number of qubits; batch size also affects memory use.

The number of qubits in this encoding grows with the chosen number of PLS features. The circuit has a ring of pairwise interactions, but its hardware-transpiled depth depends on the selected ring, gate decomposition, connectivity and routing; we do not assume a universal increment of eight layers per feature. There are `(n-1)!/2` distinct undirected rings up to rotation and reflection, but the 12-feature implementation used exact Held–Karp dynamic programming rather than enumerating all orderings. Its computational cost still grows rapidly with feature dimension.

A transfer to real quantum hardware would require transpilation to the target topology, a feasible layout and routing for the selected interactions, and finite-shot estimates of the Z and ZZ observables. The shared Z-basis observables can in principle be estimated from the same measurement basis, subject to shot allocation and precision requirements. Device noise, gate depth, calibration and statistical shot noise must be assessed experimentally; neither hardware accuracy nor an advantage from noise has been demonstrated here.

### Workflow

#### Molecular Representation

The supplied molecular SMILES were parsed and canonicalized with RDKit. Morgan, Pharm2D, Atom Pair and ErG representations were generated. Pharm2D was reduced using training-fitted PLS12 on cross-fitted teacher residuals; data scaling and angle encoding were fitted within each training partition.

#### Feature to Qubit Mapping

Mutual information between the dimensionally reduced features of the training set was computed classically with a fixed seed. An exact maximum-weight ring was selected using Held–Karp dynamic programming. Its edges and mutual-information values determine the pairwise interactions in the counterdiabatic QFE circuit. The alpha coefficient depends on each sample and the selected couplings.

#### Quantum Feature Extraction

For each sample, the 12 reduced features and its analytically computed alpha determine the circuit angles. The circuit is simulated to obtain 12 Z and 12 ring-edge ZZ expectation values. These quantum-derived features are concatenated with the 12 PLS coordinates for the residual classifier.

#### Classical Post-Processing

A regularized logistic model corrects the Tanimoto teacher score using the concatenated features; an Atom Pair offset-logistic correction is then applied. The hybrid baseline, C10 and ErG branch probabilities are combined with weights 0.55/0.30/0.15. Five member logits are averaged to rank compounds.

### Final Prediction Generation

The selected checkpoint is the five-member `c10_erg_30_15` model fitted on all 6,580 labeled records. Each member combines its three branches as described above; the five resulting logits are averaged and transformed by the sigmoid for the `score` column. The 30 highest scores define `SEL_30 = 1`, with ties resolved by CatalogID. The `binding` column is set to 1 when the final sigmoid score is at least 0.5. All 300 official leaderboard identifiers received finite predictions; no missing predictions required imputation at export.

The final CSV contains columns `CatalogID,binding,SEL_30,score`. Exactly 30 rows have `SEL_30 = 1`. Thirteen rows have `binding = 1`; selecting 30 compounds and applying a 0.5 classification threshold are distinct operations.

### Reproducibility

Python, RDKit, scikit-learn, SciPy, NumPy, Qiskit and PyTorch/CUDA were used. In the environment inspected after the run, the versions were Python 3.14.4, RDKit 2026.03.6, scikit-learn 1.9.1, SciPy 1.18.1, NumPy 2.5.4, Qiskit 2.6.2 and PyTorch 2.15.0+cu132. The mutual-information estimator was seeded, rather than unseeded. Full-refit seeds were 2055–2059; confirmation split seeds were 3101–3105.

A local `replication_package/` contains the frozen five-member checkpoint, source and configuration snapshot, supplied data and manifest, outer-fold predictions and audits, reference outputs and an inventory of the environment observed during packaging. On the original VM, the following commands reproduce checkpoint inference and verify the recorded cross-validation metrics:

```bash
export PYTHONPATH="$PWD/.venv-pgk2-v2-overrides:$PWD/.venv-pqk-overrides:$PWD/.venv-cuda-overrides"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python replication_package/replicate_predictions.py --device cpu
.venv/bin/python replication_package/verify_cross_validation.py
```

The checkpoint-inference test regenerated all 300 logits with maximum absolute error 3.56e-15, preserved the ordered top-30 and verified the masking scores. The cross-validation check reproduced all recorded fold metrics and checked group separation; it does not retrain the fold models. The package also contains the five saved hybrid baseline refits and an optional script to refit the C10 and ErG branches. This partial refitting procedure was verified on the original VM for all five seeds: each reconstructed member reproduced its frozen-member logits on all 300 compounds with maximum absolute error zero. An additional script reconstructs out-of-fold predictions from the 15 saved hybrid fold models and refits the five Atom Pair heads; on the original GPU, all five reproduced the frozen corrections with maximum absolute error zero. These checks do not retrain the QFE/PLS fold models. A complete end-to-end retraining from raw labels has not been validated in a standalone environment. **[TO BE COMPLETED: public repository or Synapse ID, access and redistribution permissions, exact archived historical environment and validated full retraining procedure.]**

### Limitations

A strong limitation of this workflow is the structure of the dataset: only 39 of 6,580 labeled records are positive. Under our operational aromatic-secondary-amide rule, nine positives are outside the motif family; this includes the five previously singled out for diagnosis. The model may learn the overrepresented family instead of generalizable binding properties. Label imbalance, possible ASMS false negatives and repeated reuse of the small positive set make cross-validation estimates unstable.

The complementarity of the chosen Pharm2D/PLS/QFE representation to the Tanimoto kernel has not been established for the final workflow. The score ablation changes predicted values but leaves the top-30 set unchanged and does not establish improved accuracy or quantum criticality. Matched classical retraining and additional independent data would be needed for a stronger assessment.

The circuit was simulated without noise or shots, and no hardware validation was performed. Noise might alter features and predictions; whether any noise-induced regularization helps is untested. The depth-99 reference circuit may become deeper after hardware routing. Statevector simulation scales exponentially in qubits, and the classical feature-to-ring optimization also becomes costly as dimensionality grows.

### References

The following references are retained from the original draft; not every listed tool or representation is used by the final prediction model.


CDPKit: Seidel T., Chemical Data Processing Toolkit source code repository, https://github.com/molinfo-vienna/CDPKit.
RDKit: Open-source cheminformatics. https://www.rdkit.org.
scikit-fingerprints: Adamczyk, J., et al. “scikit-fingerprints: A Python Library for Scikit-Learn-Compatible Molecular Fingerprints and Chemoinformatics”. J. Chem. Inf. Model. (2026) 66 (20): 13071-13083.
USRCAT: Schreyer, A. M., et al. “USRCAT: real-time ultrafast shape recognition with pharmacophoric constraints”. Journal of Chemoinformatics (2012) 4: 27.
ElectroShape: Armstrong, M. S., et al. “ElectroShape: fast molecular similarity calculations incorporating shape, chirality and electrostatics”. Journal of Computer-Aided Molecular Design (2010) 24: 789-801.
SpectralScore: Toney J. W., et al. “Physics-based molecular fingerprints from spectral graph theory provide efficient geometry-aware measures of chemical similarity”. Chem. Sci. (2026) 17 (47): 22707–22726. Code at https://github.com/hjkgrp/SpectralScore
CLAMP: Seidl, P., et al. “Enhancing Activity Prediction Models in Drug Discovery with the Ability to Understand Human Language”. International Conference on Machine learning. PMLR 202:30458-30490, 2023. (https://proceedings.mlr.press/v202/seidl23a.html).
CheMeleon: Burns, J. W., et al. “Deep Learning Foundation Models for Low-Data Regimes from Classical Molecular Descriptors”. J. Chem. Inf. Model. (2026) 66 (17): 10692–10701. Model weights at https://zenodo.org/records/15460715/files/chemeleon_mp.pt.
ChemProp: Heid, E., et al. “Chemprop: A Machine Learning Package for Chemical Property Prediction”. J. Chem. Inf. Model. (2024) 64 (1): 9–17.
PharmacoMatch: Rose, D., et al. “PharmacoMatch: Efficient 3D Pharmacophore Screening via Neural Subgraph Matching”. Preprint at https://arxiv.org/abs/2409.06316. Model weights available at https://github.com/molinfo-vienna/PharmacoMatch.

Quantum Feature Extraction: Simen, Anton, Carlos Flores-Garrigós, Murilo Henrique De Oliveira, Gabriel Alvarado Barrios, Alejandro Gomez Cadavid, Archismita Dalal, Enrique Solano, Narendra N. Hegade, and Qi Zhang. "Digitized counterdiabatic quantum feature extraction." Scientific Reports (2026).

Digitized Counterdiabatic Approximation: Hegade, Narendra N., Koushik Paul, Yongcheng Ding, Mikel Sanz, Francisco Albarrán-Arriagada, Enrique Solano, and Xi Chen. "Shortcuts to adiabaticity in digitized adiabatic quantum computing." Physical Review Applied 15, no. 2 (2021): 024038.
