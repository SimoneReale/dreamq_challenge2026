# Evidence and limits

1. Frozen checkpoint inference: tested on CPU using the original VM environment. Numerical tolerances and exact top30 are checked against saved predictions, including the masking diagnostic. See `results/verification.json`.
2. Recorded cross-validation: computed from stored outer-fold predictions; verifies labels, groups and metric agreement. See `results/cv_verification.json`. No model is retrained by this check.
3. C10 and ErG branch retraining: optional script uses the five saved hybrid baseline refits. All five seeds were refitted and reproduced the corresponding frozen-member logits with maximum absolute error zero on this VM. See `results/refitted_classical_branches/verification.json`.
4. Atom Pair residual head retraining: the optional script regenerates out-of-fold predictions using 15 saved hybrid models and refits the five heads. All five matched the frozen corrections exactly on the original GPU. See `results/refitted_atom_pair/verification.json`. The hybrid models are not retrained.
5. Full end-to-end retraining: not supplied as a validated one-command reproduction. Historical nested baseline selection, all intermediate model states, complete executable environment and any unavailable historical caches must be independently archived and tested. Described method and source snapshot are included, but exact reproduction from scratch remains unproven.
6. Sharing: challenge input data and model checkpoints are included locally. Verify licensing and Synapse terms before sharing or publishing.
