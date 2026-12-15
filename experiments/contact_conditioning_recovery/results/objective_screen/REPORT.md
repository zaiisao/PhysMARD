# Frozen P0 objective screening

Calibration 8 / evaluation 24 unique source motions; 2 draws, 3 timesteps, full and partial masks.

Negative normalized derivatives reduce the metric. Energy reductions alone are not evidence of improved motion. See reference-error columns and all context-specific summaries.

|Candidate|Stick risk|Normalized risk|Root velocity error|Relative velocity error|Root energy|Air energy|Penetration barrier|
|---|---:|---:|---:|---:|---:|---:|---:|
|native|-0.066|-0.057|-0.060|-0.111|-0.002|+0.070|-0.000|
|native_original_physics|-0.128|-0.093|-0.072|-0.123|-0.034|+0.026|+0.009|
|native_world_vel_0.3|-0.092|-0.054|-0.235|-0.274|-0.026|+0.043|+0.001|
|native_separate_0.3|-0.098|-0.058|-0.230|-0.313|-0.025|+0.049|+0.001|
|native_separate_local_0.3|-0.094|-0.053|-0.245|-0.282|-0.029|+0.039|+0.001|
|native_stick_norm_0.3|-0.310|-0.501|-0.132|-0.143|+0.025|+0.092|+0.023|
|separate_0.3_stick_norm_0.1|-0.208|-0.255|-0.269|-0.326|-0.009|+0.055|+0.011|
|separate_0.3_stick_norm_0.1_pen_pitch|-0.183|-0.218|-0.253|-0.303|-0.017|+0.046|-0.194|
|separate_0.3_stick_norm_0.1_pen_pitch_air|-0.132|-0.165|-0.362|-0.418|+0.008|+0.066|-0.149|
|native_physics_tbalanced_0.3|-0.255|-0.155|-0.095|-0.143|-0.128|-0.105|+0.022|

Stochastic gradient records: 48; failed cases: 0.
Compare split-half reliability before interpreting point/MC cosine.

- Evaluation-mode frozen Euclidean VJPs; no AdamW or actual training updates.
- Calibration and evaluation disjoint within validation split; not an untouched test set.
- Reference reconstruction uses AE-decoded reference, not raw ground truth.
- Fixed outer context stochastic DDPM gradients, not native MAR gradients.
- Candidate coefficients are diagnostic fixed calibration scales; not final training hyperparameters.
- Normalized residual can reward increased energy; inspect reference errors and energy together.
- Unilateral support barrier is a proposed diagnostic, not calibrated manuscript likelihood.
