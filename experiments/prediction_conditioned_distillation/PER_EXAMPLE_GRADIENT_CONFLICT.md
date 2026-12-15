# Per-example gradient alignment at C +300

## Why this gate was run

N28 measured almost antiparallel native and target gradients on two repeated four-motion minibatches. N29 showed that saved AdamW moments did not remove that batch-level conflict. The new question is whether the conflict is universal across motion examples, or varies with the stochastic prediction context. This diagnostic measures one example at a time on eight optimizer-history train IDs and eight disjoint validation IDs. It does not update parameters.

## Setup

The student used raw C +300 weights and the frozen P0 EMA teacher. Each source retained its saved crop, caption, P3 geometry, and contact path. A new deterministic MAR mask, timestep/noise realization, and model stochastic draw was generated per source. The teacher correction was rebuilt from that same clean-prediction context. Native and correction gradients were computed separately on the campaign trainable subset. The original coefficient was used only to report the weighted norm ratio. No parameters or optimizer state were changed.

Execution used MARDM PyTorch 2.2.0 on GPU 0, an NVIDIA RTX A6000. The validation partition was used for measurement only. No test data were accessed.

## Results

Positive native/correction cosine occurred on 6/8 train motions and 8/8 validation motions. Mean per-motion cosines were `0.340` and `0.658`, respectively. No motion had cosine below `−0.5`. The mean weighted auxiliary/native gradient norm ratios were `0.183` on train and `0.194` on validation. The frozen coordinate teacher predicted a mean fixed-path support-speed gain of `0.068 m/s` on train examples and `0.024 m/s` on validation examples.

This differs from N28's near-`−1` aggregate cosine on two repeated minibatches. The conditions are not an exact paired replay. These contexts and teacher targets were regenerated, because the exact historical stochastic training contexts were not saved. The result suggests context-dependent batch conflict, but it does not prove that per-example cosine gating improves updates.

## Decision

The screen supports one small next test. From the same C +300 checkpoint and saved optimizer state, compare a native-only AdamW step, the unfiltered correction update, and a correction update that includes only calibration examples with positive native/auxiliary cosine. The validation gradients must not choose the gate. Evaluate all three updates on the same disjoint validation contexts. Stop this gate if the filtered update fails to improve held-out absolute target recovery or physical support speed without a larger motion-preservation cost.

## Reproduction

```bash
python experiments/prediction_conditioned_distillation/per_example_gradient_conflict.py \
  --device cuda:0 \
  --output /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216/per_example_gradient_conflict
```

Per-motion gradient norms and cosines, summary statistics, and checkpoint/context hashes are under `results/per_example_gradient_conflict/`.
