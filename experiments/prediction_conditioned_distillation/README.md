# Prediction-conditioned physical distillation

## Source-history replay extension

The original fixed-context evaluation used an arbitrary train-split panel.
`evaluate_fixed_curves.py --seen-history <arm-checkpoint>` now selects a
spread panel from the checkpoint's optimizer source history, with a
canonical-source-disjoint validation panel. It evaluates newly sampled
contexts for those source IDs, not the exact original training batches.
`summarize_seen_source.py` produces paired source-bootstrap comparisons.

Reproduction on GPU 0:

```sh
python experiments/prediction_conditioned_distillation/evaluate_fixed_curves.py \
  --root /disk4/jaehoon/physmard_prediction_conditioned_distillation_20261216 \
  --out experiments/prediction_conditioned_distillation/results/seen_source_fixed_context \
  --device cuda:0 --count 16 \
  --seen-history /disk4/jaehoon/physmard_prediction_conditioned_distillation_20261216/arm_A/checkpoint_001000.pt \
  --seed 2026121623
python experiments/prediction_conditioned_distillation/summarize_seen_source.py \
  --input experiments/prediction_conditioned_distillation/results/seen_source_fixed_context/fixed_curve_per_motion.csv \
  --output experiments/prediction_conditioned_distillation/results/seen_source_fixed_context/paired_contrasts.csv \
  --bootstrap 10000 --seed 2026121624
python experiments/prediction_conditioned_distillation/plot_seen_source_curves.py \
  --input experiments/prediction_conditioned_distillation/results/seen_source_fixed_context/fixed_curve_per_motion.csv \
  --output experiments/prediction_conditioned_distillation/results/seen_source_fixed_context/recovery_curves.png \
  --bootstrap 5000 --seed 2026121625
```

This campaign asks whether a smooth, fixed-intent support-point correction can
be learned from diverse native training contexts and retained by the native
MARDM generator. Inference uses no oracle, projection, IK, or separate corrector.

## Distinguishing experiment

The closest completed work is the eight-step bounded fitting study in
`experiments/comprehensive_physical_failure_audit/results/prediction_conditioned_transfer_independent/`.
Prediction-conditioned targets improved source fit, while held-out recovery
remained near zero. The unanswered question is whether this reflects too few
updates/sources or genuine cross-example incompatibility. Here the variable is
sustained shared-parameter training over the HumanML3D training split, with
disjoint validation sources and matched native stochastic contexts. A useful
held-out recovery curve plus improved uncorrected native samples would justify
continued on-policy/rollout work. Persistent source fitting without held-out
recovery would redirect effort toward target consistency. Good held-out
recovery without native generation gains would isolate sampler transfer.

## Arms

* A uses the native direct-xstart MARDM objective.
* B adds distillation from a frozen copy of the uncorrected initial teacher on
  the same predicted tokens, timesteps, noise, masks, and text/contact inputs.
* C adds the same native objective and distills a prediction-conditioned target
  made by the existing `rho=20` smooth support-point oracle. The oracle sees a
  coherent x0 estimate formed from teacher x0 predictions at selected tokens
  and clean reference latents at unselected context tokens. Its correction is
  limited to selected tokens. Infeasible or non-improving targets remain
  no-ops and are included in training.

All arms share P0 EMA initialization, data order, P3 draws, masks, timestep and
noise draws, optimizer, learning rate, trainable subset, and EMA decay. Fresh
matched AdamW states are used because P0's optimizer state does not cover the
expanded trainable subset. The expanded subset includes all `DiffMLPs.net.*`
parameters plus the trainable contact path and conditioning head.

## Running

Use the MARDM environment. Run `campaign.py --arm {A,B,C} --device cuda:N`
with separate output directories. The default schedule checkpoints at 0, 100,
300, and 1,000 updates. A one-batch calibration can be performed with Arm C
and `--calibrate-only`; the resulting coefficient should be passed identically
to B and C through `--distill-weight`.

Large checkpoints and generated arrays belong on server storage. Compact
configuration, logs, recovery CSVs, and reports belong in this directory.
The generator's native MAR sampler must be used for the final generation test.

## Evaluation artifacts

The +1,000 fixed-context evaluation uses disjoint train-split calibration and
validation panels. Its compact per-motion records and paired source-cluster
bootstrap results are in `results/fixed_context_evaluation/`. The corresponding
fixed tensor contexts remain under the server experiment root listed in
`PROGRESS.md`.

The completed native screen is in `results/native_generation/`. It evaluates
raw and EMA weights for A/B/C under posterior-conditioned and text-only MAR=18
sampling with two paired seeds. The 24 MB generated motion archives remain on
the server. Their exact paths and hashes are in `results/native_generation/manifest.json`.

Re-run the native screen for an arm with:

```bash
CUDA_VISIBLE_DEVICES=0 python -u experiments/prediction_conditioned_distillation/evaluate_native.py \
  --arm C --root /disk4/jaehoon/physmard_prediction_conditioned_distillation_20261216 \
  --out /disk4/jaehoon/physmard_prediction_conditioned_distillation_20261216/generation_arm_C \
  --device cuda:0 --count 32 --seed 2026121610 --seeds 2026121611 2026121612
```

`summarize_native_generation.py` verifies paired keys, aligns per-motion
retrieval rows to the saved panel order, and computes source-cluster bootstrap
contrasts. Small-panel FID is exploratory.
