# Prediction-conditioned physical distillation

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
