# Scheme 1 joint training

This directory implements the manuscript's four-term objective and matched
J0–J3 controls. The central implementation is `train_scheme1.py`; resolved
settings and provenance are in `CONFIG.json`.

The minimized objective is `A + B - C + D`, corresponding to maximizing
`-A -B + C -D` in Eq. (112). A is the native MARDM denoising loss. B is the
existing Eq. (51) residual on the all-mask Eq. (108) clean estimate, with the
P3 virtual-observation scales and Eq. (110) posterior-variance weight. C is
the exact log-space forward-recursion measurement partition, negated for
minimization. D is the full-covariance posterior/prior geometry KL with a
per-foot free-nats floor.

The geometry draw is reparameterized. The conditional contact path is drawn by
the repository's exact FFBS sampler under `no_grad`. The Eq. (51) physical
branch detaches geometry and tolerance scales inside the residual, while the
separate generator-conditioning path remains differentiable. The frozen AE
weights remain fixed and the decoder remains in the autograd graph.

## Matched arms

* J0 uses A with the P3 posterior frozen.
* J1 uses A+B with the P3 posterior frozen, providing the Scheme 2 control.
* J2 uses A−C+D with posterior parameters trainable.
* J3 uses A+B−C+D with posterior parameters trainable.

All arms use the same P0 EMA generator initialization and identical native
training RNG/data streams. Generator trainability matches the 18 P0 contact
and conditioning-facing parameters. Posterior modules are added only in J2/J3.

## Launch

Run from the repository root in the MARDM Python environment.

```sh
python -u experiments/scheme1_joint_training/train_scheme1.py \
  --arm J3 --device cuda:0 --output /disk4/jaehoon/physmard_scheme1_joint_training_20261216/J3
```

The defaults are 1,000 updates with checkpoints at 0, 100, 300 and 1,000.
The script saves resumable optimizer and RNG states, raw and EMA generator
parameters, posterior state, per-objective/per-group gradient norms, A/B
gradient cosines, state occupancy and tolerance scales.

## Deviations and provenance notes

P0 stores EMA trainable-parameter deltas while its AdamW moments correspond to
raw parameters. The campaign therefore uses fresh, matched AdamW state rather
than attaching raw moments to EMA weights. The base generator checkpoint and
P0 deltas are combined exactly as the P0 EMA initialization was constructed.
The P3 checkpoint is the fitted posterior warm start. Its history is not
claimed to be an exact, full Scheme 1 posterior.

The manuscript requires a non-annealed minimum-nats floor for D but does not
give a numeric value in the inspected text. This campaign selects 0.1 nat per
foot, explicitly documented in the configuration.

`c_PIDM=2.6145e-9` is inherited from the prior P0/P1 continuation calibration.
It is a checkpoint-specific adaptation of the manuscript estimator, not a
new likelihood. The physical term continues to use the original residual and
calibration; no new physical objective is introduced.
