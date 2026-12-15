# Experiment report

## Status

Bounded implementation preflight passed on `cuda:0` (NVIDIA RTX A6000). Persistent B/C training is the next authorized stage. No performance conclusion is available yet.

## Matched native control

The reusable A artifacts are under `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/coordination_sample_based_supervision_20261215/A/`. Its manifest records initializer SHA `7e8ea535…aedfa5`, the same base checkpoint, data split, matched raw P0 deltas and inherited AdamW moments, trainable names, learning rates, seed `2026121601`, batch size 4, and P0 data order/cursor. The +1000 A checkpoint SHA is `7b61d64a7b4d3563d7153025c295db746927f70d47099a8814ee0cce426975f8`. The +0/+100/+300/+1000 checkpoints are referenced rather than copied.

## Preflight results

The two-motion reversible preflight is recorded in `preflight_gpu0.json`. Native gradient norm was 0.03537. Unweighted physical gradient norms were 407.88 for B and 7.56 for C. The per-update policy selected alpha `8.67e-6` for B and `4.68e-4` for C, capping both weighted gradient ratios at 0.10. One-step and sampled gradients had low cosine with the native gradient (0.009 and 0.024). Measured incremental AdamW update norms were 0.00250 for B and 0.00231 for C, against native update norm 0.06510.

The completed-sample estimator differentiated all 41 valid tokens in the short calibration batch. Sampler forward parity error was exactly zero. Exact restoration of model parameters, EMA, optimizer state and RNG passed. The single-update held-out NLL values are recorded for implementation diagnostics and are not interpreted as causal gains.

At this calibration draw, velocity was the largest Eq. 51 component by loss and gradient norm. The free-velocity component had a small gradient in C, while sticking velocity dominated the sampled loss. These terms remain the joint manuscript likelihood. Component attribution was diagnostic only.

## Interpretation limits

This small reversible preflight only detects implementation failures and extreme conflicts. It is not an efficacy test. C differentiates only through the final three reverse transitions, and therefore approximates rather than equals a full sampled-trajectory gradient. The B/C estimator contrast also intentionally differs in timestep weighting: B follows the one-step inverse-variance convention, while C does not transfer that posterior-variance factor to a completed sample. Gradient-budget normalization is the matched optimization control.

Training curves, generation comparisons, and final conclusions will be appended at the authorized milestones.
