# Stage D reversible-update audit (independent read-only review)

## Scope

Reviewed `run_reversible_parameter_update.py` and the four final JSON files under `results/reversible_updates/`. No weights/checkpoints were changed during my audit.

## What is sound

- All arms start from the same raw +10,000 RD checkpoint and the matching saved `opt_mardm` AdamW state. The model and optimizer are reloaded before every arm; CUDA/Python/NumPy RNG is reseeded/restored so masks, dropout, endpoint noise, and diffusion noise are matched within each run.
- The t=0 prediction uses `q_sample` at index zero and the native epsilon estimate. The B6 path/support geometry is fixed from the source motion. D2 detaches the first four RIC features before canonical recovery, which blocks direct root/yaw gradients while preserving the forward motion.
- D3 distills selected endpoint clean latent tokens toward an AE-projected Arm-E-style target, not a direct coordinate target. This is a valid feasible-target diagnostic but is not a likelihood or ELBO extension.
- Each physical branch’s scalar weight is calibrated to 5% of the native parameter-gradient norm, then the actual inherited AdamW moments are applied. This is a useful response comparison; gradient norm matching alone does not match Adam-preconditioned updates.
- The final artifacts report exact equality checks for model state, optimizer state, and RNG state after the interventions (`true` in all four final files).

## Caveats / small code issues

1. There is only one calibration motion (M006588) and one disjoint held-out motion (M009606). These are mechanism examples, not source-batch/held-out estimates or evidence of generalization.
2. `parameter_delta_rms` is computed from floating tensors in `state_dict`, which includes fixed floating buffers/CLIP weights in the denominator. Use trainable named parameters only for a strict parameter-update RMS; current values are slightly diluted.
3. RNG restoration checks NumPy’s state array, but not its position/gaussian-cache tuple elements. The script explicitly restores the entire tuple, so actual state should be restored; the verification predicate is incomplete.
4. Pre/post absolute root and non-contact displacement metrics are against recorded physical features, hence include AE reconstruction error. The incremental candidate-minus-D0 output metrics are the cleaner causal response measure.
5. The independently normalized D1/D2/D3 lambdas make each extra branch 5% of the native raw gradient norm, but no gradient cosine/module decomposition is emitted. The D3 weight is large numerically because its latent-MSE gradient scale differs; that is expected and should be described as calibration, not a calibrated probabilistic likelihood.
6. The sampler/evaluation stochastic comparison is a single seeded stochastic endpoint estimate, not an expectation over multiple draws. Keep NLL changes descriptive.

## Numerical snapshot

At full update scale on calibration M006588, candidate-minus-native one-step decoded RMS is approximately 0.11–0.22 mm at root and 0.13–0.25 mm at feet. Fixed B6 NLL is lower (better under the fixed objective) than D0 by 17.1 nats (D1), 30.7 (D2), and 23.2 (D3). On held-out M009606, reductions are smaller: 1.10, 3.01, and 3.57 nats, with incremental root/foot RMS around 0.19/0.18 mm (D1), 0.41/0.39 mm (D2), and 0.46/0.45 mm (D3). These differences are below 0.5 mm and single-motion only; they do not show a robust correction transfer.

At 0.1×, calibration B6 NLL differences from D0 are −0.67 (D1), −3.04 (D2), and −1.08 (D3) nats. At 0.01× they are −1.26, +2.08, and +1.30, respectively. The sign changes at tiny scale for D2/D3 show stochastic/objective sensitivity; this is not a monotonic intervention-strength curve.

The main signal is that the feasible-target parameter loss can slightly improve foot target error, but its decoded change also moves root by about as much as the feet. Root-feature detachment does not guarantee shared-parameter updates preserve root trajectories. This supports the need for Stage E and more paired motions before selecting a correction-distillation experiment.
