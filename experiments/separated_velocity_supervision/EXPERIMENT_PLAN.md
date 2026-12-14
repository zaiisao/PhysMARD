# Separated velocity supervision: decoder and parameter-update preflight

## Scope and decision gates

This is an offline, no-training investigation on the official pretrained vanilla MARDM-DDPM-XL model. The frozen MARDM autoencoder, epsilon objective, model architecture, normalization and native sampler remain unchanged. The evaluation panel is the saved 64-motion validation panel from the temporal-diffusion-head held-out denoising pipeline; no test split is used.

P1 constructs matched clean-latent predictions with identical captions, masks, timesteps and Gaussian noise across objectives. It evaluates component velocity objectives through the nonlinear frozen decoder and compares first-order metric predictions with actual decoded corrections. P2 is authorized by this plan only if P1 shows that E or F improves root and relative-foot reconstruction versus B at equal latent budgets, without materially worsening world-foot or whole-body reconstruction. P3 is authorized only if P2 shows favorable held-out shared-parameter responses. A failed gate is documented and stops later phases.

## Motion coordinates and velocities

The 67D HumanML3D RIC representation is denormalized with the same training `Mean.npy` and `Std.npy` used by the saved validation loader. Canonical `recover_from_ric` reconstructs 22 world-space joints in metres. The sampling rate is 20 frames/second. Joint indices follow the repository's HumanML3D ordering; feet are ankle/toe joints `[7, 8, 10, 11]`, root/pelvis is joint `0`.

For each valid transition, horizontal vectors use world `(x,z)` coordinates:

- `v_root[t] = 20 * (root[t+1] - root[t])`.
- `q_j[t] = joint_j[t] - root[t]` in world coordinates, including accumulated heading rotation.
- `v_rel,j[t] = 20 * (q_j[t+1] - q_j[t])`.
- `v_world,j[t] = 20 * (joint_j[t+1] - joint_j[t])`.

Thus `v_world,j = v_root + v_rel,j` up to floating-point error. Only transitions whose two frames are valid contribute. Component MSEs average over valid transitions, joints in that component, and the two horizontal axes; objective arms sum component MSEs with equal weight. This is a reconstruction objective against recorded velocities, not a zero-velocity regularizer.

## Objective definitions

A is the uncorrected decoded prediction. B is world-foot velocity MSE. C is root horizontal velocity MSE. D is root-relative world-oriented foot velocity MSE. E is C+D. F is C+D+B. G is C plus root-relative velocity MSE over all 21 non-root joints. H is C plus relative and world velocity MSE over all 21 non-root joints.

For the separate calibrated likelihood screen, calibration and held-out sources are disjoint clusters. B uses a pooled calibrated Gaussian for world-foot velocity residuals. E uses the calibrated covariance of the nonredundant vector `[root error, root-relative foot errors]`. F adds the world-foot residual through its deterministic linear map into that vector, adding its precision in latent observation coordinates and retaining the resulting Gaussian log-normalizer. It does not multiply three independent marginal likelihoods for linearly dependent residuals.

## Matched denoising inputs

The held-out archive supplies fixed normalized motions, lengths, captions and loader keys. Partial-mask and all-mask query patterns are fixed by motion. The same pattern is reused across timesteps, replications and objective arms. Each motion/replication has one fixed Gaussian epsilon sequence reused across mask conditions and timesteps. Timesteps are native 50-step DDPM indices `0, 4, 9, 24, 40`; timestep 49 is reported separately because epsilon-to-clean inversion is ill-conditioned there and is excluded from correction budgets.

The predicted clean latent for selected tokens uses the native epsilon equation from the repository schedule. Visible tokens in partial-mask contexts retain their reference latents. Decoding is done with the frozen pretrained AE.

## Latent correction budgets and analysis

For each physical objective, compute the exact gradient with respect to the selected predicted clean tokens. The correction is the normalized negative gradient with per-motion latent L2 budget equal to `[0.005, 0.01, 0.025, 0.05, 0.10]` times that motion's original selected-token latent reconstruction-error norm. Report zero correction as A. Save gradient norms, cosine alignment with the latent reconstruction residual, actual component metrics, and first-order predicted changes in component squared errors. Nonlinear-minus-linearized changes quantify local curvature; worsening after an improving initial direction exposes overshooting.

Source-cluster bootstrap resamples original motion identifiers, grouping caption-segment keys with their source motion. Calibrated likelihood parameters are fit only on calibration clusters and assessed on disjoint held-out clusters. Calibration does not use a HumanML3D test partition.

## P2 and P3

P2 compares native epsilon only and native plus B, E, or F using reversible actual AdamW updates from identical initial state. It includes separate calibration and held-out sources, matched parameter and incremental-physical displacement budgets, component gradients, attenuated scales, restoration checks and latent/output responses. It proceeds only after P1 passes.

P3 compares reversible A/B/E/F updates under MAR 1/18 and CFG 1/4.5, two matched seeds, and identical sampler randomness. It proceeds only after P2 generalizes. P1/P2 reconstruction responses alone are not evidence of native-generation improvement.
