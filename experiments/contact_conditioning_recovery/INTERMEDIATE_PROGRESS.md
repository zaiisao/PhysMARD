# Contact-conditioning recovery: intermediate progress

Date: 2026-12-15. This is an in-progress campaign report; training continues.

## Completed

- Reused the saved 960-motion generation archive to finish the missing semantic scoring. No motions were regenerated.
- Evaluated the EMA-backbone/raw-conditioner and raw-backbone/EMA-conditioner hybrids on the existing eight-motion, two-seed matched diagnostic. H2 (EMA backbone + raw contact conditioner) is the common initialization for both arms; it is more stable than the raw/raw model and shows modest directional responsiveness.
- Implemented aligned local contact attention and a zero-initialized ordered four-frame state residual. The geometry attention path is unchanged.
- Started matched arms L (correct P3 temporal paths) and S (independently circularly shifted paths). The two runs have identical batch hashes through update 1,000; the shuffled arm still draws the same random shift stream, which L discards.
- Both arms have completed update 1,000 and remain active toward update 3,000. Training uses GPUs 0 and 2. Held-out validation used GPUs 1 and 3 while preserving the existing processes on those devices.

## Held-out denoising utilization

The fixed-draw validation contains 32 source motions and compares correct, circularly shifted, and contact-disabled plans with the same target, noise, mask, and timestep. The high-noise/all-mask context samples t in 25–49; ordinary context uses partial masking and t in 0–49. Results are in `results/validation_utilization/`.

At update 1,000, high-noise/all-mask EMA correct-plan MSE is lower for L than S by 0.000601 (source-motion cluster 95% bootstrap CI [-0.001094, -0.000198]). The wrong-minus-correct advantage is 0.000548 larger for L than S, but its CI [-0.000073, 0.001257] includes zero. For L, wrong-minus-correct is 0.000791 (CI [-0.000037, 0.001722]); for S it is 0.000243 (CI [0.000029, 0.000501]). Raw weights show a similar pattern: L-S correct-plan MSE -0.000720 (CI [-0.001182, -0.000321]); utilization contrast +0.000506 (CI [-0.000090, 0.001165]).

At update 300, EMA utilization contrast is +0.000264 (CI [+0.000070,+0.000509]); the correct-plan MSE contrast is -0.000185 (CI [-0.000456,+0.000130]). At update 100, EMA contrasts were +0.000065 (CI [+0.000024,+0.000119]) and -0.000067 (CI [-0.000129,-0.000007]), respectively. The common initialization itself already has a positive wrong-minus-correct difference. Therefore the evidence to date supports a growing correct-training advantage in reconstruction, but does not yet establish robust contact utilization across conditions. Ordinary partial-mask results remain near zero.

The point estimates at update 1,000 are larger but less precise than at earlier milestones. Native generation screening is running now; training is not being stopped or retuned on this early result.

## Stage 0 generation reference

H2 (EMA backbone + raw contact conditioner) produced a slide-minus-stick speed difference of +0.0356 m/s (CI [+0.0149,+0.0577]) and airborne-minus-stick clearance of +0.0112 m (CI [+0.0066,+0.0165]) over the exploratory eight-motion panel. It retains much more stable absolute sticking speed, support height, travel, and text alignment than raw/raw. Both contrasts are below the campaign's provisional generation-control targets; this is a baseline candidate, not a success claim.

## Next

Complete the matched step-1,000 native generation screen, continue both arms through 2,000–3,000 updates if stable, repeat held-out utilization evaluation, and then decide whether a larger paired validation generation and/or the bounded utilization-aware continuation is justified. Physical-loss continuation is gated on credible contact utilization and directional generation control.
