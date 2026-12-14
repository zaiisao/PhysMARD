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

At update 2,000, L EMA correct-plan MSE is 0.04635 versus S 0.04734; paired L-S difference is -0.000982 (CI [-0.001638,-0.000444]). L's contact-disabled-minus-correct difference is +0.001258 (CI [+0.000601,+0.002043]), while the analogous S interval includes zero. Wrong-minus-correct is +0.000834 for L (CI [-0.000259,+0.001940]) and +0.000317 for S (CI [+0.000045,+0.000640]); the L-S contrast remains uncertain at +0.000517 (CI [-0.000326,+0.001329]). Ordinary partial-mask utilization remains unresolved for both arms, and L does not outperform S on that context. The emerging benefit is therefore conditional on challenging high-noise/all-mask inputs, rather than a general improvement across contexts.

At update 3,000, high-noise/all-mask EMA L correct-plan MSE is 0.04591 and S is 0.04715; paired L-S is -0.001239 (CI [-0.002088,-0.000560]). L's shifted-minus-correct is +0.001081 (CI [+0.000137,+0.002147]) and contact-disabled-minus-correct is +0.001702 (CI [+0.000891,+0.002614]); S is +0.000279 and +0.000464, respectively. The L-S utilization difference is +0.000802 (CI [+0.000042,+0.001628]); raw-weight L-S correct-plan MSE is also lower by 0.001080 (CI [-0.001706,-0.000539]), while its utilization CI includes zero. Partial-mask ordinary-condition effects remain near zero. Correctly timed conditioning thus has a reproducible denoising benefit in the high-noise/all-mask condition versus the shuffled control, but generalization to ordinary MAR contexts remains weak.

The point estimates at update 1,000 are larger but less precise than at earlier milestones. Training is not being stopped or retuned on this early result.

## Native generation at update 1,000

The native `p_sample_loop` screen covers the same eight stratified cases and two seeds as the H2 hybrid reference, with natural/stick/slide/air plans. Results, generated physical arrays, and per-motion records are in `results/generation_01000/`. The generated archive contains both raw and differential-EMA outputs.

On EMA weights, the L-minus-S paired slide-minus-stick speed contrast is +0.0323 m/s (8-motion cluster CI [-0.0148,+0.0853], positive on 6/8 motions), below the provisional +0.05 target and unresolved. The L-minus-S airborne-minus-stick clearance contrast is +0.00650 m (CI [+0.00152,+0.01113], positive on 7/8), directionally consistent but below the +0.02 target. Raw weights have similar screening contrasts (+0.0382 m/s sliding, CI [+0.00957,+0.0752]; +0.0118 m airborne, CI [+0.00567,+0.0183]). These comparisons are exploratory because there are only eight source motions.

Absolute metrics remain a guardrail: L EMA's natural-plan fixed sticking speed is 0.627 m/s and mean absolute fixed support height is 0.0460 m; S EMA is 0.650 m/s and 0.0539 m. Relative to H2 initialization, L's fixed sticking speed changes by +0.0234 m/s (CI [-0.0084,+0.0598]), so improvement is not established; support height changes by -0.00636 m (CI [-0.0167,+0.00212]). L's root path increases by 0.170 m (CI [+0.00369,+0.360]) over the short panel, while pose RMS is essentially preserved. EMA CLIP alignment is 0.700 for L and 0.689 for S; L-H2 is +0.0165 (CI [-0.00032,+0.0337]), while matching distance worsens by +0.221 (CI [+0.0277,+0.434]). This mixed screen does not meet the contact-adherence gate and does not establish stable semantic or physical improvement.

At update 2,000, L EMA's slide-minus-stick speed contrast is +0.0537 m/s (8-motion CI [-0.0030,+0.1409], positive on 5/8); the L-minus-S paired contrast is +0.0537 (CI [-0.0030,+0.1409]) and unresolved. Air-minus-stick clearance for L is +0.0078 m (L-minus-S CI [-0.0005,+0.0183]), also below its target. L EMA's natural fixed sticking speed is 0.599 m/s and absolute contact height is 0.0452 m, compared with S at 0.654 m/s and 0.0539 m. Against the exact H2 initialization, L's sticking-speed change is -0.0046 m/s (CI [-0.0577,+0.0485]) and support-height change -0.0072 m (CI [-0.0212,+0.0046]); neither is resolved. L preserves pose and root travel on this panel; its CLIP difference from H2 is +0.0127 (CI [-0.0085,+0.0405]), while matching distance is worse by +0.307 (CI [-0.0463,+0.665]). The matched S arm is physically less favorable than H2 on sticking speed (+0.0508 m/s, CI [+0.0284,+0.0742]) and root travel (+0.185 m, CI [+0.0313,+0.374]). This supports a correct-timing advantage over the sham at the small panel, but it does not yet show broad physical adherence or consistent semantic preservation.

Both L and S completed the authorized 3,000 updates with finite losses. Their 3,000 per-batch hashes match at all 3,000 steps. The contact-module gradient-norm median is 0.00463 for L and 0.00336 for S; 99th percentiles are 0.0345 and 0.0255; maxima are 0.121 and 0.111. Cumulative parameter displacements and final AdamW moments are in `results/training_dynamics/`. The backbone stayed frozen. An expanded 32-motion generation comparison is running before any continuation decision.

## Stage 0 generation reference

H2 (EMA backbone + raw contact conditioner) produced a slide-minus-stick speed difference of +0.0356 m/s (CI [+0.0149,+0.0577]) and airborne-minus-stick clearance of +0.0112 m (CI [+0.0066,+0.0165]) over the exploratory eight-motion panel. It retains much more stable absolute sticking speed, support height, travel, and text alignment than raw/raw. Both contrasts are below the campaign's provisional generation-control targets; this is a baseline candidate, not a success claim.

## Next

Complete the matched step-1,000 native generation screen, continue both arms through 2,000–3,000 updates if stable, repeat held-out utilization evaluation, and then decide whether a larger paired validation generation and/or the bounded utilization-aware continuation is justified. Physical-loss continuation is gated on credible contact utilization and directional generation control.
