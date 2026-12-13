# E3 Executive Summary

## Decision

**Arm B EMA (VLB + calibrated world-space velocity reconstruction NLL) is the provisional contact-independent temporal baseline.** It modestly improves native jitter, near-ground displacement, contact-motion speed, and B6-independent root–foot cancellation against VLB-only EMA. Root travel, swing speed, and pose amplitude do not show a resolved decrease, so movement suppression is not a supported explanation. This remains an exploratory result with two seeds and unresolved complete B6-free initializer ancestry.

## Findings

- At +10,000, B improves held-out velocity reconstruction at partial t=0, all-mask t=0, and all-mask t=24. It also improves root-relative acceleration reconstruction.
- C improves held-out acceleration at all three contexts, but its native-generation effects are weaker and inconsistent. C EMA worsens all-mask position RMSE.
- Reconstruction gains shrink during sampling. B EMA still has measurable native-generation benefits, but they are small.
- B raw has worse penetration and larger pose amplitude than A raw; select EMA only.
- Neither B nor C beats the original pretrained MARDM in the physical metrics evaluated here. The original uses noise prediction and E3 uses direct-z0, so that comparison is descriptive.
- E3 panel quality scores are broadly comparable across A/B/C; paired B EMA semantic differences from A EMA are unresolved. FID is exploratory at 256 motions.

## Key B EMA versus A EMA effects

Paired 95% source-cluster bootstrap CI:

- B6 fast episode jitter: −0.0116 cm RMS [−0.0188, −0.0044].
- B6 contact-motion speed: −0.213 cm/s [−0.377, −0.045].
- Geometric near-ground ≤10 mm episode displacement: −0.110 cm [−0.205, −0.017].
- B6-independent root–foot cancellation: +0.00598 [+0.00284, +0.00926].
- Root travel: +0.287 cm [−1.881, +2.676]. Swing speed: −0.488 cm/s [−2.199, +1.209]. Pose amplitude: −0.013 cm RMS [−0.061, +0.036].

## Final decision

Proceed with B EMA only as a **provisional clean temporal baseline**, keeping the original pretrained model as the physical reference. Do not describe E3 as solving sliding or physical coordination. See [the full report](E3_TEMPORAL_TRAINING_REPORT.md) and [final evaluation manifest](final_evaluation_manifest.json) for methods, all metrics, checkpoint hashes, paired records, and limitations.
