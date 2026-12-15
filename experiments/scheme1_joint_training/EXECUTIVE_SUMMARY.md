# PhysMARD Scheme 1 joint-training screen

## Status at +1,000 updates

All four matched arms completed the initial +1,000-update budget on 2026-12-16. No training was restarted or interrupted. Read-only diagnostics compared raw and EMA weights at +0, +100, +300, and +1,000 on eight stratified validation motions. Native generation evaluated 640 motions across the same panel, two seeds, five contact plans, and all four arms with raw and EMA weights.

## Decision

**The +1,000 screen does not support extending J1, J2, or J3 to +5,000.** J3 showed a lower support-height error, but fixed sticking speed, near-ground speed, and penetration were worse on point estimates. Contact-plan directionality differed between raw and EMA weights and did not reliably beat J0. The eight-motion uncertainty intervals are broad, so this is an early negative screen rather than a definitive estimate of final performance. Preserve all checkpoints and optimizer states. No arm is selected as a physically improved model.

## Attention and posterior evidence

* Geometry cross-attention has two static keys per query and normalized entropy near 1.0. Its residual magnitude is about 0.0007 of incoming hidden-state RMS. Swapping geometry changes denoiser output by about 2e-6 RMS and decoded joints by only several 1e-5 m. Geometry attention parameters are frozen in the P0 trainable set.
* Contact attention is hard-masked to the current and neighboring four-frame tokens for both feet, exposing about 5.88 keys per query. Entropy normalized by accessible keys is about 0.91. Same-time mass is 0.340 versus a 0.343 uniform local baseline, so the learned weights are close to uniform within the allowed neighborhood. The hard mask itself guarantees locality.
* Shifting contact by one token changes denoising predictions by about 0.009–0.011 RMS, but decoded effects are diffuse across root, both feet, and upper body. This shows sensitivity without establishing correct, localized adherence.
* At +1,000, fixed-P3 contact sensitivity is similar in frozen-posterior and joint-posterior arms. The joint posterior moved on generated-reference probes, while the fixed-condition generator response did not materially improve. The probe cannot establish that the posterior learned better GT geometry or contacts.
* From updates 301–1,000, median physics/native generator gradient ratios were about 7.5% in J1 and 7.6% in J3. Median gradient cosines were about 0.013 in both. Joint posterior C/D gradients were much larger in raw norm, but were applied with lower learning rates. The training log reports generator and posterior groups, not attention-module-specific parameter gradients.

## Native generation snapshot

Under natural plans, J3 minus J0 fixed sticking speed was +0.106 m/s raw (95% source-motion bootstrap CI −0.036 to +0.301) and +0.207 m/s EMA (−0.046 to +0.484). J3 did reduce support-height error, but near-ground speed and penetration increased. CLIP alignment point estimates fell by about 0.05, and matching distance increased, with intervals that remain inconclusive. J3 raw slide-minus-stick response was positive, while its EMA response was negative. J3's paired response increment over J0 was unresolved raw and negative EMA.

These generations used the same fixed P3 condition archive for all arms to isolate the generator. The text-conditioned prior of the jointly trained posterior was not used in this comparison. No FID conclusion is made from this panel.

## Artifacts

Attention results, gradient summaries, and reproducible aggregation scripts are under `results/attention_diagnostics/`. Paired native-generation CSVs and source-motion bootstrap contrasts are under `results/generation_screen/`. Generated arrays and full training checkpoints remain on server storage under `/disk4/jaehoon/physmard_scheme1_joint_training_20261216/`, with hashes in the manifests.

The branch `research/scheme1-joint-training` has been pushed through commit `15b2e27` before the current results package. Current result files are ready for an incremental follow-up commit.
