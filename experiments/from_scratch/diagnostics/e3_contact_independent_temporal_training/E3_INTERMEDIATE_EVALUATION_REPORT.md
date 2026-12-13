# E3 Intermediate Evaluation

**Status:** intermediate evaluation at +1,000 and +3,000 updates. All three authorized arms subsequently completed +10,000 updates. This report does not alter training or claim final 256-motion evaluation.

## Executive readout

The derivative objectives are learning their intended held-out reconstruction targets at +3,000, including across partial t=0, all-mask t=0, and all-mask t=24. Arm B (velocity NLL) also reduces acceleration reconstruction error on the small held-out panel; Arm C (root-relative acceleration NLL) reduces acceleration error, while its velocity effect is unclear. These reconstruction differences do not yet establish better native generation.

On the 64-motion native screen at +3,000, raw B has a small paired reduction in the evaluated fast-jitter metric (−0.0177 cm, 95% source-cluster CI [−0.0353, −0.0007]) and frozen-B6 contact-motion speed (−0.567 cm/s, [−0.993, −0.161]). The B6-independent geometry simultaneously shows lower mean joint speed and more frames below the geometric floor (penetration fraction +0.00205, [0.00094, 0.00352]); root travel trends down. This could reflect movement suppression and is not a demonstrated coordination gain. B's EMA has no resolved jitter benefit. C has no resolved fast-jitter benefit in raw or EMA; its EMA contact-motion speed is modestly lower, without a corresponding resolved improvement in geometric episode displacement or jitter. With only two matched seeds and a 64-motion screen, these are preliminary signals.

**Decision:** reconstruction learning is supported; improved final-motion temporal coordination is not established. Continue the already authorized matched training schedule. Do not select either derivative objective for a production baseline based on this screen.

## Training and provenance

The three arms A (VLB), B (VLB + world-space velocity NLL), and C (VLB + root-relative acceleration NLL) completed the authorized +10,000 continuation. Training ran on NVIDIA RTX A6000 devices. All three used the same initializer, raw and EMA states, inherited compatible AdamW/scheduler state, conservative 2e-6 learning rate, batch/order and stochastic streams. The sample-stream and stochastic-stream SHA-256 traces match exactly across arms for all 10,000 updates. No nonfinite training event was reported.

This is an **exploratory continuation with unresolved ancestry**. The shared mature direct-z0 initializer is the B-directory checkpoint at 101,000 updates (`/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar`, SHA-256 `9eb626d…7419`). Its complete historical B6-free lineage could not be verified. It is not labeled a certified contact-independent checkpoint.

The additions were applied at t=0 using the calibrated normalized Gaussian likelihoods and the established endpoint Monte Carlo weighting/sequence-summed normalization: velocity variance `6.498516929237361e-6 m²/frame²`; root-relative acceleration variance `1.0124493196252296e-5 m²/frame⁴`. Gaussian normalization terms were retained; derivatives use frame units without FPS conversion. The AE remained frozen. The total scalar losses differ in normalization and must not be compared as though they were on one scale.

Training logs, milestone summaries, configurations and full 10k sample/stochastic stream hash traces are in [`intermediate/server_training_snapshot`](intermediate/server_training_snapshot/). The training summary and learning curve are in [`intermediate/training`](intermediate/training/). Checkpoints and generated motion tensors remain on server storage and are not included in Git.

At +10,000, gradient-norm means / p95 were A 2.86 / 4.67, B 37.10 / 144.37, and C 5.66 / 12.45. Yet raw parameter displacements from initialization were A 0.00678, B 0.00588, C 0.00700; EMA displacements were 0.02016, 0.01975, 0.02010. Thus B's larger raw gradients did not produce a larger cumulative parameter displacement under inherited AdamW conditioning. Raw-to-EMA distances were similar (0.0123–0.0131). This is consistent with the E2 warning not to infer update size from gradient norms alone. Per-milestone optimizer moments and displacements are preserved in the training summary JSON.

## Held-out paired reconstruction

The same 16 held-out motions, masks, noise and contexts were evaluated at partial-mask t=0, all-mask t=0, and all-mask t=24 for initializer and A/B/C at +1,000 and +3,000, raw and EMA. Metrics include latent VLB estimator, position/velocity/acceleration RMSE and normalized NLL, root translation/orientation-related errors, low/high-frequency position error, and root-foot cancellation. Paired bootstrap resamples 15 source clusters (mirrored motion variants grouped); the exact per-motion records, checkpoint hashes and all contrasts are in [`reconstruction_u001000_u003000.json`](reconstruction_u001000_u003000.json) and [`reconstruction_paired_u001000_u003000.json`](reconstruction_paired_u001000_u003000.json).

At +3,000 EMA:

| Contrast and metric | Partial t=0 | All-mask t=0 | All-mask t=24 |
|---|---:|---:|---:|
| B−A velocity RMSE (m/frame) | −4.18e−5 [−9.28e−5, −2.94e−6] | −5.51e−5 [−9.60e−5, −2.27e−5] | −2.14e−6 [−4.18e−6, −0.05e−6] |
| B−A root-relative acceleration RMSE (m/frame²) | −2.38e−5 [−5.16e−5, −5.43e−6] | −3.29e−5 [−5.48e−5, −1.65e−5] | −2.93e−6 [−7.03e−6, −0.47e−6] |
| C−A root-relative acceleration RMSE (m/frame²) | −2.43e−5 [−6.01e−5, −1.73e−6] | −3.51e−5 [−6.47e−5, −1.26e−5] | −5.86e−6 [−1.43e−5, −1.07e−6] |

Negative values favor the derivative reconstruction metric. In this same evaluation, C−A position RMSE is worse under all-mask t=0 (+6.57e−4 m [1.61e−4, 1.33e−3]) and t=24 (+2.61e−4 m [9.32e−5, 4.41e−4]); the partial-mask interval crosses zero. B's position RMSE is lower for partial and all-mask t=0, with no clear t=24 difference. C's velocity-RMSE contrast is generally unresolved. These are small effects from 16 motions; VLB and all other metric details are in the machine-readable results. No broad latent-reconstruction collapse is established, but the panel is too small to rule out tradeoffs.

## Native generation screen

The native screen uses the established 64-motion development panel, MAR=18, DDPM50, CFG=1, temperature=1, and paired seeds 712046/712047. Captions, lengths, sampler settings and per-seed stochastic initialization were matched across checkpoints. The initializer and A/B/C +1,000 and +3,000 checkpoints were evaluated with raw and EMA weights. Existing saved generations were rescored; no new training or sampler variant was introduced. Paired contrasts pair exact motion IDs, group mirrored HumanML3D IDs into source clusters, and bootstrap 61 clusters while retaining both seeds. Full per-seed summaries and per-motion metrics are in [`native64_u01000_seeds712046_712047.json`](intermediate/native64_u01000_seeds712046_712047.json), [`native64_u03000_seeds712046_712047.json`](intermediate/native64_u03000_seeds712046_712047.json), and [`quality_per_motion.json`](intermediate/quality_per_motion.json).

The interrupted +300 evaluation was not relaunched. Only already saved +300 outputs were reused for the available geometric summaries; the partial record is [`u00300_geometric_reuse.json`](intermediate/u00300_geometric_reuse.json). It has no complete paired native/B6 evaluation and lacks C EMA, so it is not used for conclusions. Original pretrained generations and recorded/frozen-AE references were reused where their stored evaluation conditions matched; reference provenance is in [`native_reference_conditions.json`](intermediate/native_reference_conditions.json) and [`original_pretrained_reference_geometry.json`](intermediate/original_pretrained_reference_geometry.json).

At +3,000 raw, B−A fast jitter is −0.0177 cm [−0.0353, −0.0007]; B−A frozen-B6 contact-motion speed is −0.567 cm/s [−0.993, −0.161]. But geometric penetration fraction increases +0.00205 [0.00094, 0.00352], mean joint speed falls −0.0121 m/s [−0.0262, −0.00046], and root travel trends lower (−5.45 cm [−15.97, 3.97]). Root-foot cancellation does not show a resolved gain (+0.0073 [−0.0036, 0.0183]). Therefore the lower fast-jitter/contact-speed readings could be caused by less motion and/or changed inferred B6 state; they do not establish improved physical coordination.

At +3,000 raw, C−A fast jitter is −0.0084 cm [−0.0213, 0.0042], and near-ground episode displacement is +0.386 cm [−0.173, 1.083], both unresolved. Root speed rises +0.650 cm/s [0.249, 1.069], while swing-foot speed rises about 2.99 cm/s [0.408, 5.986]; this is not evidence of jitter reduction. EMA smooths the distinctions: B−A fast jitter is +0.00528 cm [−0.00443, 0.01569], while C−A is −0.00165 cm [−0.00823, 0.00514]. B EMA has lower CLIP alignment by 0.00312 [−0.00628, −0.00058]; other semantic intervals are broad. This does not show a stable semantic-quality gain or loss.

FID and embedding metrics (R-precision, matching distance, CLIP, diversity) are finite-panel descriptive estimates on 64 generated motions, not reliable standalone evidence. Both raw and EMA results, per-seed values and paired semantic contrasts are reported in the JSON; no stable quality difference is apparent. The corrected saved-array scorer computes FID against recorded-motion embeddings, not text embeddings. The exact original-pretrained CFG=1 generations were reused as the reference; recorded human and frozen-AE geometry references are also supplied. These reference summaries came from existing evaluation artifacts and should be treated descriptively where their scoring pipeline differs from the current per-motion pipeline.

B6 is an auxiliary frozen evaluator only. Generated-motion geometric metrics are independently computed without B6 state, contact labels, or framewise recorded labels; near-ground thresholds are geometric proxies, not proof of load-bearing contact. Geometric and frozen-B6 outputs are separated in the result artifacts. Duration-stratified and threshold-specific measurements, including sparse strata, are preserved there; sparse bins should not be overinterpreted.

## Milestone and interpretation

At +1,000 native contrasts are mostly unresolved. At +3,000, B shows the clearest raw fast-jitter change but also evidence consistent with movement suppression and a worse any-penetration geometric fraction. Its EMA does not retain the jitter result. C's reconstruction acceleration benefit has not translated into a resolved native jitter or episode-drift improvement. Neither objective demonstrates reduced sustained drift plus preserved movement and better root-foot coordination. This is an early screen, not a final 256-motion comparison; no arm was stopped or retuned because of these findings.

## Reproducibility and files

All paired contrasts are calculated from per-motion records; reported means and confidence intervals are not copied from aggregate baselines. Paired source-motion cluster bootstrap intervals preserve the paired seeds and group mirrored IDs. Reconstruction uses the 16-motion held-out panel; native screening uses 64 motions and two seeds. The exact panels, scoring conditions, checkpoint hashes, units and normalization metadata are recorded in the JSON artifacts and source snapshots.

Plots: [`intermediate/reconstruction_learning_curves.png`](intermediate/reconstruction_learning_curves.png), [`intermediate/native_generation_learning_curves.png`](intermediate/native_generation_learning_curves.png), and [`intermediate/training/learning_curves.png`](intermediate/training/learning_curves.png).

Evaluation/postprocessing scripts are in `experiments/from_scratch/scripts/`: `summarize_e3_reconstruction.py`, `plot_e3_reconstruction.py`, `run_e3_native64.py`, `summarize_e3_native64.py`, `eval_e3_geometric.py`, `score_e3_native64_saved_quality.py`, `extract_e3_existing_references.py`, and `plot_e3_native64_learning.py`. The machine-readable protocol is [`intermediate/evaluation_manifest.json`](intermediate/evaluation_manifest.json). Large checkpoints and generated tensors remain at the server paths recorded in the manifests; they are not committed.
