# E3 Contact-Independent Temporal Training — Final Evaluation

**Decision:** Arm B EMA (VLB + calibrated world-space velocity reconstruction NLL) is the strongest provisional contact-independent temporal baseline among the tested arms. Its final native-generation gains are small but paired and consistent across several temporal measures, with no measured reduction in pose amplitude, root travel, or swing speed. It does not surpass the original pretrained MARDM on the physical metrics evaluated here. Arm C improves held-out acceleration reconstruction but does not show a comparable native coordination benefit. This is an exploratory continuation: the initializer's complete historical B6-free ancestry could not be verified.

## Scope and provenance

This completes the authorized E3 evaluation at +10,000 updates. No further training was launched. Arms A/B/C share the same direct-z0 initializer, optimizer/scheduler state, data order, captions/crops, masks, diffusion noise, dropout streams, endpoint sampling, and training schedule; only the added likelihood differs. The common learning rate was 2e-6. The frozen AE was unchanged. All arms reached total iteration 111,000. Checkpoint hashes, paths, panel hashes, exact sampler settings, device allocation, likelihood units, and ancestry caveat are recorded in [final_evaluation_manifest.json](final_evaluation_manifest.json).

Velocity supervision used normalized Gaussian world-space first-difference residual likelihood, variance 6.498516929237361e-6 m²/frame². Acceleration supervision used normalized Gaussian second-difference residual likelihood after subtracting root position from non-root joints, variance 1.0124493196252296e-5 m²/frame⁴. Gaussian normalizers were retained; no FPS conversion was applied. Differencing used valid temporal masks. Both losses were applied at t=0 with the existing endpoint Monte Carlo weighting and sequence-summed normalization.

The reconstruction evaluation reuses the identical 16 held-out motions, 16 calibration motions, masks, noise, timesteps, and normalization used at +1,000/+3,000. Contexts are partial-mask t=0, all-mask t=0, and all-mask t=24. Native generation uses the identical 256-motion panel, MAR=18, DDPM50, CFG=1, temperature=1, and paired seeds 712046/712047 for all arms, the shared initializer, and original pretrained MARDM. Both raw and EMA weights were evaluated. The panel has 247 unique motion IDs; repeated/caption-derived and mirrored examples are retained and clustered for uncertainty estimates.

## Held-out reconstruction

At +10,000, B improves both derivative reconstruction measures over A. The effects appear in all three contexts and persist with EMA, though EMA effects are smaller. C improves root-relative acceleration in all contexts, while its position error is worse in the all-mask conditions under EMA. VLB changes are not interpreted as directly comparable objective totals; these are the same estimator and panel, and their paired differences are retained in the numerical archive.

| +10,000 contrast | Context | Velocity RMSE Δ (m/frame) | Root-relative acceleration RMSE Δ (m/frame²) | Position RMSE Δ (m) |
|---|---|---:|---:|---:|
| B−A raw | partial t=0 | −3.90e−4 [−7.86e−4, −0.93e−4] | −1.77e−4 [−3.48e−4, −0.55e−4] | −0.00747 [−0.01714, 0.00005] |
| B−A raw | all-mask t=0 | −5.37e−4 [−8.59e−4, −2.98e−4] | −2.36e−4 [−3.58e−4, −1.39e−4] | −0.01533 [−0.02421, −0.00807] |
| B−A raw | all-mask t=24 | −3.52e−5 [−7.92e−5, −0.53e−5] | −5.27e−5 [−14.56e−5, −0.35e−5] | +0.00021 [−0.00191, +0.00227] |
| B−A EMA | partial t=0 | −1.62e−4 [−3.38e−4, −0.35e−4] | −0.90e−4 [−1.90e−4, −0.26e−4] | −0.00372 [−0.00762, −0.00109] |
| B−A EMA | all-mask t=0 | −2.12e−4 [−3.58e−4, −1.06e−4] | −1.21e−4 [−1.93e−4, −0.68e−4] | −0.00599 [−0.00940, −0.00316] |
| B−A EMA | all-mask t=24 | −1.46e−5 [−2.76e−5, −0.53e−5] | −2.21e−5 [−5.76e−5, −0.27e−5] | −0.00050 [−0.00147, +0.00043] |
| C−A raw | partial t=0 | −0.47e−4 [−1.89e−4, +0.61e−4] | −1.35e−4 [−3.32e−4, −0.18e−4] | −0.00035 [−0.00140, +0.00058] |
| C−A raw | all-mask t=0 | −0.76e−4 [−1.97e−4, +0.49e−4] | −1.68e−4 [−3.12e−4, −0.69e−4] | −0.00054 [−0.00179, +0.00067] |
| C−A raw | all-mask t=24 | −0.19e−4 [−0.52e−4, +0.30e−4] | −0.43e−4 [−1.20e−4, −0.21e−4] | +0.00079 [−0.00076, +0.00221] |
| C−A EMA | partial t=0 | −0.28e−4 [−1.06e−4, +0.24e−4] | −0.82e−4 [−1.98e−4, −0.11e−4] | +0.00004 [−0.00029, +0.00033] |
| C−A EMA | all-mask t=0 | −0.33e−4 [−0.96e−4, +0.21e−4] | −1.08e−4 [−1.99e−4, −0.45e−4] | +0.00103 [+0.00009, +0.00230] |
| C−A EMA | all-mask t=24 | −0.06e−4 [−0.17e−4, +0.003e−4] | −0.21e−4 [−0.56e−4, −0.023e−4] | +0.00047 [+0.00004, +0.00093] |

Brackets are paired 95% source-motion cluster bootstrap intervals; negative is an improvement for error metrics. B's benefit is strongest at t=0 and is attenuated, but still detectable, at t=24. The trajectory through +0/+1k/+3k/+10k shows that derivative gains persist and generally increase through the final milestone; the complete raw/EMA, context, metric, and milestone records and the learning-curve plot are supplied in `reconstruction_final_all_milestones.json` and `reconstruction_learning_curves_all_milestones.png`. The archive also reports latent VLB, velocity/acceleration NLL, root translation/orientation features, low/high-frequency position errors, and root–foot cancellation for every condition.

## Native generation

### Primary paired physical contrasts

The table reports B−A for the final 256-motion, two-seed generation. Geometric threshold metrics are B6-independent; B6-derived episode metrics are a separate frozen auxiliary evaluator. Units and all 58 metrics are defined by the data files and evaluation scripts.

| Metric | B−A raw mean [95% CI] | B−A EMA mean [95% CI] | Interpretation |
|---|---:|---:|---|
| B6 fast episode jitter (cm RMS) | −0.0158 [−0.0268, −0.0050] | −0.0116 [−0.0188, −0.0044] | Lower in both weight sets |
| B6 contact-motion speed (cm/s) | +0.113 [−0.200, +0.414] | −0.213 [−0.377, −0.045] | EMA improvement only |
| B6 episode net displacement (cm) | −0.196 [−0.473, +0.084] | −0.287 [−0.460, −0.117] | EMA improvement |
| B6-independent root–foot cancellation efficiency | +0.00270 [−0.00352, +0.00881] | +0.00598 [+0.00284, +0.00926] | EMA improvement |
| Geometric near-ground episode displacement, ≤10 mm (cm) | −0.009 [−0.163, +0.139] | −0.110 [−0.205, −0.017] | EMA improvement |
| Geometric near-ground episode displacement, ≤40 mm (cm) | +0.144 [−0.188, +0.485] | −0.479 [−0.722, −0.248] | EMA improvement; threshold proxy, not proof of contact |
| Geometric penetration fraction | +0.00361 [+0.00264, +0.00464] | −0.000063 [−0.000514, +0.000401] | Raw worsens; EMA unchanged |
| Root speed (cm/s) | −0.048 [−0.663, +0.524] | −0.280 [−0.585, +0.007] | No resolved change |
| Root travel (cm) | −0.565 [−4.609, +3.502] | +0.287 [−1.881, +2.676] | No resolved change |
| Swing-foot speed (cm/s) | −0.304 [−3.713, +2.896] | −0.488 [−2.199, +1.209] | No resolved change |
| Root-relative pose amplitude (cm RMS) | +0.223 [+0.088, +0.378] | −0.013 [−0.061, +0.036] | Raw grows; EMA unchanged |
| High-frequency foot-position RMS (cm) | +0.014 [−0.011, +0.039] | −0.0088 [−0.0194, +0.0021] | EMA trend, interval crosses zero |

B EMA's paired improvements in jitter, near-ground excursion, contact-motion speed, and root–foot cancellation are not accompanied by a resolved loss of root travel, swing speed, or pose amplitude. Thus movement suppression is not supported as the explanation for its observed gains. Raw B has a clear penetration increase and increased pose amplitude, so EMA is the preferable checkpoint for this provisional choice. The B6 independent statistics support a modest improvement in temporal coordination, not a broad physical solution.

For C, raw jitter is lower than A, but geometric penetration is higher and root–foot cancellation is unchanged. C EMA jitter and cancellation differences are unresolved; its B6 contact speed is lower, while the independent geometric acceleration RMS improves. This is insufficient evidence for a robust native physical benefit. Raw/EMA and all other physical, semantic, and duration-stratified comparisons are in the paired results archive.

Duration strata do not reveal a uniform effect: B EMA jitter decreases in the medium stratum, while short-motion estimates have only 15 independent clusters. For longer clips, the ≤10 mm displacement metric decreases modestly. These are secondary stratified analyses and should not be promoted over the pooled paired analysis.

### Motion quality and semantics

Panel-level scores below average the two matched seeds; FID is separately reported per seed in the numerical results. Metrics across recorded/AE references and generated motions use the existing HumanML3D evaluation machinery.

| Condition | Weight | FID (mean of 2 seed estimates) | R-precision top-1 | Matching distance | CLIP alignment | Diversity |
|---|---|---:|---:|---:|---:|---:|
| Shared initializer | raw | 1.565 | 0.633 | 3.943 | 0.562 | 10.284 |
| A | raw | 1.685 | 0.627 | 3.966 | 0.560 | 10.208 |
| B | raw | 1.508 | 0.646 | 3.849 | 0.570 | 10.282 |
| C | raw | 1.521 | 0.633 | 3.896 | 0.563 | 10.185 |
| Shared initializer | EMA | 1.763 | 0.633 | 3.943 | 0.560 | 10.217 |
| A | EMA | 1.629 | 0.639 | 3.929 | 0.562 | 10.238 |
| B | EMA | 1.623 | 0.633 | 3.931 | 0.564 | 10.285 |
| C | EMA | 1.603 | 0.643 | 3.914 | 0.565 | 10.277 |
| Original pretrained MARDM | raw | 2.381 | 0.621 | 4.037 | 0.552 | 9.787 |
| Original pretrained MARDM | EMA | 2.735 | 0.607 | 4.058 | 0.552 | 9.729 |

B EMA versus A EMA has no resolved paired semantic degradation: R-precision top-1 −0.0013 [−0.0206, +0.0180], matching distance −0.0132 [−0.0789, +0.0490], CLIP +0.00277 [−0.00081, +0.00677]. At this panel size, FID is an exploratory point estimate; the two per-seed values and recorded/AE reference scores are preserved without fabricated motion-level confidence intervals. On this panel, B and C quality scores are broadly comparable to A and better than the original pretrained reference, but the physical comparison to original pretrained MARDM is unfavorable for E3: B EMA has +0.0242 cm fast jitter [0.0075, 0.0410], +1.478 cm/s B6 contact speed [0.828, 2.145], and +0.00826 penetration fraction [0.00513, 0.01166]. The original checkpoint uses noise prediction while E3 is direct-z0, so this is descriptive rather than a matched parameterization comparison. E3 cannot be said to surpass it in physical coherence.

## Explicit answers

1. **Velocity reconstruction:** Yes. B improves held-out velocity RMSE at all contexts after +10k; B also improves acceleration RMSE indirectly. Improvements persist with EMA and are attenuated at t=24.
2. **Acceleration reconstruction:** Yes. C improves held-out root-relative acceleration RMSE at all contexts. It does not consistently improve velocity; EMA position RMSE is worse in the all-mask contexts.
3. **Velocity's cross-derivative effect:** B also improves acceleration reconstruction, indicating the velocity objective's effect is not confined to the supervised derivative.
4. **Transfer to generation:** Partially. B EMA shows modest improvements in jitter, near-ground displacement, frozen B6 contact speed, and B6-independent root–foot cancellation. C's transfer is weak and metric-dependent.
5. **Physical gain without movement suppression:** B EMA shows no statistically resolved reduction in root travel, swing speed, or pose amplitude, alongside improved coordination proxies. This argues against simple movement suppression. Raw B has a penetration/amplitude regression and is not selected.
6. **Compared with original pretrained:** No. The original reference is better on several evaluated physical measures, and the architecture parameterization differs.
7. **Sampling attenuation:** Yes. Reconstruction derivative gains are much larger at t=0 than at t=24; native effects are smaller still. Some B EMA effects remain measurable in the final samples.
8. **Baseline decision:** Use B EMA as a provisional contact-independent temporal baseline for subsequent controlled work, not as a validated solution. This selection is based on its modest paired native coordination gains and lack of observed movement suppression. Keep the original pretrained checkpoint as the stronger physical reference; retain C as evidence that acceleration reconstruction alone has limited generation transfer. The initializer's unresolved historical B6 ancestry must remain explicit.

## Statistical method, artifacts, and limitations

Native contrasts pair motion and seed first, then bootstrap source-motion clusters 10,000 times, grouping mirrored IDs and repeated/caption-derived clips. Most comparisons include 194 source clusters and 494 paired motion-seed records; metrics with missing swing segments have fewer records (roughly 162–165 clusters). Reconstruction contrasts use the same paired cluster procedure across 16 held-out motions (15 source clusters after grouping). CIs describe this panel and these two seeds, not broad population guarantees. FID/diversity are panel-level outputs; no motion-level CI is asserted.

The old Phase-7 evaluator's terminal pair-summary code expected historical checkpoint tags and raised a `KeyError` after all current generation arrays had already been saved. We corrected the tag guard, then computed the final B6, geometry, semantic, and paired records from the exact saved generation arrays. No generation was repeated for postprocessing. All 22 generation/reference arrays passed alignment checks for motion IDs, captions, lengths, order, and `[256,196,67]` feature shape. VLLM processes remained running; no unrelated process was stopped or restarted.

See [E3_EXECUTIVE_SUMMARY.md](E3_EXECUTIVE_SUMMARY.md), [final_evaluation_manifest.json](final_evaluation_manifest.json), [reconstruction_final_all_milestones.json](reconstruction_final_all_milestones.json), the compressed native numerical archives listed in the manifest, [visualizations](visualizations), and the extraction/scoring/summary scripts under `experiments/from_scratch/scripts/`. Generated full-motion tensors and checkpoints remain on server storage and are not included in Git.
