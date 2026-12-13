# ACMDM Foundation Evaluation — Interim Evidence Report

**Status:** inference-only evaluation in progress. No model weights were trained or fine-tuned. The official ACMDM-S standard HumanML3D test evaluator is running its pinned 20-repeat protocol; its final mean and confidence interval will be appended after completion. The reproducible 128-motion paired screen, paired AE reconstruction, frozen decoder gradient probes, and preliminary physical-evaluator results are already saved under `results/`.

## Executive summary

The current evidence supports **Option C: maintain both MARDM and ACMDM** while designing a controlled representation ablation. ACMDM-S is a promising alternative, but these pretrained systems differ in architecture, AE, training objective, normalization and sampling procedure, so the screen cannot establish that absolute coordinates caused the observed differences.

On a strictly paired 128-sequence AE reconstruction panel, ACMDM’s causal AE has substantially lower world-joint position RMSE (4.45 mm vs 11.89 mm for MARDM AE; paired difference −7.44 mm, source-motion cluster bootstrap 95% CI [−9.01, −6.11] mm; ACMDM wins 89.8% of sequences). It also has lower root position error, lower root-relative limb position error, lower bone-length error, and lower foot-joint penetration fraction. The temporal derivatives are worse: all-joint velocity RMSE is 0.0911 vs 0.0299 m/s (paired difference +0.0612, 95% CI [+0.0512,+0.0713]); acceleration RMSE is 2.44 vs 0.869 m/s² (difference +1.57, CI [+1.32,+1.84]); preprocessing-contact-foot velocity RMSE is 0.0757 vs 0.0301 m/s (difference +0.0456, CI [+0.0379,+0.0527]). This is evidence that low position reconstruction error does not imply good contact-temporal reconstruction.

In generated motion, ACMDM-S at CFG=1 has markedly shorter root net travel than pretrained MARDM (paired difference −24.2 cm, 95% CI [−40.9,−7.6]), more acceleration (+0.76 m/s²), more high-frequency joint residual (+0.108 cm), and more foot-joint penetration events (+2.06 percentage points). At CFG=3, its root net travel is statistically unresolved from MARDM (−1.9 cm, CI [−21.0,+18.3]) and its pose amplitude is larger (+6.51 cm), while acceleration (+1.82 m/s²), high-frequency residual (+0.300 cm), bone variation (+0.661 cm), and penetration frequency (+2.82 points) are worse. Root–foot cancellation efficiency is slightly better at CFG=1 (+0.038, CI [+0.002,+0.077]) but unresolved at CFG=3. The low-CFG travel reduction is not sufficient evidence of better physical coordination; it may reflect under-travel.

Using the existing HumanML3D evaluators on this small screen, ACMDM-S CFG=3 has better text-motion matching, R-Precision@3 and MotionCLIP cosine than MARDM and E3 B/C EMA. FID is a 128-reference/256-output screening statistic and is not a standard HumanML3D benchmark result. CFG from 1 to 3 improves matched-caption metrics but also raises joint acceleration, high-frequency residual, root speed and bone variation. Alignment and physical quality therefore trade off under guidance.

The evidence does **not** justify replacing MARDM now, nor does it show that ACMDM resolves physical-gradient propagation. Its temporal AE output has derivative errors despite good position fit. Frozen decoder gradients confirm that physical objectives are differentiable through both representations, but the 9-motion probes do not establish comparative conditioning over a population or at diffusion noise levels.

## Model and coordinate facts verified

- Official source: [ACMDM repository](https://github.com/neu-3dvi/ACMDM), pinned commit `597906347438be894a592e0c4a8ed9dea5c9c96b`, MIT.
- Paper: [Absolute Coordinates Motion Diffusion Model](https://arxiv.org/abs/2505.19377).
- The reused original MARDM reference is the official PhysMARD asset `MARDM-DDPM-XL`, checkpoint SHA256 `142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526`. It predicts DDPM noise with the cosine schedule and 50 inner sampling steps. Its text-conditioned masked-latent transformer uses width 1024, one layer and 16 heads; the diffusion MLP uses width 1792 and 16 residual blocks. Its frozen 67D AE has 512 channels, three convolutional levels and temporal compression 4.
- Evaluated released model: ACMDM-Flow-S-PatchSize22, linear-path flow matching with velocity prediction and official Dopri5 ODE sampler; CFG uses `u + s(c-u)`, so `s=1` is conditional. It is **not** a DDPM model.
- ACMDM-S uses a causal 2D joint-level convolutional AE (input 3 XYZ channels, width 512, depth 3, 4 latent channels, temporal compression 4) and a 512-wide, 8-layer, 8-head transformer. The evaluated generator therefore decodes latent representations; it is not pretrained direct XYZ generation.
- HumanML3D physical coordinates are XYZ metres, Y-up, 20 frames/s. Canonical recovery places the floor approximately at `y=0`. The 67D RIC representation has root-relative joints plus integrated root translation/heading; ACMDM starts from absolute joint coordinates in the original HumanMLD axis convention.
- Official HumanML3D preprocessing scales the source skeleton to the target 22-joint offsets, shifts the minimum Y to the floor, subtracts the initial root XZ translation, then rotates the initial facing direction to +Z. No additional per-frame or model-specific alignment is applied to generated screening motions.
- The 67D RIC feature order is 1 root yaw angular increment, 2 root-local planar X/Z translation increments, 1 root height, then 63 root-relative XYZ coordinates for joints 1–21 in the order below. The root joint is recovered by integrating heading and horizontal translation; the four HumanML3D foot-contact flags are not part of this 67D vector (they are appended in the 263D preprocessing feature file). The differentiable inverse is `utils.motion_process.recover_from_ric`.
- The 22-joint order used by both paths is root/pelvis (0), left hip (1), right hip (2), spine (3), left knee (4), right knee (5), spine (6), left ankle (7), right ankle (8), spine (9), left foot (10), right foot (11), neck (12), left collar (13), right collar (14), head (15), left shoulder (16), right shoulder (17), left elbow (18), right elbow (19), left wrist (20), right wrist (21). The official kinematic chains are `[0,2,5,8,11]`, `[0,1,4,7,10]`, `[0,3,6,9,12,15]`, `[9,14,17,19,21]`, and `[9,13,16,18,20]`.
- ACMDM input coordinates use the official absolute XYZ mean/std arrays (`utils/22x3_mean_std/t2m/22x3_mean.npy` and `_std.npy`), each shape `[3]` and shared across joints. The causal AE uses four latent channels with official post-mean/std arrays of shape `[4]` before the flow transformer. Evaluation features use HumanML3D train Mean/Std (shape `[67]`) for the 67D representation; reconstruction inversion uses the repository's separate evaluation Mean/Std (shape `[67]`). Hashes, shapes and dtypes for all these arrays are recorded in `manifests/upstream_and_checkpoint_provenance.json`; these normalization sets are not interchanged.
- Ground-truth feature panel versus repository HumanML3D feature files: mean RMSE `3.49e-9`, max `1.42e-8`. Differentiable MARDM RIC recovery versus original XYZ after one per-clip yaw and horizontal translation alignment: mean `3.23e-8 m`; no vertical alignment was used. Details and per-motion results: `results/representation_verification.json`.
- The 128 panel is the ordered prefix of the existing 256-motion development panel, retaining captions, motion keys, source IDs, requested lengths and crop offsets. Caption segment starts are added to crop offsets before reading original HumanML3D files.
- ACMDM XL and pretrained raw-coordinate checkpoint weights were not located in the authors' linked checkpoint collection. They are not represented as evaluated official models.

Full hashes, environment package versions and checkpoint update/epoch provenance: `manifests/upstream_and_checkpoint_provenance.json`. Checkpoint archives and generated arrays remain on server storage, outside Git.

## Experiment A — representation and coordinate verification

The exact comparison table, per-motion effective crop, transforms and errors are in `results/representation_verification.json`. Raw ACMDM coordinates and MARDM canonical recovered coordinates have different global orientation/origin conventions. The reconstruction comparison estimates one horizontal yaw and XZ translation from the aligned ground-truth sequence; Y is untouched. This is only a coordinate alignment, not framewise fitting or smoothing.

Representation-level caveat: RIC explicitly integrates root displacement and heading to recover world joints. ACMDM predicts joint coordinates, avoiding that explicit root-integration path, but its learned causal AE remains temporally compressed and can introduce temporal coupling and derivative errors. This pretrained model comparison also changes the generator, AE and objective, so it cannot isolate representation causality.

## Experiment B — paired pretrained generation screen

Panel: 128 prompts and durations; generated seeds `712046` and `712047`, paired across ACMDM CFG values and existing MARDM/E3 references where their panel and sampler settings matched. ACMDM uses EMA weights, temperature 1.0 and CFG 1, 2, 3 and 4.5. The original MARDM geometry and text-metric reference is its raw-weight output at CFG 1; E3 B/C comparators use +10,000 EMA outputs. Identical integer seeds do not create bitwise-matched stochastic trajectories across the distinct flow and DDPM samplers; pairing is by source prompt/motion, duration and seed label. Generated XYZ arrays and manifests are stored at the paths listed in the provenance/evaluation manifests under ignored `artifacts/generated/`.

The metrics in `results/screening_geometric_metrics.json` use per-motion summaries and source-ID cluster bootstrap CIs. B6-independent measures include root travel/speed, pose amplitude, root-relative and world foot velocity energy/cancellation, joint acceleration, a five-frame residual high-frequency proxy, endpoint low-frequency residual proxy, joint-centre penetration, 50 mm near-ground joint-centre proxy, and bone-length variation. These are geometric diagnostics, not force or contact truth. In particular, near-ground proximity is not a contact label, foot joint centres are not sole surfaces, and the residual bands are not a validated clinical jitter measure.

Text metrics: `results/text_motion_metrics_screen.json`. The existing HumanML3D text-motion and MotionCLIP evaluator checkpoints were used, with train Mean/Std normalization. ACMDM world XYZ was converted through the official HumanML3D `back_process` to the 67D evaluator representation. Two-seed multimodality has only two outputs per prompt. FID uses only the 128 panel reference embeddings and is explicitly exploratory.

Summary (128 reference panel, 256 generated samples per two-seed condition):

| Condition | FID screen | R@1 | R@3 | Matching distance | MotionCLIP cosine | Diversity | 2-seed multimodality |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACMDM-S CFG 1 | 0.344 | 0.086 | 0.195 | 3.592 | 0.596 | 8.64 | 3.27 |
| ACMDM-S CFG 2 | 0.324 | 0.113 | 0.262 | 2.992 | 0.656 | 8.80 | 2.39 |
| ACMDM-S CFG 3 | 0.389 | 0.109 | 0.285 | 2.886 | 0.670 | 8.75 | 2.03 |
| ACMDM-S CFG 4.5 | 0.521 | 0.117 | 0.293 | 2.919 | 0.673 | 8.90 | 1.82 |
| MARDM original (raw, CFG 1) | 4.213 | 0.078 | 0.211 | 4.098 | 0.560 | 10.53 | 4.16 |
| E3 velocity EMA | 3.822 | 0.078 | 0.215 | 4.135 | 0.567 | 10.77 | 4.18 |
| E3 acceleration EMA | 3.917 | 0.094 | 0.207 | 4.127 | 0.568 | 10.79 | 4.21 |

Weight provenance matters: the screen uses ACMDM EMA outputs but the reused original MARDM **raw** outputs at CFG 1. Treat those cross-model screen deltas as descriptive. The official standard test evaluation running below uses EMA weights for both systems and their native CFG settings.

Paired source-cluster contrasts are in the JSON. For example CFG3 vs original MARDM matching-distance delta is −1.212 (95% CI [−1.565,−0.834]), R@3 +0.137 [0.071,0.205], MotionCLIP cosine +0.110 [0.079,0.143]. CFG3 vs E3 acceleration EMA matching-distance delta is −1.241 [−1.586,−0.915], R@3 +0.148 [0.063,0.236], cosine +0.102 [0.074,0.132]. These show stronger evaluator alignment on this panel, not broad semantic superiority.

For CFG1 vs original MARDM, root net travel is lower by 24.2 cm, while pose amplitude difference is unresolved; acceleration, high-frequency residual, joint-centre penetration frequency and temporal bone variation are higher. For CFG3 vs original MARDM, root travel is unresolved, but high-frequency residual is higher by 0.300 cm [0.240,0.363], joint acceleration by 1.825 m/s² [1.478,2.197], and pose amplitude by 6.51 cm [3.02,10.28]. This indicates that reduced travel at CFG1 should not be described as a physical improvement, and increased movement at CFG3 does not improve these temporal proxies.

### Frozen B6 auxiliary evaluation

`results/b6_auxiliary_metrics.json` and `results/b6_auxiliary_paired_contrasts.json` use the frozen structured seven-state contact VAE as an **auxiliary evaluator only**. It reports state posterior coverage and speed over posterior mean support geometry; it is not ground-truth contact. Pairwise sticking transition probabilities are approximated by products of adjacent frame marginals because exact chain edge marginals are not exposed by the inference wrapper. Corrected ACMDM CFG1 posterior sticking coverage averages approximately 0.47/0.46 for the two seeds, with posterior-weighted support speed 0.034/0.037 m/s; CFG3 coverage is lower and support speed higher. The metric tends to register lower motion as more sticking, reinforcing the need to read it alongside travel and independent geometry. No B6-conditioned model correction or training was performed.

## Experiment C — frozen autoencoder reconstruction

Strictly paired source sequences, 128 clips, exact caption-derived crop and a single clip-level heading/translation alignment for ACMDM. Contact masks are the original HumanML3D preprocessing binary flags (columns 259:263 of the 263D vector, remapped to joints `[7,10,8,11]`), not B6 estimates. Means and source-motion bootstrap intervals are in `results/reconstruction_comparison.json`.

The position/derivative split is substantial: ACMDM AE lowers position errors but raises velocity and acceleration errors. The sticking-foot velocity comparison is based on GT preprocessing labels and includes the transition mask if either adjacent frame is labeled. It does not imply physically measured planted contacts. Error decomposition also shows lower ACMDM root and root-relative limb position errors, but much higher derivative errors. A retrospective root-relative decomposition does not establish that the original latent parameterization alone caused the difference.

The root/limb error decomposition also shows substantial error cancellation in both systems. Define `e_root` as the per-frame root error, `e_rel` as the root-relative non-root limb error, and `e_world = e_root + e_rel`; the reported cancellation efficiency is `1 - ||e_world||²/(||e_root||² + ||e_rel||²)` with root error broadcast over the 21 non-root joints. Mean per-motion efficiency is 0.817 for MARDM AE and 0.280 for ACMDM AE; paired difference ACMDM−MARDM is −0.537 (source-motion bootstrap 95% CI [−0.571,−0.501]). The mean cosine between root and root-relative limb error vectors is −0.829 for MARDM and −0.343 for ACMDM (paired difference +0.486 [0.453,0.516]). Thus ACMDM’s better absolute position reconstruction does not eliminate root/limb error compensation: the decomposition remains measurable, and its magnitude differs between these two pretrained AEs. This association is not a causal representation ablation.

## Experiment D — differentiability and controlled perturbations

`results/frozen_decoder_gradient_probe.json` includes nine representative motions (jumping, running, walking, dancing, stationary and other), output-coordinate and latent gradients for position, calibrated E2 velocity and root-relative acceleration reconstruction likelihoods, sticking-foot velocity using fixed HumanML3D preprocessing contact masks, and fixed-reference B6 expected emission score. The VAE, decoder and B6 weights are frozen. It also records regional/frame gradient concentration and small equal-relative-RMS latent one-step responses.

Latent gradient norms are not compared directly: MARDM uses raw AE latent units; ACMDM uses mean/std-standardized AE latent units. Output-coordinate gradients are in XYZ units. The B6 score is a fixed-posterior expected emission score with factorized adjacent marginals, not a normalized full likelihood. The result contains no denoiser gradients or equivalent SNR sweep.

The one-step audit now records pre/post objective values. At an equal `0.1%` standardized latent-RMS gradient step, the median targeted velocity residual fell by `1.91e-5 m/frame` for MARDM and `1.18e-4 m/frame` for ACMDM; median root-relative acceleration residual fell by `3.27e-5` and `1.66e-4 m/frame²`, respectively. Median whole-body position RMSE also fell slightly (0.065 mm MARDM and 0.175 mm ACMDM for the velocity objective; 0.065 mm and 0.057 mm for acceleration). This is a nine-motion local result, not a population comparison. At the `1%` step, the ACMDM velocity, acceleration and sticking objectives increased their own median reconstruction residuals, demonstrating local nonlinearity. For fixed-reference B6, the `0.1%` step reduced the expected emission score in all nine motions for each decoder, but the ACMDM median foot-joint penetration fraction rose by 0.255 percentage points; at `1%` its median B6 score worsened. This is evidence of a physical-vs-geometric tradeoff, not proof of a more favorable ACMDM Pareto frontier.

`results/controlled_perturbation_gradients.json` is a nine-motion output-coordinate sign/locality check, not a latent-decoder experiment. The calibrated sticking-velocity gradient aligns weakly with exact planted-foot slip restoration (median cosine 0.049) and reduces the perturbed contact-foot speed only marginally at the selected 1%-RMS step. The root-relative acceleration objective is invariant to common-mode root translation jitter, as expected; the global jitter perturbation receives near-zero restorative alignment. The penetration proxy gradient has median restoration cosine 0.499 and modestly reduces foot-joint penetration. These tests show both differentiability and objective coverage limits; they do not establish a better ACMDM correction trade-off.

Not completed in this interim evidence: broad one-step correction frontiers across multiple step sizes, systematic frame-to-frame Jacobian coupling comparison, denoiser/noise-dependent gradients for ACMDM, or evaluation of every physical likelihood from the existing PhysMARD suite. The current decoder probes are diagnostic samples, not a substitute for those experiments.

## Experiment E — CFG screen

Only ACMDM-S official CFG values 1, 2, 3 and 4.5 were sampled. The official meaning is `u+s(c-u)` with s=1 conditional; scales are not assumed equivalent to MARDM scales. Across ACMDM scales, text-motion matching improves between 1 and 3 while FID worsens from CFG2 onward, two-seed multimodality declines, and geometric acceleration/high-frequency residual, root speed/travel and bone variation generally increase. A full paired MARDM CFG sweep at evaluator-alignment-matched levels has not been run, so this is not a cross-model CFG sensitivity conclusion.

## Experiment F — probabilistic supervision feasibility

For ACMDM, a normalized physical observation likelihood on decoded absolute joint trajectories is mathematically expressible as `log p(X_phys | z) = log p(X_phys | D_AE(z))`. Its gradient is `J_DAE(z)^T grad_X log p(X_phys|X)`. In a flow-matching model, however, the native training target is a conditional vector field along a chosen interpolation path, not a DDPM noise or direct-z0 ELBO. Adding the same reconstruction NLL at an arbitrary flow time is not automatically a valid variational bound or unbiased likelihood term. A principled method must state a joint generative model / observation likelihood and derive the training or inference weighting for the flow ODE; MARDM’s DDPM timestep schedule and noise-dependent VLB weights cannot simply be copied.

Existing B6 consumes decoded motion geometry and can, in principle, score ACMDM-decoded XYZ without retraining if the coordinate normalization, skeleton, units and temporal rate are kept identical. It must be revalidated for the ACMDM decoder’s error distribution. Penetration, velocity, acceleration and contact likelihoods can be evaluated on decoded world joints, but retaining calibrated covariance and valid temporal masks is necessary. The root-integration conversion remains unnecessary for ACMDM output coordinates, while contact-state inference, support-point geometry, learned AE temporal artifacts, and the need for a probabilistically coherent flow objective remain.

## Decision and next experiment

**Recommendation: Option C — maintain both architectures for now.** ACMDM is promising on position reconstruction and small-panel text alignment, but it is not yet shown to offer better physical gradient behavior or generation-time physical coherence. The AE derivative errors and CFG-dependent temporal artifacts are material. The evaluated original MARDM-DDPM is the more established DDPM baseline in PhysMARD; ACMDM offers a flow-matching alternative with decoded absolute coordinates and a worthwhile test of whether removing explicit root integration helps.

A minimal causal follow-up, only after this evaluation is complete, is a matched small-scale representation ablation: same HumanML3D data, matched causal AE capacity/temporal compression and diffusion/flow objective where mathematically compatible, comparing RIC-root-integrated and absolute XYZ targets, followed by equal-normalized physical decoder-gradient and one-step correction frontiers. This isolates coordinate representation more directly than comparing unrelated released checkpoints. Do not start with physical training on the current evidence.

### Questions answered by current evidence

1. **Does ACMDM improve baseline physical plausibility?** Mixed. Lower CFG1 root travel and higher B6 sticking coverage may partly reflect reduced travel; independent temporal proxies are worse than MARDM. At CFG3 travel is similar, but acceleration, high-frequency residual and bone variation are higher.
2. **Does it improve conventional generation quality?** The small panel evaluators favor CFG3 on text matching/alignment; the panel is too small for reliable FID claims and does not establish standard benchmark superiority.
3. **Are AE errors improved?** Position/root/bone errors improve; temporal derivative and GT-contact-foot velocity reconstruction worsen.
4. **Are physical gradients more local or better conditioned?** Not established. Nine-motion decoder probes establish gradient paths, not population superiority, noise-level behavior, or equivalent physical correction for equal reconstruction cost.
5. **Does absolute representation remove root–limb compensation?** It removes explicit integrated root reconstruction from the feature decoder path, but root-relative limbs and cancellation can still be measured retrospectively; current evidence cannot assign causal benefit to representation alone.
6. **Foundation decision?** Maintain both pending standard test results and a controlled representation ablation. No training or fine-tuning was performed.

## Standard HumanML3D test evaluation status

The official ACMDM-S `evaluation_ACMDM.py` and MARDM `evaluation_MARDM.py` are both running their native 20-repeat HumanML3D test protocols on the same 4384-example test set and 67D HumanML3D evaluation checkpoint. ACMDM uses its published EMA flow sampler at CFG 3; MARDM-DDPM uses the EMA weights from its original DDPM checkpoint at CFG 4.5 and 18 outer MAR iterations. These are model-native settings, not numerically matched guidance strengths. Multimodality sampling is disabled in both invocations. ACMDM runs on GPU 0; MARDM runs on GPU 2. ACMDM is taking about 3 seconds per batch, or seven minutes per repeat; MARDM about 19–20 seconds per batch, or 46 minutes per repeat, so its full 20-repeat run is expected to take around 15 hours. Final means, confidence intervals and elapsed times will be appended when each process completes. The 128-item arrays remain the source for physical and per-motion analysis; these test runs provide population-level text-motion metrics.

## Reproduction and files

- Environment: `.conda_env_acmdm`; use the pinned package files `environment-acmdm.yml`, `requirements-acmdm.txt`.
- Coordinate/panel: `scripts/build_screening_panel.py`, `scripts/verify_representation.py`.
- Samples: `scripts/run_acmdm_screening.py`; official full test metric: `scripts/run_official_test_evaluation.py`.
- Standard MARDM test metric: `scripts/run_official_mardm_test_evaluation.sh` (uses the root repository's `evaluation_MARDM.py`, existing shared 67D retrieval evaluators, and environment variables to point at the official checkpoint/data paths).
- ACMDM AE: `scripts/run_acmdm_ae_reconstruction.py`.
- Geometric/B6/text metrics: `scripts/score_screening.py`, `scripts/score_b6_auxiliary.py`, `scripts/score_text_motion_metrics.py`.
- Reconstruction/gradient/perturbation probes: `scripts/score_reconstructions.py`, `scripts/compare_decoder_gradients.py`, `scripts/controlled_perturbations.py`.
- Figures: `figures/`.
- Side-by-side synchronized GIFs for fixed stationary, walking, dancing and jumping prompts: `figures/representative_motions/`; prompt/sample provenance is in `manifests/representative_motions.json`. These use saved recorded GT, MARDM and ACMDM outputs, with no motion postprocessing.
- Screening hashes and conditions: `manifests/screening_evaluation_manifest.json`.
- Compact per-motion results: JSON files in `results/`.
- Full generated arrays and downloaded checkpoint files are in ignored server-local `research/acmdm_foundation_evaluation/artifacts/` and `third_party/ACMDM/checkpoints/`; hashes and paths are in manifests. They are intentionally excluded from Git.
