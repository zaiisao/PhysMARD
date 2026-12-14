# Separated velocity supervision: decoder and parameter-update preflight

## Executive finding

Equal-component separation of root and root-relative foot velocity errors improves the **local nonlinear decoder correction trade-off** over world-foot velocity correction alone. That geometric benefit weakens when converted into a shared denoiser parameter update: independent held-out reconstruction effects are unresolved, native epsilon MSE worsens, and a small matched native-generation screen shows only tiny or uncertain changes. The available evidence does **not** justify a matched 1,000-update training pilot yet.

This report describes P1–P3, their gates, and limitations. Everything was inference-only or a reversible one-step parameter intervention. No model was persistently trained, no checkpoint was overwritten, and no HumanML3D test partition was used.

## 1. Model, data, and reproducibility

The primary model was official pretrained MARDM-DDPM-XL EMA, retaining native epsilon prediction and its 50-step cosine DDPM schedule. The official frozen HumanML3D autoencoder decoded predicted clean latents. Hashes and source paths are recorded in each result manifest and summarized in `README.md`. The primary device was an NVIDIA RTX A6000 with PyTorch 2.2.0 and CUDA 12.1. Other occupied GPUs were not interrupted.

The panel is the exact 64-row held-out denoising validation artifact from the temporal-diffusion-head work. It has 64 caption/motion rows and 60 distinct source-motion clusters because caption-segment aliases are retained as rows but grouped for split and bootstrap. A deterministic source-cluster split created 31 calibration rows and 33 held-out rows (30 held-out clusters). P1 and P2 use the full panel for fixed-input evaluation; all update fitting/calibration is restricted to calibration source clusters. P3 generation is evaluated on held-out rows only. Matched paired bootstrap resamples source clusters, preserving the two generation seeds in P3.

HumanML3D canonical RIC recovery returns 22 world-space joints in metres at 20 FPS. Root is joint 0; feet are joints 7, 8, 10, and 11. Horizontal velocity uses world x/z. For valid adjacent frames:

`v_root[t] = 20 (root[t+1] - root[t])`

`v_rel,j[t] = 20 ((joint[j]-root)[t+1] - (joint[j]-root)[t])`

`v_world,j[t] = 20 (joint[j,t+1] - joint[j,t]) = v_root[t] + v_rel,j[t]`.

The relative coordinates are computed after world recovery, so root heading rotation is included. Padding-boundary transitions are excluded. Component MSEs average over valid transitions, selected joints, and two horizontal axes. This is reconstruction of reference movement, not a zero-velocity objective. `velocity_components.py` and its test encode the decomposition; the measured identity residual is at floating point precision (about `1.5e-5` in squared-velocity energy for the larger aggregate reductions).

## 2. Objectives and uncertainty model

The equal-component objectives were:

| Arm | Equal-weight velocity terms |
|---|---|
| A | No correction |
| B | World-space foot |
| C | Root horizontal |
| D | Root-relative world-oriented feet |
| E | Root + root-relative feet |
| F | Root + root-relative feet + world-space feet |
| G | Root + all non-root relative joints |
| H | Root + all relative + all world-space non-root joints |

For the probabilistic B/E/F comparison, parameters were estimated on disjoint calibration source clusters. B uses a pooled Gaussian for world-foot velocity residuals. E models the nonredundant `[root, relative feet]` residual vector with its fitted covariance. F incorporates world-foot residuals through their deterministic linear map into those latent components and combines precision in that observation space. It does not multiply dependent marginal likelihoods as if independent. Calibration values and assumptions are in `results/p1/calibration.json`.

## 3. P1 — nonlinear frozen-decoder corrections

### Method

The same motions, captions, masks, noised inputs, timesteps, and two noise realizations were used across arms. Timesteps were 0, 4, 9, 24, and 40, with partial-50% and all-mask contexts. Native terminal index 49 was recorded separately as a baseline because epsilon-to-clean inversion is ill-conditioned there; no latent correction budget was applied at 49. Corrections were exact latent gradients through the frozen denoiser prediction and AE-decoded clean motion, scaled to 0.5%, 1%, 2.5%, 5%, and 10% of each example's original selected-token latent reconstruction-error norm. We compared nonlinear decoded responses to first-order predictions and saved gradient norms, alignment, curvature, and component metrics. Source-cluster bootstrap uses 2,000 replicates.

Fixed-reference B6 scoring is a separate auxiliary result. Coherent contact state/level paths and support geometry were sampled from each recorded reference once and held fixed across corrections. B6 was evaluated at t=0 and 24; it was not re-inferred on corrected outputs. This avoids apparent gains from reclassification but does not replace independent geometric metrics.

### Results

At 2.5% latent budget, held-out source clusters and pooled mask/timestep/noise settings, compared with B:

| Contrast | Root velocity RMSE | Relative-foot velocity RMSE | World-foot velocity RMSE | Whole position RMSE |
|---|---:|---:|---:|---:|
| E − B | −0.00149 m/s [−0.00194, −0.00108] | −0.00110 [−0.00137, −0.00086] | +0.00181 [+0.00143, +0.00219] | — |
| F − B | −0.00092 [−0.00119, −0.00067] | −0.00092 [−0.00112, −0.00072] | +0.00054 [+0.00042, +0.00067] | −0.00017 m [−0.00031, −0.00005] |

Values are paired differences, candidate minus B, with 95% source-cluster bootstrap intervals. Positive world-foot differences mean a small loss versus B. In comparison with no correction A, B reduced world-foot velocity RMSE by 0.02218 m/s (95% CI [−0.02910, −0.01671]); F reduced it by 0.02164 m/s ([−0.02819, −0.01615]), retaining about 97.6% of B's world-foot benefit. Thus F traded a small amount of world-foot correction to improve root and relative-foot components, while whole-body position changed modestly in a favorable direction. This is the clearest positive result, and it is local to decoder correction.

Fixed-reference B6 favored B over the separated variants. At partial mask, t=0, 2.5% budget, E−B B6 NLL was +13.75 nats [9.21, 18.99] for replication 0 and +14.81 [8.38, 23.36] for replication 1; F−B was +3.49 [1.56, 5.46] and +4.53 [1.42, 8.85]. B/E/F all improved B6 NLL over A, but the component-separated correction was less effective on this particular sticking likelihood than directly optimizing its world-foot residual. The calibrated Gaussian versions are reported separately and should not be conflated with equal-component MSE arms.

**P1 gate: passed for a decoder-space trade-off, not for general physical superiority.** F improved the decomposition without a substantial loss of world-foot reconstruction at matched latent correction norm. The B6 result cautions that objective choice changes which criterion improves.

## 4. P2 — reversible shared-parameter updates

### Method

Native-only A and combined B/E/F updates were computed from calibration motions in one fixed partial-mask, t=0, noise/dropout realization. `lambda_phys=14.65857205514852` made B's physical parameter-gradient norm 10% of the native epsilon gradient before combining; E/F were not independently tuned. The common evaluation initializer was EMA. Official optimizer moments accompany raw weights, so using them with EMA would mismatch parameter ancestry; all candidate arms instead began with identical fresh zero-moment AdamW state (LR `2e-6`, weight decay `1e-5`, betas `[0.9,0.99]`, eps `1e-8`). Actual updates and attenuated/matched update directions were evaluated. Model weights, buffers, RNG, and optimizer state were restored exactly after each intervention.

For the one-step calculation, raw physical parameter-gradient norms relative to native were 0.00682 (B), 0.00782 (E), and 0.01455 (F), with gradient cosines 0.120, 0.102, and 0.111. AdamW's actual incremental physical displacement norms were 0.01607, 0.01654, and 0.02201 while the native update norm was about 0.03349. Thus gradient norm matching alone would not describe the parameter response.

### Results

On 30 held-out source clusters across partial/all masks, t=0/24, and two replications, the actual combined B/E/F AdamW responses did **not** produce resolved improvements in root, root-relative-foot, world-foot velocity, whole-position, or acceleration reconstruction. Their paired confidence intervals crossed zero. Native epsilon MSE, however, worsened significantly: B +`4.14e-5` (95% CI [`3.68e-5`, `4.60e-5`]), E +`4.68e-5` ([`4.19e-5`, `5.21e-5`]), and F +`1.295e-4` ([`1.144e-4`, `1.444e-4`]).

The fixed-reference B6 NLL did improve on held-out motions: B −0.762 nats (95% CI [−1.345, −0.282]), E −0.991 [−1.779, −0.286], and F −1.588 [−2.466, −0.864]. This is a genuine but narrow proxy response, accompanied by worse native epsilon prediction and no reliable component reconstruction benefit. Calibration gains do not establish cross-motion generalization; held-out B6 results do, but only for the B6 proxy.

**P2 gate: mixed and insufficient for a training pilot.** The result identifies a mismatch between the desired decomposition trade-off and the actual shared-parameter AdamW response. The update can lower fixed-reference contact NLL, but it does not reliably improve independent held-out reconstruction and costs native objective fit.

## 5. P3 — reversible native-generation screen

Because P2 showed a held-out fixed-reference B6 response, we ran the prespecified small transfer screen rather than stopping at reconstruction. It compared A/B/E/F using the actual calibration-derived AdamW deltas, 33 held-out panel rows (30 source clusters), seeds 712046 and 712047, MAR 1/18, CFG 1/4.5, temperature 1, and matched per-batch stochastic streams. It produced 1,056 per-motion/condition rows and generated world joints `[4 arms, 2 seeds, 4 sampler settings, 33 rows, 196 frames, 22 joints, 3 coordinates]`.

The local sampler path reproduces the repository's native MAR cosine schedule, masks, `DiffMLPs.sample`, CFG mixing, and temperature. The repository CFG=1 mask selector has a shape error; CFG=1 therefore directly selects the conditional prediction, as required by the CFG equation. At CFG 4.5, parity against `MARDM.generate` was exact (RMSE=0, maximum absolute difference=0) for MAR 1 and 18. No sampler settings were changed.

The one-step effects were small. For example, F minus A at MAR18/CFG4.5 changed root travel by −0.00193 m (95% CI [−0.00593, +0.00046]), near-ground foot speed by −0.000385 m/s ([−0.000944, +0.000046]), and B6 sticking speed by −0.000176 m/s ([−0.000429, +0.000041]); all are small, and the latter two intervals include zero. High-frequency foot acceleration changed +0.0328 m/s² ([−0.00146, +0.10008]); this is unresolved and points in the undesirable direction. CLIP alignment changed −0.000099 ([−0.000430, +0.000137]). Across settings, some tiny movement changes had intervals excluding zero, but no practically meaningful, consistent physical advantage emerged. R-precision was identical across variants within each setting in this small panel. FID was omitted because the panel is not an adequate FID sample. Generated-motion B6 contacts were inferred separately for each generated output; geometric/temporal metrics are separately stored.

**P3 finding: no useful one-step generation transfer demonstrated.** The fixed-reference B6 training-response advantage was largely attenuated by native sampling. This is an inconclusive small screen for very small effects, but not evidence supporting deployment or training.

## 6. Decision and next experiment

Do not authorize a matched 1,000-update pilot on the current evidence. P1 shows that a hybrid local correction can improve root-relative decomposition at near-matched world-foot benefit, but P2 does not transfer that response to independent reconstruction metrics and increases native epsilon error. P3 shows no material generation benefit. A future pilot would become justified only after an offline update rule or corrected target demonstrates a repeatable held-out component benefit while keeping native epsilon loss and movement-preservation metrics within an explicitly accepted trade-off. This recommendation is not a claim that separated supervision cannot work; it is a decision that the present one-step evidence is too weak and costly to warrant persistent optimization.

## 7. Artifact guide and limitations

`results/p1/per_motion_corrections.csv.gz` contains the full P1 rows; `paired_summary.json` includes 2,000-cluster bootstrap contrasts; `decoder_correction_curves.png` visualizes budget response. `results/p1_b6/` contains fixed-reference B6 results. `results/p2_b6/` is the canonical P2 result including independent reconstruction and B6; `results/p2/` is the initial non-B6 rerun retained for provenance. `results/p3/` contains per-motion generation metrics, paired contrasts, bootstrap intervals, sampler parity, plots, and generated joints. Smoke-test outputs are excluded from the archive.

Limitations: the panel is small; generation estimates are exploratory and FID is not reported. P2 is a single reversible one-step update whose dropout realization and t=0 calibration condition do not span training-time variability. Fresh optimizer moments differ from the official raw checkpoint moments because the selected EMA weights are the evaluation initializer. B6 is a frozen auxiliary proxy, not ground-truth contact. There was no repeated training or inference-time physical correction. The surrogate motivation is not re-run here; this study tests whether its proposed geometry survives the actual decoder, optimizer, and sampler.
