# E2: Contact-independent temporal-likelihood optimizer audit

## Executive result

The exact first 16 Stage 6 updates can be reconstructed from the saved Arm C checkpoint state. Sample/crop and stochastic stream hashes match for all 16 updates, and the independently reconstructed Stage 6 C objective agrees with its saved loss to at most `4.77e-7`. On the first batch, the independently computed joint-objective parameter gradient has cosine `1.000` with the actual training backward gradient. Using the optimizer snapshot captured immediately before update 101001, the reversible AdamW delta has cosine `0.999616` with the recorded training delta; its vector residual is `2.77%` of the recorded delta norm and its norm differs by `0.056%`. The parameter update is numerically close, not bitwise identical. The VLB, position, acceleration, joint trajectory, world-velocity, and root-relative-acceleration gradients are finite.

For the first reversible update, all objective directions have a mild-to-moderate held-out trajectory improvement around 0.01–0.1 of their actual AdamW parameter update, with source-batch responses pointing in the same broad direction. At the full AdamW update, the joint trajectory, velocity-only, and acceleration-only directions all worsen held-out position/trajectory reconstruction relative to the matched VLB-only update. Their 16-motion source-cluster intervals are broad and include zero for trajectory NLL changes. Root travel is also overcorrected at the full step. This is evidence that update magnitude matters for this first batch; it is not a training result and does not identify a universal step size.

The standalone derivative objectives do not demonstrate complementary effects. Their gradient directions are strongly aligned, especially the calibrated acceleration direction and the acceleration component of the existing joint likelihood (median cosine `1.000`). No joint velocity-plus-acceleration likelihood was tested because these signals are deterministic transforms of one residual and no joint covariance model was specified.

The audit does not establish that optimizer repair would make the trajectory likelihood effective in native generation. It does not launch a pilot, perform native sampling, or evaluate text alignment, contact, FID, or R-precision.

## Scope and exactness

The analysis ran on `research/stage6b-optimizer-diagnostics`, based on `be9b7371d0d45ee13b56e0a1924aef0e72d11271`. The common Stage 6 parent is `/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar`, `total_it=101000`. Its raw MARDM, EMA, AdamW, scheduler, order/cursor, and RNG state were loaded. The model is direct-z0 MARDM; the frozen AE and HumanML3D loader are the same as the Stage 6 driver.

All 16 batch sample fingerprints and stochastic hashes exactly match the saved Arm C streams. A separate comparison confirms the first 16 Arm A and Arm C sample and stochastic hashes are identical. The dataset item key, caption, crop start, sampled motion, frame count, mask, timestep, and diffusion noise are exported. The data rows are replayed from the original `Text2MotionDataset`, including caption-segment keys and random crop starts.

The saved hashes directly verify the sample and hashed noise/mask stream. The historical run did not save its denoiser outputs or each dropout mask, so those values are reconstructed from the checkpoint RNG state and original call order rather than compared against a saved per-layer dropout trace. The maximum reconstructed objective difference is `4.77e-7`.

The reversible analysis begins from identical 101k parameters and inherited optimizer/scheduler state for each candidate. Six objective directions were compared: VLB only, VLB plus the position component, VLB plus the acceleration component, VLB plus the full normalized trajectory NLL, VLB plus calibrated world-space velocity NLL, and VLB plus calibrated root-relative acceleration NLL. The scale grid is `{0, .001, .01, .03, .1, .3, 1}`. One zero-moment AdamW comparison uses the full joint trajectory objective at scale 1. Parameter values, buffers, optimizer state, and RNG were restored and checked between interventions. The scheduler is not stepped during a reversible intervention.

The source response uses the eight `t=0` examples in the first saved training batch. Held-out responses use the existing 16-motion Stage 5 held-out source split, with its fixed partial and all-mask contexts (32 paired context observations). Confidence intervals resample the 16 source motions and keep each motion's two contexts paired.

## Separate derivative likelihood calibrations

The calibrated residual variances were fit on the existing Stage 5 16-motion calibration split using the saved Arm C EMA prediction outputs and recorded-motion targets. The two likelihoods are fitted separately, pooling partial and all-mask contexts and coordinates under an isotropic Gaussian assumption:

| Objective | Residual | Fitted variance | Standard deviation |
|---|---|---:|---:|
| World-space velocity | First difference of all 22 world-space joint position residuals, XYZ | `6.4985e-6 m²/frame²` | `0.002549 m/frame` |
| Root-relative acceleration | Second difference of the 21 non-root joints after subtracting root error, XYZ | `1.01245e-5 m²/frame⁴` | `0.003182 m/frame²` |

No FPS conversion is applied. The root-relative acceleration residual excludes root translation. These are marginal calibration fits on a small fixed split. Velocity and acceleration remain deterministically related, so multiplying the two marginal likelihoods would double count the same trajectory residual without a specified joint covariance.

## E2.1: Gradients and optimizer response

The median model-parameter gradient norms over the first 16 Arm C batches are:

| Objective gradient | Median norm | Ratio to VLB |
|---|---:|---:|
| VLB | 3.50 | 1.00× |
| VLB + position component | 51.63 | 14.76× |
| VLB + joint acceleration component | 6.46 | 1.85× |
| VLB + normalized position-plus-acceleration trajectory NLL | 62.34 | 17.82× |
| VLB + calibrated world velocity NLL | 110.57 | 31.61× |
| VLB + calibrated root-relative acceleration NLL | 6.72 | 1.92× |

The position and trajectory values are large partly because the world-space position likelihood acts through integrated root features. Median decoded-feature gradient norms for the trajectory objective are `26.07` on root angular velocity features, `11.10` on root horizontal translation velocity, `2.39` on root height, and `2.43` on local-joint features. Velocity-only gradients also emphasize root rotation (`46.52`) over local joints (`1.59`). Root-relative acceleration gives essentially zero horizontal root-translation gradient, as its definition removes root translation.

Median gradient cosine with VLB is positive: `0.415` for the joint trajectory objective, `0.442` for world velocity, and `0.764` for root-relative acceleration. Thus this batch set does not show a broad direction conflict with VLB. Position and the joint trajectory gradients are nearly collinear (median cosine `0.998`); the joint acceleration and calibrated acceleration gradients are collinear (`1.000`). The median cosine between the standalone velocity and acceleration objectives is `0.921`.

Under the actual inherited AdamW state, the replayed Arm C updates have median gradient norm `62.34`, parameter-update norm `0.168`, raw relative parameter movement `0.0265%` per update, and estimated EMA-relative movement `0.000308%` per update. The learning rate is approximately `2e-5`. The median parameter update divided by gradient norm is `0.00233`, showing that raw gradient scale does not directly equal the parameter displacement. The first-16 replay took `43.7 s` and peak allocated memory on the replay GPU was `17.3 GB`; reversible response evaluation used GPUs 0–3, including devices with existing vLLM allocations. No vLLM process was stopped.

### Markdown/JSON numeric reconciliation

The values above agree with `e2_numerical_summary.json`. The apparent update-norm mismatch comes from comparing different summaries: `0.0700813` is the actual parameter-update norm for the specifically replayed first batch (update 101001), used in the reversible-update parity check; `0.1678712` is the median actual update norm over the first 16 batches. Likewise, the raw relative movement `0.00026543` in JSON is a fraction, equal to `0.02654%` in this report, and the EMA estimate `3.0798e-6` is a fraction, equal to `0.000308%`. The Markdown reports the 16-batch aggregate in rounded percent units except where it explicitly discusses the first-batch parity fixture.

At the 101k initial state, eval-mode held-out position RMSE is `37.2 mm` for raw weights and `33.9 mm` for EMA; velocity RMSE is `2.443` vs `2.493 mm/frame`, and root-relative acceleration RMSE is `2.652` vs `2.730 mm/frame²`. The raw/EMA endpoint trajectory NLLs are close (`−41,475` and `−41,541` nats). These are fixed-panel eval comparisons at initialization, not estimates of EMA's training response over the 16 updates.

The full one-step AdamW displacement norms from identical inherited state are `0.0644` (VLB), `0.0692` (position component), `0.0720` (acceleration component), `0.0890` (joint trajectory), `0.1014` (world velocity), and `0.1051` (root-relative acceleration). The full joint trajectory update is 1.38× the VLB update; velocity and acceleration updates are 1.57× and 1.63×. Starting AdamW with zero moments for the same joint-trajectory gradient increases the update norm to `0.2954` (3.32× the inherited-state displacement) and substantially worsens the held-out one-step response. This shows inherited moments materially condition the update, but the single-batch control does not prove that they caused Stage 6's multi-update failure.

## E2.2: Reversible response

The table gives the held-out paired change at the full AdamW step versus the matched VLB-only AdamW step. Intervals are 95% source-motion cluster bootstrap intervals over 16 motions, retaining the two context observations per motion. Negative trajectory NLL and reconstruction-error changes are improvements.

| Additional likelihood | Trajectory NLL change | Position RMSE change | Velocity RMSE change | Root-relative acceleration RMSE change | Root path-length change |
|---|---:|---:|---:|---:|---:|
| Position component | +487 `[-1,028, 2,154]` | +0.9 mm `[-7.5, 9.4]` | +0.047 mm/frame `[-0.182, 0.256]` | +0.0074 mm/frame² `[-0.0106, 0.0256]` | +0.027 m `[0.004, 0.054]` |
| Joint acceleration component | +316 `[-860, 1,552]` | +0.03 mm `[-6.4, 6.7]` | +0.009 mm/frame `[-0.156, 0.154]` | +0.0019 mm/frame² `[-0.0107, 0.0138]` | +0.027 m `[0.004, 0.054]` |
| Full normalized trajectory NLL | +1,854 `[-607, 4,807]` | +11.8 mm `[-0.9, 25.3]` | +0.189 mm/frame `[-0.194, 0.585]` | +0.0197 mm/frame² `[-0.0123, 0.0559]` | +0.062 m `[0.019, 0.111]` |
| Calibrated world velocity NLL | +2,744 `[-364, 6,586]` | +16.8 mm `[1.8, 33.0]` | +0.327 mm/frame `[-0.159, 0.867]` | +0.0349 mm/frame² `[-0.0106, 0.0890]` | +0.074 m `[0.024, 0.130]` |
| Calibrated root-relative acceleration NLL | +2,004 `[-474, 4,988]` | +13.2 mm `[0.4, 26.8]` | +0.210 mm/frame `[-0.181, 0.622]` | +0.0201 mm/frame² `[-0.0132, 0.0580]` | +0.068 m `[0.022, 0.122]` |

At scale `0.1` versus no update, the joint trajectory direction changes held-out trajectory NLL by `−72.5` `[-302.5, 138.2]`, the world-velocity direction by `−81.5` `[-355.9, 169.7]`, and root-relative acceleration by `−72.9` `[-296.9, 130.7]`. Position and velocity errors also move slightly in the improving direction, but the held-out intervals span zero. On the eight source endpoint examples, these same `0.1` updates improve trajectory NLL by `−61.5`, `−72.0`, and `−71.0` respectively. At scale 1, source trajectory NLL instead worsens by `+213`, `+420`, and `+228`. This pattern is more consistent with an over-large full update than a failure to generalize at every scale.

At full scale, root-path error starts about `−0.038 m` (under-travel) after the no-update reference and changes to `+0.024 m` for the joint trajectory update, `+0.036 m` for world velocity, and `+0.030 m` for root-relative acceleration (over-travel). Scale 0.1 reduces the under-travel without crossing it. This is a direct warning that lower derivative error at one scale does not guarantee preserved root motion at another.

The held-out VLB component changes slightly in the favorable direction at full scale relative to the VLB-only update: `−20.2` nats for the joint trajectory, `−21.0` for world velocity, and `−28.8` for root-relative acceleration, with 95% intervals excluding zero in this panel. Together with positive VLB gradient cosine, this does not support latent-VLB conflict as the main cause in this one-step test. However, the accompanying world-space position errors and root travel worsen at full scale, so improved VLB does not rescue the physical reconstruction response.

## E2.3: Contact-independent initializer provenance

The historical `arm_B_96500` checkpoint cannot be certified as B6-free. Its metadata identifies direct-z0 prediction and the common initialization, but omits the resolved endpoint objective and B6 settings. The original launch arguments are not preserved. The trainer version's default was contact-independent, and no B6 trace is present, but those facts do not prove that the saved run used the default. The Stage 5 report records this same provenance gap.

Stage 6 Arm C's continuation objective is contact-independent trajectory likelihood, but its 101k parent is the C-directory historical checkpoint with the same unresolved earlier objective history. Therefore no trained checkpoint in the reviewed ancestry is a verified contact-independent initializer. The shared `initialization_common.pt` is a clean common starting state by its provenance hash, but it is not a trained VLB-only checkpoint. A future matched pilot needs an explicitly documented contact-independent lineage; none is selected or launched here.

## Reconciliation and decision gate

- Stage 5/6 evidence: [`STAGE5_DECISION_GATE.md`](../probabilistic_trajectory_likelihood/STAGE5_DECISION_GATE.md), [`STAGE5_DENOISER_VALIDATION.md`](../probabilistic_trajectory_likelihood/STAGE5_DENOISER_VALIDATION.md), [`STAGE6_PILOT_REPORT.md`](../probabilistic_trajectory_likelihood/STAGE6_PILOT_REPORT.md), and [`HISTORICAL_EVIDENCE_RECONCILIATION.md`](../probabilistic_trajectory_likelihood/HISTORICAL_EVIDENCE_RECONCILIATION.md).
- Earlier gradient evidence: [`PHYSICAL_GRADIENT_COORDINATION_REPORT.md`](../physical_gradient_coordination/PHYSICAL_GRADIENT_COORDINATION_REPORT.md) and [`MAR_FREE_PHYSICAL_SUPERVISION_REPORT.md`](../mar_free_physical_supervision/MAR_FREE_PHYSICAL_SUPERVISION_REPORT.md).

- **Stage 5** established finite actual gradients and a calibrated joint position-plus-acceleration likelihood on a fixed source split. Its local corrections did not resolve held-out benefits. The joint precision values `(alpha,beta)=(129.7604,92720.4348)` are not standalone derivative variances; this audit fits velocity and acceleration marginals separately.
- **Stage 6** logged C's gradient norm around 30× Arm A, while the 300-step raw relative movement was `0.2775%` versus `0.2307%` for A and EMA movement was about `0.034%`. Raw C held-out trajectory NLL increased by about `31,760` nats and position RMSE by `35 mm`; EMA did not provide a resolved trajectory benefit. The new one-step results are consistent with a step-size problem but cannot account for the full multi-update divergence.
- **Physical-gradient coordination** reports root/relative-support cancellation and position integration sensitivity at different timesteps/checkpoints. The decoded-feature gradient partition here independently confirms that the position component strongly weights root angular and horizontal translation features.
- **MAR-free supervision** found larger contact deterioration at noisy timesteps and during native MAR generation than in clean endpoint comparisons. Those results motivate caution about extrapolating this `t=0`, one-step audit to native generation; this audit does not measure contact.

| Candidate cause | E2 assessment |
|---|---|
| Excessive update magnitude | **Supported locally.** At a tenth of the actual parameter update, source and held-out point estimates improve for derivative objectives; the full update worsens trajectory/position response and can overcorrect root travel. One update is not a universal scale recommendation. |
| Inherited AdamW conditioning | **Material.** The inherited state changes update size substantially; a zero-moment control is 3.32× larger and more harmful. It is not established as the cause of Stage 6's failure. |
| Position-integration sensitivity | **Supported.** Position gradients concentrate on root angular and horizontal translation features; full updates shift root travel past the reference and increase held-out position error. |
| Conflict with latent VLB | **Not supported as the primary mechanism in this panel.** Gradient cosines are positive and held-out VLB improves slightly at full derivative updates. |
| Failure to generalize beyond source batch | **Not established.** At attenuated scales, source and held-out point estimates move similarly; at full scale both source and held-out can worsen. The held-out panel is only 16 source motions. |
| Unique cause | **Insufficient evidence.** Only one reversible transition was tested. No training pilot or native generation followed. |

The derivative-only results give a narrow, falsifiable signal at attenuated update scales, not an authorization to train or combine the likelihoods. The velocity and acceleration NLLs are highly directionally aligned, and each separately reaches the same kind of small-scale response; they do not demonstrate complementary benefits. A joint derivative likelihood remains deferred pending independent objective selection and a justified covariance model. Optimizer changes alone should not be assumed to repair native generation.

## Reproducibility artifacts

- Scripts and tensor schema: [`README.md`](README.md)
- Compact paired results and source/held-out motion values: [`e2_numerical_summary.json`](e2_numerical_summary.json)
- Tensor and checkpoint provenance, split IDs, normalization hashes, per-shard checksums: [`e2_manifest.json`](e2_manifest.json)
- Separate derivative variance fit: [`../probabilistic_trajectory_likelihood/derivative_likelihood_calibration.json`](../probabilistic_trajectory_likelihood/derivative_likelihood_calibration.json)
- Full `stage6b_replay_results.json` and 128 sub-18-MB tensor ZIPs: `/disk4/jaehoon/MARDM/analysis/stage6b_optimizer_diagnostics/`
