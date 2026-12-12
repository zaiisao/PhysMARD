# Stage 5 — Actual denoiser validation

## Protocol and provenance

The exact 32-motion panel from `mar_free_physical_supervision/context_probe_results.json` was reconstructed from the original reference panel. Captions, lengths, and categories are fixed. A seeded 16/16 source-motion split separates precision calibration and held-out evaluation. Partial context uses the native cosine MAR mask-count and 10% random / 88% mask-token replacements; all-mask replaces every valid token. Diffusion noise is matched across contexts and checkpoints by a separate deterministic noise stream. AE and B6 are frozen; B6 geometry and coherent FFBS episode membership are sampled once per clean-reference motion and held fixed.

Actual EMA tensors from `/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar` and `arm_C_96500/latest.tar` were loaded at `total_it=101000`; the directory label is historical, not the current iteration. Files are distinct. Both embedded configs say `C_DDPM_Z0` and omit `endpoint_mode` and `sigma_vel_sq`; thus their exact training objective/variance cannot be verified from checkpoint metadata. The training logs and throughput are consistent with the historical folder labels, but this is not treated as authoritative runtime provenance. The Stage 5 gradient comparisons therefore identify them as B-directory and C-directory checkpoints and do not attribute their small differences to a verified objective change. The dedicated calibration uses the C-directory EMA, and its SHA256 and embedded metadata are recorded in `calibration_C.json`.

The exact 50-step direct-z0 DDPM and full actual model parameter gradients ran on NVIDIA RTX A6000 GPUs 0 and 2. No optimizer steps were taken in the gradient probe. The isolated local-direction screen applied temporary parameter changes in memory and restored every tensor after each comparison; no checkpoint was written.

## Implementation verification

Six CPU tests pass in `tests/test_probabilistic_trajectory.py`: dense analytical log determinant vs the spectral expression on small fixtures, exact analytic quadratic gradient vs autograd, padded-tail invariance, identity-error normalized likelihood, frozen decoder / live latent gradient flow, world-space unit/recovery checks, and the dedicated endpoint inverse-probability arithmetic. (The suite contains six test functions; the spectral check covers four matrix sizes.)

On an actual 8-motion endpoint batch from the Arm C EMA, new mode A matches legacy VLB-only loss and parameter gradients exactly (zero loss difference, zero relative gradient difference, cosine 1.0). New mode B matches legacy VLB+FFBS physics exactly under `sigma_vel_sq=8.793241e-7` (same exact checks). New C, D, and E actual gradients are finite. Results: `legacy_loss_equivalence.json`.

The fixed support-point implementation is the existing differentiable world-space recovery and FFBS machinery. The new trajectory path uses the same decoded clean estimate, inverse motion normalization, and `recover_from_ric_torch`; its endpoint normalized NLL uses original recorded features as target.

## Calibration

The selected pooled MLE on 16 calibration source motions is:

| Precision | alpha | beta |
|---|---:|---:|
| Pooled | 129.7604 | 92,720.4348 |
| Partial only | 172.1642 | 108,576.8321 |
| All-mask only | 104.0138 | 80,889.2573 |

All are positive. The pooled mean held-out NLL is −41,557.92 nats/sequence across 32 source-context observations. Context-specific fitting gives −41,675.84, a paired mean change of −117.92 nats over the 16 held-out source motions; the 5,000-resample source-cluster 95% CI is [−327.07, 46.07], including zero. The context-specific option is not selected: the small apparent gain is not stable enough to warrant two precision sets. The pooled fit also improves held-out NLL over the provisional calibration controls on this panel. Exact per-motion results and split are in `calibration_C.json` and `calibration_model_comparison.json`.

## Actual parameter gradients

For both checkpoint directories, matched gradient rows cover 5 motions (stationary, walking, running, jumping, dancing), two noise draws were not used in this Stage 5 panel because each motion/context uses a fixed shared stream, both partial and all-mask contexts, and t={0,1,4,9,14,24,39,49}: 80 rows/checkpoint. The timestep grid and mask sampling use the real direct-z0 denoiser outputs. VLB and observation losses are sequence-summed nats with the same `norm_scale=10240`; `L_motion` and `L_phys` are reported as raw component gradients. At t=0 the actual estimator multiplies each observation by 8. At t>0 the observation gradients are explicitly counterfactual diagnostics only; they are not part of the proposed training objective.

At t=0, median raw `||g_motion||/||g_VLB,MC||` is about 0.20–0.22 and `||g_phys||/||g_VLB,MC||` about 0.018–0.031 across checkpoint/context. Thus after the actual endpoint inverse-probability factor 8, the observation components are of comparable parameter-gradient order to the estimator gradient, not pathological at the trained endpoint. Their mean parameter-space cosines with the MC-weighted VLB are weak positive (~0.03–0.06), with variation by motion and group. B and C-directory checkpoints show nearly the same timestep pattern. Per-motion, group-specific norms/alignment and bootstrap summaries are in `actual_gradients_{B,C}.json`, `actual_gradient_summary.json/.csv`, and `actual_gradient_timestep.png`.

The raw single-step likelihood gradients grow as the direct-z0 clean-signal VLB weakens at high noise. On all-mask inputs, the median trajectory/VLB parameter-gradient ratios rise from ~0.2 at t=0 to ~256 at t=24, ~1,804 at t=39, and ~49,000 at t=49; physics/VLB ratios are ~0.018, ~41, ~228, and ~1,460. This is a counterfactual application of the endpoint likelihood to intermediate point estimates. It is not proposed for training. It confirms why Stage 6 keeps both observation terms strictly at t=0. The ratios, cosines, and group results are reported separately so no timestep weighting is silently introduced.

## Local corrective screen

A single source-motion objective gradient was used to create an isolated, reversible parameter-direction step with the same relative parameter displacement `1e-7 * ||theta||` for A–D. No optimizer or checkpoint state was changed. The trained-like partial origin and all-mask outputs were re-evaluated on that source; all-mask outputs were also evaluated on four other fixed motions. Direct latent corrections were matched to the source prediction displacement produced by each parameter step. B6 contact episodes/geometry were fixed from the recorded source and held fixed for reconstruction metrics.

Across the five source motions, C (VLB+trajectory) reduced position RMSE by 0.347 mm (source-cluster 95% CI [−0.654, −0.094] mm), acceleration RMSE by 6.64e−7 m/frame² [−1.38e−6, −0.086e−6], and normalized trajectory NLL by 11.30 nats [−24.24, −2.64] versus the no-observation VLB direction A. D reduced position RMSE by 0.328 mm [−0.606, −0.077] and trajectory NLL by 10.54 nats [−22.90, −2.28]; its acceleration interval included zero. B reduced fixed-reference physics NLL by 1.14 [−1.59, −0.55]; D reduced it by 0.72 [−1.35, −0.09], retaining about 63% of the small-source physics correction while gaining the trajectory improvements. This is the expected reconstruction–physics trade-off.

On the four held-out all-mask motions, mean changes were small and uncertain: D position RMSE −0.053 mm (95% CI [−0.159, 0.023]), trajectory NLL −1.69 nats [−5.92, 1.71], while physics NLL worsened by +0.41 [0.02, 0.99]. These intervals use five source-motion clusters and should be read as a pilot diagnostic. The local screen supports a short training pilot but does not establish generalization. The larger `1e-5` temporary step left the local regime, producing nonlinear distortions; those outputs are preserved in artifact history only as a step-size failure and are not used for the decision. The current saved local results use `1e-7`.

The screen also records fixed-reference sticking speed median/RMS/P90/P95/P99, root–support velocity cancellation cosine and residual ratio, transition acceleration error, high-frequency reconstruction error, and retained high-frequency energy. Full values are in `local_corrections.json`; no reclassification is used to hide sticking displacement.

## Stage 5 gate

**Pass for a 300-update matched pilot only.**

1. Mathematical implementation and tests: pass.
2. Actual denoiser gradients finite/stable at the endpoint: pass; A/B exact legacy equivalence; D endpoint norm is finite and of expected order after the actual inverse-probability estimator.
3. Trajectory likelihood improves temporal reconstruction vs VLB-only locally: pass on the source-motion paired screen; held-out effect remains uncertain.
4. D retains meaningful physical correction: pass locally, smaller than B as expected.
5. D demonstrates a reconstruction–physics trade-off: pass locally; held-out all-mask suggests reconstruction gains are small and physical metric can worsen.
6. Endpoint estimator normalization is verified. Large t>0 ratios are not hidden; those likelihoods are excluded from the objective.
7. Two available GPUs and disk space allow a short matched pilot.

This gate does **not** justify 2,000–5,000 updates in advance. Stage 6 starts at 300 additional updates and must be reassessed using native generation and matched motion evaluation.
