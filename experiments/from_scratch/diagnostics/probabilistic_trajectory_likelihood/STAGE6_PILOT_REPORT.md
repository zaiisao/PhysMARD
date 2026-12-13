# Stage 6 pilot: endpoint likelihoods and native generation

## Decision

**Stage 6 is complete at the authorized +300 updates. Stop the current training series here; do not extend A–D or train Arm E.** Arm B is the only plausible follow-up candidate, but its generation benefit is narrow: relative to A it improves the B6 support-speed and jitter metrics at MAR=18/CFG=4.5, while its absolute paired contrasts against the shared initializer include zero and the result does not replicate across the other three MAR/CFG cells. The fixed-path B6 endpoint NLL does improve for B, but the signal relies on learned contact paths and one 16-source held-out split. This does not justify more training without an independent, multi-seed confirmation.

The endpoint and generation evidence does **not** support the trajectory-likelihood arms C/D at this pilot length. Their raw checkpoints deteriorate sharply on the held-out endpoint metrics. EMA largely suppresses the generation change, but neither C nor D improves the trajectory NLL; D also fails to retain B's B6 endpoint gain. The generation effects that do appear are small and often accompany lower root speed or pose amplitude, with no measurable improvement in root–foot velocity cancellation.

This is a stop at the Stage 5/6 gate, not a rejection of the normalized trajectory likelihood as a statistical observation model. Stage 5 authorized the initial pilot only, and the Stage 6 comparison does not establish a robust trajectory-supervision benefit.

## Execution audit

The saved Stage 6 artifacts already contained all four arms at update 101,300. I verified each train log's completion record, the 300-update interval, checkpoint exports, and the generation coverage before resuming anything. No training was restarted.

| Arm | Pilot objective | Completed updates | Train-log rows | Final logged update |
|---|---|---:|---:|---:|
| A | DDPM VLB | 300 | 6 | 101,300 |
| B | DDPM VLB + existing B6 endpoint sticking NLL | 300 | 6 | 101,300 |
| C | DDPM VLB + normalized trajectory endpoint NLL | 300 | 6 | 101,300 |
| D | DDPM VLB + trajectory + B6 endpoint NLL | 300 | 6 | 101,300 |

All arms forked from the same `total_it=101000` C-directory checkpoint. Their ordered sample/caption/length stream hashes match for all 300 updates. The recorded stochastic hashes match A/C and B/D; they include the frozen B6 path draws, while timestep/mask/noise state is restored from common RNG state and the teacher's CPU RNG is isolated across arms.

All four `latest.tar`/`update101300.tar` checkpoints and eight standalone raw/EMA exports exist. I recomputed all eight export SHA-256 hashes against `checkpoint_exports.json`; every file size and hash matches. The manifest and hashes are committed, while multi-gigabyte weights remain on the Stage 6 result volume.

At initial inspection, native generation existed for MAR=1 only; the configured MAR=18 diagnostic was absent. I completed the missing native evaluations from the existing checkpoints, then reran MAR=1 so all four comparison cells used the same evaluation runtime. The final 2×2 matrix is MAR={1,18} × CFG={1,4.5}, inner DDPM50, temperature 1, seed 3407, fixed 64-motion development panel. Each cell has the 101k shared baseline and raw/EMA outputs for A–D. No unrelated GPU process was interrupted; generation ran on GPUs 0 and 2, leaving the VLLM jobs on GPUs 1 and 3 alone.

The Stage 6 training outputs were produced with PyTorch 2.2/CUDA 12.1. The completed generation matrix used the installed PyTorch 2.1.1/CUDA 11.8 evaluation environment because the Stage 6 Python environment lacked `timm` and compatible SciPy extensions. The actual environment is recorded in each generation manifest. All conditions in the final matrix share this runtime. The 64-sample covariance is rank-deficient, so the legacy `sqrtm(C1 @ C2)` FID calculation failed with a large imaginary component. The evaluation now uses the equivalent symmetric PSD form `sqrt(C1) C2 sqrt(C1)`, clips roundoff-negative eigenvalues, and reproduces the earlier MAR=1 FIDs to rounding. FID remains a small-panel screening metric.

## Training response and optimization behavior

The six logged 50-update window means show finite losses and no aborted run. Training losses are not directly comparable across arms because the endpoint objectives have different Gaussian normalizers and terms.

| Arm | Mean logged loss | Mean logged grad norm | P95 of six window means | Raw relative parameter change | EMA relative parameter change | Validation scalar at 101,112 |
|---|---:|---:|---:|---:|---:|---:|
| A | −1.833 | 3.62 | 3.86 | 0.2307% | 0.0338% | 0.007019 |
| B | −1.958 | 4.38 | 4.95 | 0.2339% | 0.0339% | 0.006792 |
| C | −4.761 | 115.80 | 158.46 | 0.2775% | 0.0340% | 0.007050 |
| D | −4.521 | 132.02 | 197.58 | 0.2919% | 0.0341% | 0.007024 |

C/D logged gradient norms are roughly 30× those of A/B. The saved weights stayed finite and their aggregate update magnitude was still small, but the raw endpoint response below shows that this gradient scale is a material stability concern. The exported initialization config records `gradient_clipping: null`; a future continuation should first verify the exact Stage 6 driver's clipping behavior instead of assuming clipping occurred. The one validation scalar is not a paired endpoint-likelihood test and cannot rank the objectives.

## Matched held-out endpoint panel

I evaluated the actual raw and EMA denoisers at `t=0` on the fixed Stage 5 split: 16 held-out source motions, both partial and all-mask contexts, common text, lengths, latent input, mask/noise draws, and fixed clean-reference B6 paths. The trajectory precision `(alpha,beta)=(129.7604058,92720.43484)` and B6 variance `8.793241e-7 m²` were frozen before this comparison. Intervals resample source motions, keeping each motion's two contexts together. Lower NLL/RMSE is better. B6 paths are a learned proxy, not verified contact ground truth.

### EMA: arm minus shared 101k EMA initializer

| Arm | Endpoint VLB estimator (nats) | Trajectory NLL (nats) | Fixed-path B6 NLL (nats) | Position RMSE (m) |
|---|---:|---:|---:|---:|
| A | −112 [−313, 65] | −11 [−415, 516] | **−12.0 [−23.5, −5.2]** | −0.00030 [−0.00101, 0.00043] |
| B | −33 [−234, 163] | +7 [−501, 675] | **−20.6 [−45.4, −7.0]** | −0.00031 [−0.00120, 0.00063] |
| C | **+536 [38, 1,116]** | +490 [−10, 1,369] | −13.6 [−38.0, 0.9] | +0.00037 [−0.00030, 0.00139] |
| D | **+1,221 [418, 2,249]** | +929 [−271, 2,927] | −12.2 [−46.0, 8.3] | +0.00132 [−0.00010, 0.00349] |

B improves its B6 endpoint NLL versus A by 8.65 nats [1.02, 22.62] on the 16-source panel, with no resolved change in trajectory NLL or reconstruction RMSE. C/D do not improve trajectory NLL; their point estimates are worse. D does not preserve B's B6 likelihood gain. A's small B6 improvement also shows that part of the physical-likelihood movement occurs under VLB continuation alone.

### Raw checkpoint warning

Raw C increases held-out trajectory NLL by 31,760 nats [3,441, 78,446] and position RMSE by 35 mm [9, 71] versus the raw initializer. Raw D increases trajectory NLL by 44,805 [5,248, 110,088] and position RMSE by 49 mm [13, 97]. Raw B improves B6 NLL by 71.4 [15.4, 124.9] but has no resolved trajectory/RMSE change. EMA substantially dampens these raw changes: the 0.9999 decay accumulates only about 0.034% relative parameter displacement over 300 updates. This raw/EMA split argues against extending C/D without an optimization diagnosis.

## Native generation results

The table reports EMA FID and Top-1 R-precision on the 64-item panel. FID is estimated from one matched seed and has no useful confidence interval at this panel size; retrieval changes are quantized in 1/64 increments. Per-motion paired source-cluster intervals are in the numerical artifact bundle.

| Native setting | Shared baseline FID / R1 | A FID / R1 | B FID / R1 | C FID / R1 | D FID / R1 |
|---|---:|---:|---:|---:|---:|
| MAR=1, CFG=1 | 4.577 / .703 | 4.589 / .703 | 4.590 / .703 | 4.586 / .703 | 4.579 / .703 |
| MAR=1, CFG=4.5 | 4.288 / .641 | 4.268 / .656 | 4.259 / .656 | 4.247 / .656 | 4.250 / .656 |
| MAR=18, CFG=1 | 2.889 / .563 | 2.898 / .563 | 2.900 / .563 | 2.935 / .563 | 2.927 / .563 |
| MAR=18, CFG=4.5 | 1.511 / .781 | 1.492 / .766 | 1.422 / .766 | 1.507 / .766 | 1.516 / .781 |

Semantic metrics are broadly unchanged. In particular, the lower FID for B at MAR=18/CFG=4.5 is a small-panel, single-seed result; B's Top-1 does not improve versus the baseline and CLIP alignment is slightly lower.

### Physical and geometric interpretation

The B6 posterior-weighted support-point speed for C/D at MAR=18/CFG=1 decreases versus baseline EMA by 0.24/0.21 cm/s, with paired CIs excluding zero. However, root speed also falls by about 0.26 cm/s for both, while the B6-independent geometric root–foot cancellation change is only +0.0009/+0.0003 with CIs spanning zero. This does not show improved root/foot coordination.

At MAR=18/CFG=4.5, B versus A reduces B6 contact speed by 0.48 cm/s [0.008, 1.31] and B6 high-frequency episode jitter by 0.0168 cm [0.0017, 0.0373]. Yet B versus the shared baseline has a contact-speed CI that includes zero, and the root–foot cancellation shift is −0.0006 [−0.0022, 0.0008]. Root and total foot speed both trend down, so this may reflect a small travel/amplitude change rather than a newly coordinated contact mechanism. The effect does not repeat at MAR=1 or CFG=1.

The B6-independent geometry screen also finds no resolved penetration change: at MAR=18 the >5 mm penetration fraction changes by at most about 0.0003 (0.03 percentage points), with intervals crossing zero. High-frequency foot-position residuals and root–foot cancellation remain close to baseline. Metrics are geometric proxies: the evaluator uses joint centers and a floor threshold, not verified load-bearing contacts or sole geometry. Contact coverage and B6 classifications remain learned proxies.

## Gate assessment

| Arm | Endpoint evidence | Native-generation evidence | Gate |
|---|---|---|---|
| A: VLB | Small B6 NLL improvement; no trajectory/RMSE improvement | Metrics essentially unchanged | Control; no reason to extend alone |
| B: VLB+B6 | B6 endpoint NLL improves vs A and baseline; trajectory NLL unchanged | B vs A improves B6 speed/jitter only at MAR=18/CFG=4.5; not resolved vs baseline or replicated in other cells | **Best follow-up candidate, but confirmation required before training** |
| C: VLB+trajectory | EMA trajectory NLL not improved; VLB endpoint NLL worsens; raw checkpoint degrades strongly | Small EMA changes; some speed reductions coincide with root/pose reductions | Stop |
| D: VLB+trajectory+B6 | No EMA trajectory gain; B6 benefit not retained; severe raw endpoint deterioration | No consistent generation advantage | Stop |

**Final gate: stop at the approved +300 updates.** B merits a preregistered confirmation on a larger held-out panel and at least one additional seed, with the same MAR/CFG pairing and fixed-path endpoint scores. Do not resume training until that confirms a generation benefit against both A and the shared initializer. Before revisiting C/D, diagnose their logged gradient scale and raw-checkpoint divergence. Arm E remains deferred.

This conclusion is conditional on the 16-source endpoint panel, 64-item generation panel, single continuation seed, and learned B6 proxy. It is not evidence that the normalized trajectory likelihood is mathematically invalid or that longer training could never help; it is evidence that this 300-update Stage 6 pilot did not earn an extension.

## Reproducibility and committed artifacts

- Scripts: `experiments/from_scratch/scripts/run_stage6_generation_screen.py`, `eval_phase6_64.py`, `evaluate_stage6_endpoint_panel.py`, `summarize_stage6_pilot.py`, `score_stage6_geometric_metrics.py`.
- Numerical bundle: `experiments/from_scratch/diagnostics/probabilistic_trajectory_likelihood/stage6_results/`.
- Native generation arrays and original 101300 checkpoints remain at `/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6/`.
- No optimizer updates were performed during this completion pass. The only new compute was inference, paired evaluation, and statistical/geometric analysis.
