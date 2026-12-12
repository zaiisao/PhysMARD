# PhysMARD: Noise-Dependent Physical Gradient and Temporal Coordination Diagnostic

**Branch:** `research/physical-gradient-coordination` (based on `research/endpoint-physical-reconstruction`)
**Scope:** inference and autograd diagnostics only. No optimizer steps, training, fine-tuning, checkpoint writes, or architecture changes.
**Compute:** project environment `MARDM`; PyTorch CUDA; 4× NVIDIA RTX A6000 visible on host. Probes used GPU0/GPU2; no checkpoint was modified.

## Executive result

The evidence does not justify applying the existing nonlinear velocity likelihood to single-step clean-latent estimates across the noise schedule (I2). At high noise the candidate physical gradient becomes overwhelmingly larger than the Monte Carlo-weighted VLB gradient, while estimator completions show that physical residuals of a conditional point estimate are not the expected residual of plausible completions. The t=0 mask-context effect is real but modest relative to the deterioration from intermediate noise through full reverse sampling. Thus all-mask endpoint-only supervision (I1) is not a sufficient intervention, and repeating it is low value given prior fixed-mask work. Retain I0 as the reference; defer any training until the physical risk is defined over denoising uncertainty and its gradients are preflighted.

The strongest mechanistic signal is loss of root–foot cancellation: between all-mask t=0 and t=24, root and root-relative foot displacement energies both decrease, but their negative cross-moment weakens sharply, raising world-foot displacement energy about 11×. This is consistent with a coordination failure, not simply overactive root motion or limb motion. It does not identify whether token factorization or the learned temporal dynamics cause that decorrelation.

## Historical evidence reconciliation

| Evidence | Existing result and artifact | What it establishes / limitation |
|---|---|---|
| Direct-z0, sequence-summed VLB | Prior endpoint reconstruction reports and implementation in `models/endpoint_reconstruction.py` | Avoids terminal epsilon-to-clean singularity; summed VLB improves scale balance. Does not guarantee compatible directions or sampling-time behavior. |
| S7 gradient direction | User-provided historical result: negative data/physics cosine in ~37% Transformer, ~51% diffusion MLP, ~42% contact-adapter measurements. Related available artifacts: `analysis/physics_gradient_progress/{report.md,results.json}`, `analysis/physics_matrix/`, `analysis/physics_causal_ablation/`. | Directional conflict is plausible and historically observed. Exact S7-labeled raw artifact was not found in the available repository; adjacent runs use different objective/checkpoint and cannot be substituted as exact replication. |
| N2b masking/noise ablation | Closest directly inspectable artifact: `analysis/physics_mask_ablation/{report.md,results.json,run.py}`. 8 fixed validation clips; partial/all-predicted context; t=0/10/30/45/49; 2-call vs 50-call DDIM at t49. | All-mask context alone does not explain failure. At t49, estimator depth changes contact residual much more than mask context (contact checkpoint all-predicted: short 201.5 mm vs 50-call 13.81 mm; partial: 243.3 vs 6.39 mm). This experiment is not the exact N2b label and is not the mature Arm B/C current velocity objective. |
| Noisy-tail gradients | `analysis/physics_gradient_tail/report.md`, `summary.json`; older calibration in `analysis/timestep_physics_calibration/` and `analysis/contact_consistency_diagnostic/` | Huge and checkpoint-sensitive physics/data ratios at noisy tail are a known risk. Those objectives/checkpoints differ from this Arm B/C velocity probe. |
| Endpoint reconstruction and Phases 8A–8D | Prior endpoint physical reconstruction reports and scripts; anchoring, velocity, duration, drift, jitter results | Velocity supervision reduces jitter more readily than sustained drift; positional anchoring can improve stationarity with root-gradient amplification and motion distortion. |
| Phase 9 correction / latent optimization | `experiments/from_scratch/diagnostics/mar_free_physical_supervision/latent_optimization_results.json`, `latent_optimization_tradeoff.png`, representative `.npz` | Fixed-contact latent optimization substantially improves its optimized objective but yields smaller independent-physics gains, with pose/dynamics trade-offs. It does not show the likelihood is a reliable training risk. |
| Phase 10A context sensitivity | `mar_free_physical_supervision/context_probe_results.json`, `context_probe_motions.npz` | Partial→all-mask t=0 contact speed +0.90 cm/s (paired source-cluster 95% CI [0.48,1.33]); t=0 all-mask→t=24 +15.11 [11.38,18.46]; t=24→native MAR1 +19.82 [15.26,24.32], 29/32 motions deteriorate. Context matters modestly; noise and complete reverse trajectory matter more. |
| MAR-free trajectory and boundaries | `mar_free_physical_supervision/ddpm_trajectory/`, `boundary_analysis.json`, `latent_boundary_effects.png` | MAR1/CFG1 has much higher slipping than MAR18; latent boundary effects are not localized enough to explain the MAR-free failure. Per-frame decoded dynamics can change despite committed tokens. |

## Implementation and diagnostic method

### Actual computation under test

For a clean latent sequence `z0`, noisy state `zt = sqrt(alpha_bar[t]) z0 + sqrt(1-alpha_bar[t]) eps`, and Transformer context `c`, the direct-z0 head returns `z0_hat = f_theta(zt,t,c)`. The diagnostic computes sequence-summed token VLB `L_VLB(zt,z0_hat,t)` and the existing fixed-reference B6 sticking-episode velocity NLL `L_vel(D(AE(z0_hat)))` on the decoded clean estimate. For training-like partial context, selected masked positions are predicted and unmasked positions are copied from clean reference; for all-mask, every valid token is predicted. B6 episode membership and support geometry are inferred once from the clean reference and held fixed for both contexts and every timestep.

This is a counterfactual gradient probe at nonzero t: current endpoint training applies the physical term only at t=0. No nonzero-t physical gradient is presented as an existing training gradient. Parameter groups are Transformer, diffusion MLP, final prediction layer, and input/context projections. Raw sequence-summed gradients and current Monte Carlo-weighted gradients are both retained. A candidate uniformly sampled timestep mean uses physical weight 1; summing all 50 timestep losses uses weight 50. These are distinct objectives, not interchangeable normalizations.

The probe uses mature Arm B/C EMA `latest.tar` checkpoints (`total_it=101000`), 5 stratified example motions (stationary, walking, running, jumping, dancing), 2 matched noise draws, and the requested 12 timesteps. That is 240 rows per arm (5×2×12×2 contexts). The small panel is mechanism-oriented; confidence intervals over five source motions are descriptive and not population-level evidence. Raw checkpoints were not needed because the question concerns deployed EMA inference and its matching learned field.

### Root–foot decomposition

For each fixed B6 contact episode, horizontal support-point position is `p=r+u`, where `r` is integrated root x/z translation and `u` is the yaw-rotated root-relative support point. Per-transition energy is decomposed as `E||Δp||² = E||Δr||² + E||Δu||² + 2E[Δr·Δu]`. The code verifies the identity against decoded world-space support points and further splits `Δu` into heading and limb/support-point changes. It records uncentered cross-moment and centered covariance separately. Reference episodes are used for recorded/AE/denoising conditions; generated MAR1/MAR18 use B6 paths inferred from those generated motions themselves—reference frame labels are never transferred to unrelated free generations.

### Estimator uncertainty

For two matched recorded motions and t=24/40, the same reference-noised state is completed 8 times with stochastic DDPM reverse sampling, plus deterministic DDIM. The report compares the single-step decoded point estimate, `R(E[Z0|Zt])` approximated by decoding mean completed latents, and `E[R(Z0)|Zt]` across completed samples. This is a small uncertainty probe, not an exhaustive conditional posterior study.

## Phase A: gradient magnitude and direction

At t=0 the current endpoint physical gradient is of similar but smaller order than the MC-weighted data gradient (physical/data norm ratio roughly 0.61–0.89 in the per-motion means; cosine roughly 0.06–0.09). Directional agreement is weak, but local first-order checks show that a data-gradient step still decreases the physical loss on average. This does not establish durable joint improvement.

For a counterfactual uniform-time mean physical objective, the ratio of its per-timestep physical gradient to the MC-weighted VLB gradient rises rapidly. Across arms/contexts it is about 51–60× at t=24, 308–471× at t=40, and 6,254–10,044× at t=49. The raw unweighted ratio is still larger: around 2,866–3,339× at t=24, 17,265–26,375× at t=40, and 350,247–562,451× at t=49. A sum over 50 timesteps multiplies the candidate physics gradient by 50 again. The very large ratios partly reflect the VLB's weakening clean-signal gradient at high noise; they are not a recommendation to rescale losses.

Cosines are checkpoint/context/timestep dependent. In this probe, mid-noise all-mask gradients were usually mildly positive aligned, while t49 all-mask cosine averaged near −0.05 with 60% negative observations (10 motion/noise observations per arm). S7's previously reported negative rates arose from another measurement setup. The result supports H2 as a risk that depends on noise level, but does not prove that negative alignment causes generated failure. More importantly, even positive alignment cannot make the candidate high-noise gradient numerically safe.

Changing partial hybrid context to all-mask at t=0 changes gradient routes and slightly improves alignment in this small sample, but does not remove the noise-dependent scale rise. Arm B and C show broadly similar patterns, so the issue is not unique to endpoint physical training. Full per-motion and parameter-group tables are in `gradient_rows_{B,C}.json`; the compact table and plots are `gradient_summary.csv`, `gradient_timestep_summary.png`, and `parameter_group_cosines.png`.

## Phase B/C: physical gradient and root–foot coordination

The world-space trajectory identity is numerically verified (maximum mean-energy discrepancy `1.75e-9 m²`). Across fixed reference contact episodes, mean per-transition energies are:

| Condition | Root energy | Relative-foot energy | Twice cross-moment | World-foot energy | Cancellation efficiency |
|---|---:|---:|---:|---:|---:|
| Recorded | 0.000550 | 0.000543 | −0.001089 | 0.00000306 | 0.965 |
| AE | 0.000547 | 0.000551 | −0.001092 | 0.00000636 | 0.938 |
| Partial t0 | 0.000540 | 0.000554 | −0.001083 | 0.0000107 | 0.898 |
| All-mask t0 | 0.000540 | 0.000543 | −0.001065 | 0.0000173 | 0.878 |
| All-mask t24 | 0.000327 | 0.000477 | −0.000610 | 0.000195 | 0.417 |

Units are squared meters per transition. From t0 to t24, root energy falls ~39%, relative energy falls ~12%, yet the magnitude of the negative cross-moment falls ~43% and world-foot energy rises ~11.2×. Root-relative directional cosine weakens from about −0.89 to −0.49, and low-frequency residual rises strongly (about 9.6e−6 to 149e−6 m²). This favors insufficient cancellation / temporal coordination (H3) over simple root or limb amplitude excess. The estimator may lose the clean motion's specific coordination as noise rises; current data do not separate this from a model coordination defect.

The decomposition separates root translation from heading and limb/support-point movement and evaluates low/high-frequency bands and lag alignment. Lag does not reveal a strong delayed compensation pattern; the in-phase cancellation itself weakens. Contact-classifier changes may contribute, but fixed labels/geometry in denoising comparisons mean they cannot explain the t0→t24 change in this diagnostic. Generated MAR1 has only three eligible coherent B6 contact episodes among these five examples, so free-generation component statistics remain exploratory; MAR18 has 70 and is a useful reference, not a causal comparison.

Velocity NLL gradients act through decoded joint/support-point derivatives. Output-space and parameter-group gradients are provided, but this probe does not claim a causal decomposition of parameter updates into root/orientation/limb submodules: those outputs are coupled by the decoder and integrated root. Root/limb decomposition of measured motion is exact; componentwise parameter interventions remain untested.

## Phase D: estimator limitation

For t24/t40 reference-noised states, stochastic completions show growing between-completion variation and an important nonlinear averaging gap. Example stationary motion at t40: point-estimate transition residual 0.000207 m²; mean residual over 8 completed samples 0.001704 m²; residual at mean completed latent 0.000416 m²; deterministic DDIM 0.001853 m². Walking t40: corresponding values 0.000528, 0.001253, 0.000683, and 0.000858 m². Thus `R(E[Z0|Zt])` is not `E[R(Z0)|Zt]`; evaluating a nonlinear contact residual on a conditional point estimate can make it appear substantially more stationary than individual completions. Stochastic completion contact-speed SDs are 0.03–0.08 m/s in these four cases.

This supports H4: point-estimate residuals are a potentially inappropriate target at intermediate noise. It does not prove the stochastic completions are all valid or characterize the true posterior—the completion count and motion count are small. More samples / a calibrated conditional risk estimate are needed before translating this into a loss.

## Hypothesis assessment

| Hypothesis | Assessment | Evidence and limit |
|---|---|---|
| H1: t=0 hybrid support mismatch | **Partially supported, not principal** | Partial→all-mask t0 is significant but small against t0→t24 and t24→MAR1 changes. Existing all-mask experiments also constrain this. |
| H2: gradient direction conflict | **Partially supported / unresolved causality** | Current mature arms show timestep/context-sensitive cosines and extremely high candidate noisy-time gradient ratios; historical S7 negatives exist. Negative cosine is not itself harm, and no parameter update was made. |
| H3: temporal root–foot coordination | **Supported as proximate mechanism** | Exact identity shows cancellation weakens while both component energies fall; low-frequency world residual rises. Architectural origin vs estimator noise remains unresolved. |
| H4: nonlinear point-estimator uncertainty | **Partially supported** | Reverse completions demonstrate `R(mean)` differs materially from mean `R`; only 2 motions × 2 timesteps × 8 samples. |
| Token-wise factorization is principal cause | **Unresolved / not established** | Boundary analysis found no localized boundary signature; no architectural intervention here. |
| B6 contact state is principal cause | **Not supported as sole cause** | Fixed reference episodes still lose cancellation as t rises; free-gen contact states are not the only evaluation. Model uncertainty and contact ambiguity may contribute. |

## Decision: I0 / I1 / I2

- **I0:** retain as the controlled baseline. It is not adequate to solve free MAR1 motion, but the current evidence does not justify replacing its risk with the same t=0 point-estimate likelihood at many noise levels.
- **I1:** do not prioritize another all-mask endpoint-only run. At t=0 the context effect is measurable, yet much smaller than the noise/reverse-trajectory gap; prior partial/all-mask work already exists. It could serve as a control in a future matched training study, not the leading intervention.
- **I2:** **not justified now**. The exact proposed objective—same nonlinear B6 velocity penalty on a single `z0_hat` over multiple t—has unacceptably large candidate gradient ratios in the noisy region, mixed alignment, and questionable estimator semantics. No training runs were launched.

The smallest mathematically motivated next step is not a broad weight sweep. First define a conditional physical risk over completed clean-motion samples, e.g. estimate `E[R(Z0)|Zt]` (or a calibrated moment/score approximation), rather than applying `R` to the conditional point estimate. Validate that risk and its gradient variance on a broader matched panel. If that preflight succeeds, a narrow mid-noise band (start around t=20–30, exclude t≥40 until calibrated) is the only reasonable candidate for an I2-like controlled continuation, with explicit timestep probability correction and a fixed sequence-summed reduction. Choose its coefficient from the measured marginal VLB/physical gradient budget and report raw likelihood and MC-weighted gradients separately. This is a proposed prerequisite, not a training authorization or completed intervention.

For root–foot coordination, preserve the joint world-space residual. Separate root/limb losses would discard the cancellation term the measurements identify as failing. Explicitly test completion-level residual expectations before introducing PDF integration; the present report does not implement that methodology.

## What is and is not causal

Observed: as noise increases, fixed-reference decoded point estimates lose root–foot cancellation; generated MAR1 adds further slipping; high-noise physical gradients from the current residual can dominate the VLB; nonlinear point estimates differ from completed-sample risks. These are empirical facts on the stated panels.

Not established: that extending supervision to many timesteps repairs free generation; that gradient conflict causes the failure; that token-wise factorization is the cause; or that the B6 estimator is the principal bottleneck. No parameters were changed, so all optimization implications are first-order diagnostics only.

## Reproduction and artifacts

Run from repository root in the project's MARDM environment:

```bash
python experiments/from_scratch/scripts/run_noise_dependent_gradient_analysis.py --arm B --device cuda:0
python experiments/from_scratch/scripts/run_noise_dependent_gradient_analysis.py --arm C --device cuda:2
python experiments/from_scratch/scripts/summarize_physical_gradient_coordination.py
python experiments/from_scratch/scripts/analyze_root_foot_coordination.py
python experiments/from_scratch/scripts/analyze_denoising_estimator_uncertainty.py --device cuda:0
```

The gradient command reads existing checkpoint paths recorded in its script and writes only diagnostic outputs. Intermediate clean-motion estimates, full per-motion gradients, contact decomposition, completion samples, tables, and figures are saved under this directory. Seeds, motion IDs, timesteps, checkpoint totals, device and fixed supervision protocol are in machine-readable metadata. The estimators require the same mounted research data/checkpoints referenced in the scripts.
