# CFG degradation and constraint-projected guidance audit

## Status and scope

Inference-only audit on branch `research/cfg-projected-guidance`. No checkpoint was modified and no model was trained. This first pushed snapshot is preliminary: it contains the completed 64-item evidence, local guidance-geometry analysis, checks, scripts, and partial-run provenance. The 256-item B/C generation is still running on two A6000s; full-panel metrics and conclusion updates will follow in a later commit.

The previous matched CFG study on the immutable 64-item subset established a strong physics–text trade-off. This report adds a reproducible six-scale screen on the immutable 256-item development panel. Full-panel generation is running as two disjoint chunk workers on physical RTX A6000 GPUs 0 and 2, with separate output directories and manifests; a merge script consolidates and validates them into `phase1_256/`. The evaluator will run after the last chunk is saved. The completed four-motion, two-seed smoke screen verified noise/token replay and the evaluator path; a plotting helper bug was corrected and the cached smoke evaluation and Pareto plot then completed.

The Phase 3 sampler projection is **not justified by the evidence gate**. The available guidance effect is concentrated in early noisy states where contact assignments from decoded clean estimates are not verified physical labels. At the final clean state, conditional-to-CFG4.5 physical changes are tiny and inconsistent in sign. The local projection math works, but no evidence yet shows a sequence-level physical projection can be applied safely at the earlier stages where the generation divergence appears.

## Checkpoint audit

| Model | Checkpoint / weights | SHA-256 prefix | Parameterization | Matchedness |
|---|---|---|---|---|
| Native pretrained MARDM | Public MARDM-DDPM-XL, EMA, 191,500 updates | `142d99be16d0` | epsilon | Different training origin/objective from the endpoint arms |
| Arm A native MSE | Arm A EMA, 101,000 updates | `b8e8bc56fd08` | direct $z_0$ | Included in the completed 64-item audit; not part of the new full-panel matched contrast |
| Arm B VLB | Arm B EMA, 101,000 updates | `9eb626d6697d` | direct $z_0$ | Matched initialization and architecture with C |
| Arm C endpoint physics | Arm C EMA, 101,000 updates | `f7588cb6ebe1` | direct $z_0$ | Matched B initialization and schedule; adds endpoint velocity supervision |

The official epsilon model is included as a native-generation reference, not as a causal control for the B/C training contrast. The prior 64-item CFG audit also covered Arm A across the scale sweep; its detailed results and checkpoint provenance are retained in `evidence/`. B versus C is the relevant matched physics-training comparison in the new 256-item screen. Raw weights are not added to the sweep because the requested question concerns native EMA inference and the existing dose-response audit found no reason to expand the factorial.

## Existing population evidence (64-item screen)

The prior CFG origin audit used two matched seeds and exact Gaussian-noise replay on the 64-item immutable subset. At Arm C, CFG 4.5 minus CFG 1 increased Phase 8D contact motion speed by **8.36 cm/s** (source-cluster bootstrap 95% CI **[5.92, 11.14]**), low-frequency drift by **4.14 cm/s** **[1.93, 6.28]**, and high-frequency jitter by **0.136 cm** **[0.095, 0.179]**. Contact coverage fell **0.094** **[−0.133, −0.059]**. CLIP alignment and FID improved with increased guidance, so lowering CFG is a trade-off rather than a free physical correction.

At CFG 1, Arm C still measured 18.80 cm/s contact motion speed and 20.94 cm/s low-frequency drift on that subset; recorded and frozen-AE references were 12.73 and 13.79 cm/s contact motion speed. C versus matched B at CFG 1 modestly reduced contact speed (**−0.72 cm/s**, 95% CI **[−0.90, −0.55]**) and jitter (**−0.025 cm**, **[−0.036, −0.015]**), while drift difference was uncertain (**−0.45 cm/s**, **[−1.00, 0.19]**). Thus the training constraint leaves substantial intrinsic error and only partly attenuates it.

These estimates are from the earlier 64-item screen. The final 256-item analysis below supersedes them for scale response and checkpoint comparison.

## Mathematical and implementation checks

The current `MARDM.forward_with_CFG` computes conditional and force-masked MAR predictions from the same noisy state and same latent context. Force masking zeros the text condition; the MAR context, positions, and padding remain shared. The current model does not receive separate explicit geometry/contact conditioning inputs. The inner DDPM head then applies CFG to its selected-token prediction. For direct-$z_0$ models,

\[
z_w=z_u+w(z_c-z_u)=z_c+(w-1)(z_c-z_u).
\]

For epsilon models the fixed-$x_t,t$ transform from epsilon to clean latent is affine, so it commutes with CFG. The earlier audit verified the conversion numerically over 60 float32/float64 cases; maximum discrepancy was $3.82\times10^{-6}$. Therefore epsilon-versus-$z_0$ algebra alone does not explain the observed difference, though the learned conditional and unconditional functions come from different training histories.

The existing tracked `../cfg_origin/branch_latent_components.npz` contains **4,224 paired selected-token observations**, their complete 4×49×512 latent contexts, masks, and paired clean predictions. These correspond to two models, two contexts (recorded and native-generated), four MAR passes, three inner DDPM states, and four representative motions. They are observations within four motions, not 4,224 independent motion samples.

## Phase 2: guidance geometry

### Stage dependence

On the Arm C native-generated context, the paired fixed-contact RMS-speed difference (CFG 4.5 minus CFG 1) across the four representatives was approximately:

| MAR pass | DDPM reverse index 0 (high noise, $t=49$) | index 24 ($t=25$) | index 49 (clean, $t=0$) |
|---:|---:|---:|---:|
| 1 | +0.854 m/s | +0.131 m/s | +0.040 m/s |
| 4 | +0.917 m/s | −0.073 m/s | −0.041 m/s |
| 8 | +0.137 m/s | +0.052 m/s | +0.004 m/s |
| 18 | +0.009 m/s | +0.008 m/s | approximately 0 |

The high-noise values measure changes in a decoded *clean estimate*, not verified physical motion. Large high-noise changes therefore identify guidance sensitivity but cannot be treated as reliable contact violations. In the late native generated context, conditional/unconditional B6 state disagreement was very small: at pass 18 and $t=0$, state posterior total variation was 0.0007–0.0036 across the four examples, with at most 1.0% argmax disagreement. That does not support ambiguous grounded-versus-airborne classification as the main late-step mechanism.

### Fixed-contact local derivatives

The local derivative preflight used the complete decoded conditional sequence at MAR pass 18, DDPM timestep 0. B6 coherent paths, support levels, and geometry were inferred once from the conditional sequence and held fixed along $z(\alpha)=z_c+\alpha(z_c-z_u)$. Active PAD sticking states 1/3 and TOE_TIP sticking state 5 contributed signed clearance and horizontal displacement residuals. Both residual families were divided by 2 cm for an exploratory local loss; this is not a calibrated likelihood.

The calculation used float64 evaluation of the frozen float32 AE weights. JVPs matched central finite differences over alpha steps 0.005, 0.01, 0.02, and 0.05, with relative residual-derivative errors below 1.2%. The directional loss derivative had mixed signs across the four examples. From CFG 1 to CFG 4.5, the actual normalized local loss changed by only **−0.00076 to +0.00103**. The quadratic approximation at alpha 3.5 closely matched the actual local loss for these cases, with no evidence of a large final-step nonlinear blow-up.

An explicit small Jacobian was formed over each example's active residual coordinates. A damped solve $(JJ^T+\lambda I)u=Jd$ used $\lambda=10^{-4}\,\mathrm{tr}(JJ^T)/m$ and reached relative linear-solve residual below $3\times10^{-16}$. The damped normal component contained 0.0004%–0.364% of total guidance energy while reducing the linearized residual sensitivity $\|Jd\|$ by more than 99.98%. This shows that a small latent correction can remove the *measured local first-order sensitivity*. It does not show that those changes materially improve a generated sequence.

The APG parallel component had near-zero cosine with the physical normal component (−0.020 to +0.005 across the four examples); APG's orthogonal component also showed no consistent alignment (cosines −0.002 to +0.064). This sample suggests that APG's decomposition relative to the conditional prediction does not isolate the physical constraint-sensitive direction. The four cases are not a population conclusion.

### Hypothesis assessment

| Hypothesis | Evidence | Assessment |
|---|---|---|
| H1: intrinsic conditional physical error | CFG 1 remains substantially worse than Recorded/AE; C modestly improves contact speed/jitter over B but leaves high drift | Supported; CFG does not explain all slipping |
| H2: first-order guidance error | Final clean-state $Jd$ is small; scalar loss slope varies in sign; high-noise branch changes are larger but their physical semantics are unreliable | Not established as the dominant mechanism |
| H3: nonlinear CFG extrapolation | Final-state loss curves at four examples are close to a quadratic approximation through alpha 3.5; other pooled decoded features show some nonlinear residual response, mainly at high noise | Possible in high-noise estimates; insufficient to motivate physical projection |
| H4: contact-state incompatibility | Very low conditional/unconditional state disagreement at late generated state; full-generation state occupancy changes with CFG | Not the leading late-step explanation; timing/state changes may still contribute earlier |
| H5: sampling/remasking accumulation | Population CFG degradation is clear, while local final-step changes are tiny and high-noise branch estimates are sensitive | Consistent with path dependence across denoising/remasking, but not causal evidence |

The free-generation physical evaluation uses contact states inferred on each generated motion and B6-independent world-space regional geometry. Framewise reference contact masks are **not** applied to caption-matched free generations: their frames have no temporal correspondence to the recorded reference, so such a mask would be misleading. Fixed active masks are used for paired local branch diagnostics where conditional/unconditional predictions share the same complete sequence context.

## Phase 3 gate

No projected-guidance sampler pilot was run. CFG-induced final-generation degradation is real, and a damped Jacobian projection can remove local $Jd$ in four examples. But the physical loss change at the last denoising step is tiny, the local slope is activity-dependent, and the strongest branch effects occur at high noise where decoded contact assignments are not trusted. The analysis therefore does not establish that sequence-level contact projection at the relevant sampler stages has a stable constraint set. A pilot would risk enforcing a proxy contact state on noisy, semantically unfinished motion.

The simpler next experiment is a bounded **per-stage CFG schedule** on the 256-item panel, with the same noise replay and no physical correction. It can test whether reducing guidance early while retaining stronger late text guidance recovers physical consistency. If that shows a real Pareto gain, capture branch predictions across more motions and validate contact-target trust before revisiting explicit projection.

The following user-requested Phase 3 comparisons are consequently not applicable in this audit: APG versus projection at generation scale, single versus iterative nonlinear endpoint projection, solver overhead/fallback rates, and full-panel animations for projected outputs. The report does not claim a projection method succeeded.

## Literature context

- CFG manifold projection for flow matching frames iterative guidance as projection onto a model-defined prediction-gap manifold; that set differs from the explicit foot-contact residual set used here ([Cai et al., 2026](https://arxiv.org/abs/2601.21892)).
- Projected diffusion models formulate constrained sampling as repeated constrained optimization, including physical motion examples ([Christopher et al., 2024](https://arxiv.org/abs/2402.03559)).
- Trust Sampling takes multiple proxy-constraint steps while limiting updates according to uncertainty and a learned state manifold ([Huang et al., NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/hash/aa8164b8a8e484fe31885657fea14997-Abstract-Conference.html)).
- PhysDiff feeds simulator-projected motion back into diffusion, but relies on a physics-based character controller/simulator rather than this frozen kinematic AE/B6 proxy ([Yuan et al., ICCV 2023](https://arxiv.org/abs/2212.02500)).
- APG decomposes guidance parallel/orthogonal to the conditional prediction and targets image oversaturation; it does not project explicit physical residuals ([Sadat et al., ICLR 2025](https://arxiv.org/abs/2410.02416)).

These methods establish that iterative projection is not novel. Their projection targets and trust assumptions are not directly transferable to the current nested, token-wise MARDM DDPM sampler.

## Artifacts and reproducibility

- 256-item generation script: `experiments/from_scratch/scripts/run_cfg_projected_guidance_phase1.py`
- Multi-GPU chunk merge and replay validation: `experiments/from_scratch/scripts/merge_cfg_projected_guidance_workers.py`
- Synchronized CFG 1 versus CFG 4.5 visualizations: `experiments/from_scratch/scripts/render_cfg_projected_guidance_comparisons.py`
- Evaluation chunk-padding regression check: `experiments/from_scratch/scripts/test_cfg_eval_chunk_padding.py`
- 256-item evaluator: `experiments/from_scratch/scripts/eval_cfg_projected_guidance_phase1.py`
- Local Jacobian/alpha analysis: `experiments/from_scratch/scripts/cfg_constraint_local_derivative.py`
- Saved branch and population evidence reused from the prior audit: `../cfg_origin/`
- Synthetic mathematical checks: `synthetic_math_checks.json`
- Local derivative and damped APG decomposition: `local_derivative_preflight.json`
- Stage response figure: `cfg_branch_stage_sensitivity.png`
- Final-clean local alpha figure: `local_contact_loss_guidance_trajectory.png`
- Prior population CFG physical/semantic plots: `cfg_physical_dose_response.png`, `cfg_semantic_dose_response.png`
- Generation outputs (latents, decoded physical and evaluation-normalized motions), hashes, panel IDs, replay parity, and device: `phase1_256/`
- Paired source-motion deltas and bootstrap factorial summary: `phase1_256/paired_motion_deltas.csv.gz`, `phase1_256/factorial_comparison_summary.csv`

All evaluation data are from the development panel; no test partition was read. Generation uses the existing frozen AE, frozen B6, native sampler, native DDPM schedule, 18 outer MAR iterations, 50 inner DDPM steps, and matched Gaussian-noise replay.

### Smoke and execution details

Before the full panel run, a four-motion smoke exercised all 26 cells (official CFG=1 replay source plus B/C at six scales and two seeds). The generation manifest verified bitwise equality between each captured and replayed CFG=1 latent sequence for both seeds, and matched token-order and noise-bank hashes within each seed. The GPU evaluator completed physical and semantic scoring; the only failure was a plotting helper that still expected the official model in the narrowed B/C screen. That helper was corrected and the cached smoke report and Pareto plot then completed. Smoke metrics are a software-path check, not scientific evidence.

The full panel artifacts are written incrementally, so an interrupted run can resume. Large compressed generation arrays (latents and decoded motions) are preserved on the research server under `phase1_256/generations/`; the existing repository ignore rule excludes generation payloads from Git. The manifest, evaluation tables, scripts, plots, and report are the versioned deliverables. Initial single-GPU measurements took 98 seconds for official-model CFG=1 and 50 seconds for Arm B CFG=1; higher guidance takes longer. The remaining chunks are split evenly across physical GPUs 0 and 2, and the merger records both devices and exact per-cell timings.

An earlier, broader partial 256-item attempt is retained separately under `phase1_256_partial_screen/`; its seven output cells are not included in the matched B/C analysis. The final run uses one common panel chunking, two seeds, six scales, and the official model only as a reproducible source of CFG=1 noise banks. The native official model's CFG dose response remains documented from its completed two-seed 64-item audit.
