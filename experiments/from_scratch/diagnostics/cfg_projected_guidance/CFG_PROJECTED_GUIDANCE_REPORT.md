# CFG degradation and constraint-projected guidance audit

## Status and scope

Inference-only audit on branch `research/cfg-projected-guidance`. No checkpoint was modified and no model was trained. The initial evidence snapshot and evaluator fix were pushed while the full panel was running. This report now includes the completed 256-item matched B/C screen, paired evaluation, animations, and the evidence-gated projection decision.

The prior 64-item CFG audit established a physics–text trade-off. The new six-scale, two-seed screen used all 256 immutable development items for the matched B/C models. Generation ran on physical RTX A6000 GPUs 0 and 2 using disjoint chunks. The merged manifest validates 104/104 model/scale/seed/chunk cells, eight bitwise CFG=1 replays, identical noise/order hashes within each seed/chunk, and SHA-256 hashes for every output file. Full physical and semantic evaluation ran on an RTX A6000. A four-motion smoke and the evaluator padding regression test passed. The completed evaluation contains 256 items across two seeds and seven categories (dancing 40, deliberate foot lift 32, jumping 40, other 32, stationary 24, walking 48, running 40). Raw generation tensors remain under `phase1_256/generations/` on the research server; per-item summaries, hashes, and aggregate metrics are versioned.

The Phase 3 sampler projection is **not justified by the evidence gate**. The available guidance effect is concentrated in early noisy states where contact assignments from decoded clean estimates are not verified physical labels. At the final clean state, conditional-to-CFG4.5 physical changes are tiny and inconsistent in sign. The local projection math works, but no evidence yet shows a sequence-level physical projection can be applied safely at the earlier stages where the generation divergence appears.

## Checkpoint audit

| Model | Checkpoint / weights | SHA-256 prefix | Parameterization | Matchedness |
|---|---|---|---|---|
| Native pretrained MARDM | Public MARDM-DDPM-XL, EMA, 191,500 updates | `142d99be16d0` | epsilon | Different training origin/objective from the endpoint arms |
| Arm A native MSE | Arm A EMA, 101,000 updates | `b8e8bc56fd08` | direct $z_0$ | Included in the completed 64-item audit; not part of the new full-panel matched contrast |
| Arm B VLB | Arm B EMA, 101,000 updates | `9eb626d6697d` | direct $z_0$ | Matched initialization and architecture with C |
| Arm C endpoint physics | Arm C EMA, 101,000 updates | `f7588cb6ebe1` | direct $z_0$ | Matched B initialization and schedule; adds endpoint velocity supervision |

The official epsilon model is included as a native-generation reference, not as a causal control for the B/C training contrast. The prior 64-item CFG audit also covered Arm A across the scale sweep; its checkpoint provenance is in `../cfg_origin/`. B versus C is the relevant matched physics-training comparison in the new 256-item screen. Raw weights are not added because this audit concerns native EMA inference.

## Existing population evidence (64-item screen)

The prior CFG origin audit used two matched seeds and exact Gaussian-noise replay on the 64-item immutable subset. At Arm C, CFG 4.5 minus CFG 1 increased Phase 8D contact motion speed by **8.36 cm/s** (source-cluster bootstrap 95% CI **[5.92, 11.14]**), low-frequency drift by **4.14 cm/s** **[1.93, 6.28]**, and high-frequency jitter by **0.136 cm** **[0.095, 0.179]**. Contact coverage fell **0.094** **[−0.133, −0.059]**. CLIP alignment and FID improved with increased guidance, so lowering CFG is a trade-off rather than a free physical correction.

At CFG 1, Arm C still measured 18.80 cm/s contact motion speed and 20.94 cm/s low-frequency drift on that subset; recorded and frozen-AE references were 12.73 and 13.79 cm/s contact motion speed. C versus matched B at CFG 1 modestly reduced contact speed (**−0.72 cm/s**, 95% CI **[−0.90, −0.55]**) and jitter (**−0.025 cm**, **[−0.036, −0.015]**), while drift difference was uncertain (**−0.45 cm/s**, **[−1.00, 0.19]**). Thus the training constraint leaves substantial intrinsic error and only partly attenuates it.

These estimates are from the earlier 64-item screen. The final 256-item analysis below supersedes them for scale response and checkpoint comparison.

## Completed 256-item matched CFG screen

The screen covers two seeds (712046, 712047), six CFG scales, B/C EMA checkpoints, 18 outer MAR passes, and 50 inner DDPM steps. Confidence intervals below use paired motion-level estimates with bootstrap resampling over 194 source-motion clusters. Recorded and frozen-AE trajectories provide reference distributions.

| Model / reference | CFG | Contact speed (cm/s) | Low-frequency drift (cm/s) | Jitter (cm) | Grounded coverage | Root speed (m/s) | CLIP alignment | FID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recorded | — | 10.34 | 13.17 | 0.363 | 0.819 | 0.402 | — | — |
| AE reconstruction | — | 11.02 | 13.60 | 0.384 | 0.821 | 0.402 | — | — |
| B VLB | 1.0 | 18.60 | 20.21 | 0.499 | 0.841 | 0.355 | 0.547 | 2.172 |
| B VLB | 2.0 | 22.76 | 22.98 | 0.546 | 0.793 | 0.400 | 0.622 | 0.895 |
| B VLB | 4.5 | 28.85 | 27.33 | 0.660 | 0.720 | 0.461 | 0.644 | 0.969 |
| C endpoint physics | 1.0 | 17.98 | 19.72 | 0.472 | 0.840 | 0.354 | 0.547 | 2.225 |
| C endpoint physics | 2.0 | 22.16 | 22.66 | 0.508 | 0.795 | 0.397 | 0.622 | 0.906 |
| C endpoint physics | 4.5 | 28.75 | 26.90 | 0.633 | 0.718 | 0.457 | 0.646 | 0.980 |

At Arm C, CFG 4.5 minus CFG 1 increased contact speed by **10.77 cm/s** (95% CI **[9.19, 12.51]**), drift by **7.18 cm/s** (**[5.64, 8.87]**), and jitter by **0.161 cm** (**[0.136, 0.188]**). Grounded coverage fell **0.122** (**[−0.143, −0.103]**). Arm B showed a similar dose response: +10.26 cm/s speed, +7.12 cm/s drift, +0.161 cm jitter, and −0.120 grounded coverage, with all four paired intervals excluding zero. CFG 4.5 also improved Arm C CLIP alignment (+0.098), matching distance (4.16 to 3.03), and R-precision (top-1 0.107 to 0.150; top-3 0.215 to 0.357). FID improved from 2.225 at CFG 1 to 0.906 at CFG 2, then was 0.980 at CFG 4.5. Diversity changed only slightly.

This is not explained by a collapse in generated movement at low CFG. Arm C root speed was 0.354 m/s at CFG 1, close to but below the 0.402 m/s references, and 0.397 m/s at CFG 2. Joint-pose amplitude was 0.063 m at CFG 1, 0.072 m at CFG 2, and 0.083 m at CFG 4.5, compared with 0.078 m for Recorded. Lowering CFG does reduce motion amplitude somewhat; however, even CFG 1 retains much greater foot speed, drift, and jitter than the references. CFG 2 recovers near-reference root speed and much of the semantic alignment, but still leaves substantial foot instability.

The contact geometry indicates both loss of support and faster movement during remaining support. At Arm C CFG 4.5 versus CFG 1, all-grounded horizontal speed increased **0.122 m/s** (**[0.103, 0.143]**), near-plane floating over 20 mm increased **0.134** (**[0.115, 0.155]**), and near-plane coverage at the 10 mm threshold fell from 0.688 to 0.542. Median clearance among near-plane points moved from −1.65 mm to −0.62 mm, while the fraction penetrating more than 5 mm among near-plane points fell from 0.274 to 0.221. Thus the main observed normal-direction change is reduced time near the support plane rather than deeper penetration. At 10 mm, near-plane horizontal speed rose from 0.239 to 0.388 m/s. Sensitivity summaries for 5, 10, 20, 40, and 60 mm thresholds are in the results JSON.

B6 assigns less probability to grounded and sticking states at high CFG and more to airborne and sliding states. Arm C grounded/airborne entropy increased only 0.014 nats, while conditional stick/slide entropy increased 0.027 nats; both remain low in absolute terms. Contact episodes shortened by 0.57 s and fragmentation increased by about 10.9 events/minute. Because B6's stick/slide distinction depends on horizontal speed, these probabilities are secondary evidence; the independent near-plane geometry and world-space velocity changes confirm the physical differences.

CFG degradation appears in every requested activity stratum. For Arm C, contact speed rose from 10.60 to 14.94 cm/s in stationary clips, 16.29 to 23.95 in walking, 31.83 to 49.54 in running, 16.66 to 30.48 in jumping, and 23.58 to 41.03 in dancing. The full panel also includes deliberate-foot-lift and other categories. Representative same-caption, same-duration synchronized comparisons are saved for walking, stationary, running with turning, leaping with turning, ballet pivot, and a shuffle-step control. Free generations are not assumed to have reference-phase alignment; the shuffle/pivot visuals are qualitative controls, not proof that B6 sliding labels are physically valid.

### Matched physics-training effect and interaction

At CFG 1, Arm C minus B reduced contact speed by **0.615 cm/s** (95% CI **[−0.744, −0.479]**), drift by **0.483 cm/s** (**[−0.758, −0.211]**), and jitter by **0.0264 cm** (**[−0.0339, −0.0198]**). Grounded coverage was unchanged. Root speed and pose amplitude changed negligibly. One countervailing metric is a 0.005 increase in the near-plane penetration-over-5-mm fraction (**[0.0032, 0.0067]**), so the endpoint physics arm does not improve every physical measure.

At CFG 4.5, C minus B contact-speed and drift intervals include zero (−0.098 cm/s **[−0.826, 1.064]**; −0.428 cm/s **[−1.590, 0.825]**), while jitter remains lower by 0.0267 cm (**[−0.0373, −0.0158]**). The difference-in-differences interaction at CFG 4.5 also includes zero for speed (+0.517 cm/s **[−0.218, 1.710]**), drift (+0.055 cm/s **[−1.159, 1.345]**), and jitter (−0.0003 cm **[−0.0124, 0.0123]**). The large CFG degradation therefore occurs in both arms; the screen does not establish that endpoint-velocity training changes the CFG sensitivity itself. It does show that its modest speed/drift advantage at CFG 1 is no longer distinguishable at CFG 4.5.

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

No projected-guidance sampler pilot was run. The 256-item screen confirms substantial CFG-associated degradation, but the branch analysis does not establish a trustworthy contact active set at the noisy sampler stages where the largest branch changes appear. At the final clean step, the physical loss change along the CFG ray is tiny and mixed in sign. The damped local Jacobian can remove measured first-order sensitivity in four examples, but that is not evidence of a sequence-level physical gain. Projection remains unjustified because the target constraint is unreliable at the stages where CFG-induced trajectory divergence emerges, not because the population CFG effect is small.

The next experiment should test a bounded **per-stage CFG schedule** on the 256-item panel, with the same noise replay and no physical correction. This tests whether reducing guidance early while retaining stronger late text guidance recovers physical consistency. If that gives a Pareto gain, expand matched branch predictions across motions and validate contact-target trust before revisiting explicit projection.

The following user-requested Phase 3 comparisons are consequently not applicable in this audit: APG versus projection at generation scale, single versus iterative nonlinear endpoint projection, solver overhead/fallback rates, and full-panel animations for projected outputs. The report does not claim a projection method succeeded.

## Answers to the research questions

1. **Does CFG 1 eliminate sliding?** No. Arm C at CFG 1 has 17.98 cm/s contact speed, 19.72 cm/s low-frequency drift, and 0.472 cm jitter, compared with 10.34, 13.17, and 0.363 for Recorded motion. The AE reconstruction is also substantially better at 11.02, 13.60, and 0.384.
2. **How much does endpoint physics training reduce intrinsic error?** At CFG 1, matched C minus B reduces speed by 0.615 cm/s, drift by 0.483 cm/s, and jitter by 0.0264 cm, with paired intervals excluding zero. It does not eliminate the larger residual error; coverage and root speed are effectively unchanged, and the near-plane penetration tail is slightly higher in C.
3. **How much extra degradation is associated with CFG?** On Arm C, CFG 4.5 minus CFG 1 adds 10.77 cm/s contact speed, 7.18 cm/s drift, and 0.161 cm jitter, and removes 12.2 percentage points of grounded coverage. Arm B shows a similar response.
4. **Is the mechanism first-order or nonlinear?** The late clean-state physical loss changes only −0.00076 to +0.00103 along CFG 1→4.5 in four examples, with mixed signs. Larger effects appear in early high-noise clean estimates, whose decoded contact assignments are not verified physical labels. Nonlinear extrapolation and sampling/remasking accumulation remain plausible, but the evidence does not isolate either as causal.
5. **Is constraint-sensitive guidance energy substantial?** At the sampled final step, the damped local normal component is 0.0004%–0.364% of total guidance energy and removes over 99.98% of measured linearized residual sensitivity. This is a four-example local calculation; it does not show a useful population-level projection direction.
6. **Does APG target the physical directions?** Not in the available four examples. Its parallel and orthogonal components have near-zero or inconsistent alignment with the explicit physical normal component. This is too small a sample for a population conclusion.
7. **Does iterative projection outperform simpler CFG reduction?** Not tested. The evidence gate rejected a sampler projection pilot because the high-noise active contact set is untrusted. Lower CFG improves physical metrics but trades away some text alignment; no projection result is claimed.
8. **Can motion quality and alignment be preserved?** Increasing CFG improves CLIP alignment and R-precision, while worsening contact speed, drift, jitter, support coverage, acceleration, jerk, and bone-length consistency. CFG 2 brings Arm C root speed close to the reference and improves FID/CLIP over CFG 1, but foot errors remain high. This is a measurable Pareto trade-off, not a successful physical correction.
9. **Why might endpoint improvements transfer poorly to free generation?** The result is consistent with a mismatch: endpoint supervision acts on a clean reconstruction with reference context, while native CFG modifies denoiser predictions along the noisy, iteratively remasked path. The branch data show small late-step physical changes and larger early-stage prediction changes. This supports a transfer-mismatch hypothesis but does not prove causality.
10. **What physical problems remain?** Excessive tangential movement and low-frequency drift remain even at CFG 1; stronger CFG also produces less near-plane time, shorter and more fragmented support episodes, larger airborne occupancy, and more high-frequency jitter. Normal penetration is not the dominant high-CFG change in this panel.
11. **Is more training justified now?** No. First test the bounded per-stage guidance schedule. If substantial CFG-1 error remains after that inference study, future training should target intrinsic contact speed/drift while checking robustness on noisy intermediate states and guided predictions. This audit does not specify or train a new loss.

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

### Execution and artifact details

Before the full panel run, a four-motion smoke exercised all 26 cells (official CFG=1 replay source plus B/C at six scales and two seeds). The generation manifest verified bitwise equality between each captured and replayed CFG=1 latent sequence for both seeds, and matched token-order and noise-bank hashes within each seed. The GPU evaluator completed physical and semantic scoring; the only failure was a plotting helper that still expected the official model in the narrowed B/C screen. That helper was corrected and the cached smoke report and Pareto plot then completed. Smoke metrics are a software-path check, not scientific evidence.

The completed generation used 104/104 model, scale, seed, and chunk cells across two physical NVIDIA RTX A6000 GPUs (0 and 2); all eight CFG=1 replay checks were bitwise exact. The manifest records noise and token-order hashes, per-cell duration, and SHA-256 for each generated chunk. Full-panel physical and semantic evaluation ran on an RTX A6000. Large compressed generation arrays (latents and decoded motions) are preserved on the research server under `phase1_256/generations/` and excluded from Git by the existing ignore rule. The versioned deliverables include the manifest, aggregate and per-motion metrics, paired deltas, scripts, report, plots, and six synchronized GIF comparisons.

An earlier, broader partial 256-item attempt is retained separately under `phase1_256_partial_screen/`; its seven output cells are not included in the matched B/C analysis. The final run uses one common panel chunking, two seeds, six scales, and the official model only as a reproducible source of CFG=1 noise banks. The native official model's CFG dose response remains documented from its completed two-seed 64-item audit. The full-screen manifest and result files are under `phase1_256/`; the representative animation index is `representatives/cfg_comparison_animation_manifest.json`.
