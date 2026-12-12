# PhysMARD: MAR-Free Physical Supervision Diagnostic

**Scope.** Inference-only audit of why Arm C's existing foot-contact velocity supervision does not transfer to physically consistent native MAR=1 generation. No model training, fine-tuning, checkpoint edits, geometric correction, IK, or physics-guided denoising were performed. The main checkpoint was the Arm C EMA artifact `arm_C_96500/latest.tar` (stored `total_it=101000`). GPU probes ran on four NVIDIA RTX A6000 devices. New high-level evidence is in this directory; the scripts are in `experiments/from_scratch/scripts/`.

## Findings in brief

The strongest result is a **distribution mismatch**: physical supervision is applied only to near-clean (`t=0`) predictions embedded in a hybrid sequence with clean reference context, whereas MAR=1 generation starts with every valid token masked, predicts all tokens, and passes them through the complete reverse DDPM chain. On a matched 32-motion subset, all-masked near-clean prediction was only modestly worse than training-like partial context; intermediate-noise all-masked prediction was much worse; final native MAR=1 was worse again. Four instrumented reverse trajectories show physical errors growing through denoising, but their sample size and held-fixed terminal B6 contact labels make them diagnostic illustrations, not population or causal evidence.

Boundary analysis found no reproducible latent-token boundary spike. Frozen latent correction can lower its own fixed contact objective substantially, but independently measured near-ground speed improves much less and pose/latent distortion can be material. Taken together, these results do **not** justify saying that the Transformer or token-wise diffusion head is the sole cause. They do justify testing whether the existing physical term needs to supervise coherent, all-token predictions across the noise/context conditions encountered at sampling.

## 1. Prior evidence audit

| Existing evidence | What it establishes | What remains open | Artifact |
|---|---|---|---|
| Frozen AE preserves high-quality motion; physical metrics have an AE reconstruction floor | Decoder and latent representation are not globally incapable of representing good motion; physical targets must account for AE error | Whether the denoiser retains this quality in all-mask generation | `CONTACT_REGIME_ENDPOINT_SUPERVISION_AUDIT.md`; `diagnostics/phase8d_trajectories/phase8d_trajectory_analysis.md` |
| Endpoint velocity likelihood reduces jitter more than sustained drift | Local temporal regularization alone does not explain/remove persistent slip | Whether it is optimized on the wrong context/noise distribution | `phase8c_duration_velocity.md`; `diagnostics/flat_foot_sliding/REPORT.md` |
| Independent spatial anchoring amplifies gradients through cumulative root integration | Strong anchor objectives are poorly conditioned; Phase 8A corrected root-channel gradient norm was about 65.94 vs 1.23 for velocity (about 53.6x), dominated by long episodes | Whether an all-token denoising-aligned constraint can work without that pathology | `phase8a_anchor_audit.md`; `diagnostics/phase9_anchoring/phase9_anchoring_report.md` |
| Inverse-duration/AR(1), duration-conditioned velocity, B6 sticking and contact reinterpretation did not solve free-generation drift | Reweighting existing tangential constraints or reinterpreting contact has not solved persistent slipping | Why supervision fails to transfer | `phase8c_duration_velocity.md`; `diagnostics/flat_foot_sliding/REPORT.md` |
| Phase 9 decoded-space correction can lower speed but distorts motion; recorded negative controls are also changed | An optimizer can satisfy a stationarity proxy by altering legitimate motion; not a viable evidence of learned physical generation | Whether the latent-space generator can correct under fixed labels without gaming | `diagnostics/phase9_anchoring/phase9_anchoring_report.md` |
| Phase 10A tested 25/50/75% masked contexts using clean reference context, not fully all-masked generation | Imperfect partial context alone was studied; full MAR=1 context mismatch was not | All-masked near-clean and noisy contexts | `diagnostics/phase10a_validation/endpoint_context_sensitivity.json` |
| MAR/CFG ablation found MAR=1, CFG=1 substantially worse than MAR=18, CFG=1 | Iterative MAR improves this checkpoint's physical outcomes even without CFG extrapolation | What happens to the physical estimate during reverse DDPM and why endpoint supervision does not transfer | `diagnostics/mar_cfg_ablation/MAR_CFG_ABLATION_REPORT.md` |

The historical gradient diagnostics are not silently generalized: they were endpoint training-batch gradients. This task did not produce matched **parameter-gradient** comparisons under C1/C2/C3 all-mask/noise probes. That comparison remains unresolved.

## 2. Implementation audit

The machine-readable audit is `implementation_audit.json`. Key source locations:

* `models/endpoint_reconstruction.py:405-417` and `models/MARDM.py:154-166`: training samples one cosine-schedule MAR mask fraction for each sequence. Of selected masked tokens, approximately 10% are random latent replacements; 88% of the remaining selected tokens become mask tokens. Thus the selected set is about 10% random, 79.2% mask token and 10.8% still-clean reference latent; unselected valid tokens stay clean reference latents.
* `experiments/from_scratch/scripts/train_run.py:302-329` and `models/endpoint_reconstruction.py:419-445`: timestep is a single scalar per sequence, shared by all tokens. Endpoint sequences have `t=0`; other sequences sample `t=1..T-1`. `q_sample` uses independent Gaussian noise per token/dimension.
* `models/endpoint_reconstruction.py:459-501`: physical loss is restricted to endpoint `t=0`. The decoded latent is `z_coherent = where(MAR_mask, pred_x0, clean_reference_target)`, with padding zeroed. So the physical loss sees predicted masked positions combined with exact clean reference context at visible positions, not a fully predicted sequence. Predicted latents retain gradients; reference targets, B6 episodes and geometry are fixed. The physical loss receives endpoint Monte Carlo weighting and is included in `(mean VLB + mean physical NLL)/norm_scale`.
* `models/MARDM.py:211-279`: generation initializes every valid token to mask latent and excludes padding. At `timesteps=1`, the only outer MAR iteration selects every valid token. Text and positional conditioning remain active. This is one outer MAR iteration containing the complete 50-call inner DDPM process; these counts are distinct.
* `models/MARDM.py:176-207`: at CFG=1, only the conditional Transformer path is run; there is no unconditional batch concatenation/splitting or guidance extrapolation. `DiffMLPs.sample` receives `cfg=1`.
* The MAR Transformer forms a sequence-level context. The DDPM head receives each flattened token and its corresponding context vector independently; it does not exchange updated latent predictions between tokens during the inner loop. Thus there is cross-token conditioning, but not a jointly updated sequence denoiser.
* `models/AE.py:39-41, 73-95, 98-109, 151-170`: the AE downsamples by 4 and decodes through two 2x nearest upsampling stages. Four frames per token is a nominal alignment; dilated residual convolutions at multiple scales make frame dependencies overlap broadly. A decoded frame boundary is not an isolated latent boundary.

The discrepancy is consequently more specific than “training uses MAR, inference does not”: physical reconstruction is trained at one near-clean noise level, on a partially observed context and a hybrid decoded sequence; primary MAR=1 inference uses all-mask context and every token is generated through all reverse-noise steps.

## 3. New diagnostics

### A. Latent-token boundary analysis

The 64-item panel includes Recorded, AE reconstruction, Baseline MARDM CFG=1, PhysMARD C MAR=1 CFG=1, PhysMARD C MAR=18 CFG=1, and PhysMARD B MAR=18 CFG=1. Boundaries were defined on decoded transitions at frame indices divisible by 4, with phase-shifted boundaries 1/2/3 as controls. B6 posterior/contact region and coherent geometry were used per sequence; metrics include sticking/ground speed, low-frequency drift, high-frequency jitter, root and root-relative speed, cancellation fraction, episode measures, and source-cluster bootstrap intervals. See `boundary_analysis.json` and `latent_boundary_effects.png`.

For PhysMARD C MAR=1, the phase-0 boundary-minus-interior sticking speed was −0.0244 m/s (95% CI −0.0509 to 0.0023); low-frequency speed difference was −0.0004 m/s (CI −0.0032 to 0.0016); jitter difference was −0.0245 cm (CI −0.0673 to 0.0017). MAR=18 C and B had similarly small, non-significant phase-0 sticking differences (−0.0114 and −0.0122 m/s). Shifted phases fluctuate by amounts comparable to or larger than phase 0. Therefore these data do not support a localized boundary defect. They do not prove that token-wise factorization is harmless: decoder overlap, sample size, and B6's speed-dependent stick/slide distinction limit interpretation.

### B. Frozen latent-only physical optimization

Four examples (stationary, walking, jumping, dancing) were examined from MAR=1 CFG=1 outputs and their Recorded AE reconstructions. Model and AE were frozen; only latent tensors were optimized for 24 Adam steps. Fixed contact memberships, support regions, and geometry were held throughout. The two masks were B6 MAP sticking and a B6-independent initial 20 mm/vertical-speed near-ground episode definition. No force-plate or externally verified contact labels exist in this panel; B6 reference labels are teacher proxies, not physical ground truth. This is an exploratory n=4 diagnostic, not a population estimate. See `latent_optimization_results.json`, `latent_optimization_representatives.npz`, and `latent_optimization_tradeoff.png`.

At physical strength=1 and latent regularization=1, generated-motion geometric-mask optimization lowered its fixed-mask contact speed from 0.476 m/s (no optimization) to 0.041 m/s (velocity), 0.055 m/s (anchor), or 0.036 m/s (combined). Independently recomputed near-20-mm speed moved only from 0.672 m/s to 0.561, 0.563, and 0.559 m/s, respectively; coverage stayed near 0.77. Joint MPJPE-from-initial was 2.9–3.4 cm and relative latent displacement 14–18%. The selected generated examples had zero eligible B6 MAP sticking episodes, so there is no learned-sticking fixed-mask optimization result for them. On Recorded AE geometric masks, near-ground speed decreased but joint MPJPE-from-initial was about 9–10 cm, a strong negative-control distortion. This supports objective gaming / contact-definition mismatch and shows frozen latents can make correction costly; it does not isolate which is primary.

### C. Context and noise probes without updates

On 32 matched motions, the frozen Arm C EMA generated C1 training-like partial-context near-clean denoising, C2 all-mask near-clean denoising, and C3 all-mask `t=24` denoising. The matched C0 Recorded-latent AE reconstruction and saved native MAR=1 (C5) and MAR=18 (C6) outputs were included; no new generation replaced those saved outputs. Reported means use identical physical evaluation machinery. Paired mean deltas are in `context_probe_results.json` (no bootstrap intervals were saved for these contrasts).

| Condition | Contact speed (cm/s) | Low-frequency drift (cm/s) | Jitter (cm) | Root speed (m/s) | Joint accel. (m/s²) |
|---|---:|---:|---:|---:|---:|
| C0 Recorded latent → AE | 13.97 | 16.71 | 0.433 | 0.385 | 3.095 |
| C1 partial clean context, t=0 | 14.87 | 18.19 | 0.461 | 0.382 | 3.052 |
| C2 all-mask context, t=0 | 15.78 | 18.22 | 0.487 | 0.382 | 3.063 |
| C3 all-mask context, t=24 | 30.88 | 27.59 | 0.744 | 0.316 | 3.173 |
| C5 native MAR=1 CFG=1 | 50.70 | 43.19 | 1.104 | 0.306 | 5.712 |
| C6 native MAR=18 CFG=1 | 19.21 | 21.35 | 0.478 | 0.325 | 2.696 |

C2 minus C1 was +0.90 cm/s contact speed, +0.03 cm/s drift, +0.026 cm jitter: full-mask context at `t=0` alone is a modest change. C3 minus C0 was +16.91 cm/s, +10.88 cm/s, +0.311 cm. Native MAR=1 minus C0 was +36.73 cm/s, +26.48 cm/s, +0.671 cm. These comparisons support a strong noise/path and generation-context gap; they do not isolate causal contributions because C1/C2/C3 are denoising probes while C5/C6 are full generation and MAR=18 changes context over iterations. The saved plot is `context_probe_physics.png`; decoded motion arrays are `context_probe_motions.npz`.

### D. Reverse DDPM trajectory

Four native Arm C EMA MAR=1 CFG=1 runs (stationary, walking, jumping, dancing) captured all 50 direct-x0 estimates and decoded each estimate. Each per-motion `.npz`, `.json`, and `.png` is saved under `ddpm_trajectory/`, with a combined `progression_summary.json` and `progression_summary.png`. Four A6000 devices were used concurrently, one independent motion process per GPU. These runs used reproducible but per-motion seeds and did not alter the sampling algorithm.

Across the four examples, mean grounded speed under the terminal generated B6 path rose from 0.167 m/s at the highest-noise estimate to 0.505 m/s by the penultimate sampled estimate and 0.508 m/s at the clean endpoint. Mean jitter rose from approximately 0.088 cm to 1.31 cm; joint acceleration rose from about 0.51 to 6.13 m/s². Per-motion curves mostly show errors accumulating during reverse denoising. Walking already has high grounded speed at the highest-noise estimate, so denoising is not the sole source. Crucial limitation: terminal B6 state/region is frozen and applied to earlier estimates where it is not a verified contact label. Four examples cannot establish a population trend or causation.

## 4. Hypothesis assessment

| Hypothesis | Assessment | Evidence and limit |
|---|---|---|
| Physical constraint is not sufficiently learned | **Partially supported** | Native MAR=1 retains large physical error; endpoint physical term is only imposed at `t=0` on hybrid sequences. But near-clean all-mask error is modest relative to partial context, and we did not measure matched model-parameter gradients across contexts. |
| Constraint is learned only with partially observed temporal context | **Contradicted as the sole explanation** | C2 all-mask `t=0` is only modestly worse than C1; full-mask mismatch alone is too small to explain the final MAR=1 gap. |
| Independent latent-token denoising prevents adequate coordination | **Partially supported / unresolved causally** | Code confirms the diffusion head has per-token predictions conditioned on static Transformer outputs. Boundary study finds no localized boundary artifacts. No factorial intervention on denoiser coupling was allowed or performed. |
| Physical supervision is concentrated at noise levels insufficiently influential during generation | **Supported** | Training physics is strictly `t=0`; all-mask `t=24` degrades substantially and reverse paths show growth in physical errors. The `t=24` denoising probe is not a substitute for all 50 true reverse transitions. |
| Physical consistency is learned locally then lost over reverse steps | **Partially supported** | Four trajectories show jitter/acceleration and most grounded-speed traces grow through denoising. Fixed terminal contact labels and n=4 preclude a strong conclusion. |
| B6 gives unreliable contact supervision during MAR-free generation | **Partially supported** | Selected MAR=1 examples have no eligible B6 MAP sticking episodes; B6 sticking probability depends on speed. Independent geometric near-ground metrics still show substantial motion, but geometric proximity is not proof of load-bearing contact. |
| The physical objective admits proxy solutions rather than fixing motion | **Supported in the optimization diagnostic** | Fixed-mask speeds fall much more than independent near-ground speed, with nontrivial pose and latent changes; Phase 9 recorded controls also distort motion. Small n and proxy contact masks limit scope. |
| A localized latent boundary defect explains slipping | **Not supported** | Boundary effects are small and shifted-boundary controls are comparable. Absence of a boundary spike does not prove harmless factorization. |

## 5. Causal interpretation and next intervention

The directly observed failure is high world-space foot motion in native MAR=1, including low-frequency drift and jitter. The implementation-level mechanism most strongly implicated by this diagnostic is a **supervision support mismatch**: the physical term sees only `t=0`, and its decoded input combines predicted masked tokens with exact clean reference tokens; sampling instead denoises all tokens from all-mask context through the whole noise chain. The data weaken the simpler claim that all-mask context at `t=0` by itself explains the gap. They point toward the noisy reverse trajectory and/or the way token-wise predictions interact through the decoder and static Transformer context.

The smallest justified next training *experiment* (not performed here) is a matched continuation pilot that reuses the same B6 labels, support geometry, AE and existing tangential likelihood, but adds the physical term on a fully predicted, all-valid-token decoded `x0` estimate at a small stratified set of nonzero diffusion timesteps, retaining the current `t=0` arm. Compare against the current hybrid `t=0` objective and an all-mask `t=0`-only control. Before any update, measure physical/VLB parameter-gradient norms and direction for these exact contexts and reject the formulation if gradients are pathological or suppress root/swing motion. This is a narrowly targeted test of the evidenced mismatch; simply increasing the existing loss weight is not justified. A positive endpoint denoising result must still be checked for transfer to untouched native MAR=1 generation.

## 6. Reproducibility, limitations, and artifacts

Primary result files: `boundary_analysis.json`, `context_probe_results.json`, `context_probe_motions.npz`, `latent_optimization_results.json`, `latent_optimization_representatives.npz`, `implementation_audit.json`, and `ddpm_trajectory/`. Figures include boundary effects, context comparisons, latent optimization trade-offs, four individual DDPM traces, and the aggregate reverse progression.

Run from the repository root with the intended `MARDM` Python environment:

```bash
python experiments/from_scratch/scripts/run_mar_free_boundary_analysis.py
python experiments/from_scratch/scripts/run_mar_free_context_probes.py
python experiments/from_scratch/scripts/run_mar_free_latent_optimization.py
python experiments/from_scratch/scripts/run_mar_free_ddpm_trajectory.py --motion-slot 0 --device cuda:0
python experiments/from_scratch/scripts/summarize_mar_free_ddpm_trajectory.py
```

The four per-motion DDPM scripts can be launched with distinct `--motion-slot` values on separate GPUs. Checkpoint/data paths are the established absolute paths on this research host; change them only when reproducing in a different environment. `nvidia-smi` showed four RTX A6000s; each trajectory probe recorded the device name. No checkpoint or historical artifact was overwritten.

Limitations: expensive reverse trajectories cover four motions; latent optimization covers four generated and four AE-reconstruction samples across its settings; C1/C2/C3 covers 32; boundary analysis covers 64. Context paired contrasts are means without saved bootstrap intervals. The B6 classifier is a learned proxy and has no external force-plate labels here. No newly measured model-parameter gradient comparison was made for all-mask/noisy contexts, and no semantic metrics were recomputed because these are diagnostic denoising probes rather than a new generation-quality benchmark. No training intervention was run.

**Decision:** There is enough evidence to reject a latent-boundary-only explanation and to prioritize the hybrid-context / `t=0`-only supervision mismatch. There is not enough evidence to claim that token-wise factorization is harmless, that B6 is the primary cause, or that a particular training change will succeed. A narrowly scoped all-mask, multi-noise physical-supervision pilot is justified only after the specified gradient preflight.
