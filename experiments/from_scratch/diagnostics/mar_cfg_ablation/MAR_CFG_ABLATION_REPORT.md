# PhysMARD — MAR and CFG inference ablation

## Executive result

On the matched 64-motion screen, removing iterative MAR (18→1 outer passes) sharply worsened physical trajectory metrics at both CFG values. At CFG 4.5, contact-point speed rose from 29.0 to 61.0 cm/s, low-frequency drift from 26.6 to 51.5 cm/s, and high-frequency jitter from 0.617 to 1.112 cm. At CFG 1, the corresponding changes were 18.8→51.9 cm/s, 20.7→44.0 cm/s, and 0.481→1.140 cm. Source-motion-cluster bootstrap intervals for the 1-minus-18 pass effects excluded zero for all three measures. Thus iterative MAR is a major contributor to native generation's physical coherence in this model.

Reducing CFG from 4.5 to 1 at 18 passes also improved contact motion, drift, jitter, and grounded coverage on the screen, but semantic scores—especially CLIP alignment and matching distance—worsened. A selected CFG=3 condition was therefore evaluated on the full 256 panel. It produced modest but paired improvements in physical metrics and small favorable changes in aggregate semantic metrics versus the historical CFG=4.5 baseline; a second seed on 64 motions reproduced the physical direction, while semantic metrics were mixed. CFG=3 is a candidate operating point for further replication, not a demonstrated overall winner.

No training, fine-tuning, checkpoint modification, physical correction, IK, or guided denoising was performed.

## Implementation contract and baseline reproduction

`MARDM.generate(..., timesteps=1)` has one outer MAR pass. Its cosine schedule masks every valid temporal token on that pass; padded positions are excluded and zeroed. Every valid token is committed once, with no previously generated motion token available as context. The token-wise diffusion head still runs its complete 50-step inner DDPM process. Text conditioning and positional encoding remain enabled. With CFG=1, the code takes the single conditional forward path: no unconditional prediction, guidance extrapolation, or doubled-batch split.

The runtime contract check used two sequences of 17 and 27 valid tokens (44 valid, 10 padded). It observed one outer pass, exactly 50 DDPM calls, no prior committed context, and zero padded output. Traced and untraced outputs were bitwise identical. The callback is opt-in and does not alter the native sampler path. Full run assertions passed for all four primary arms.

M0 baseline reproduction was exact when the historical 64 rows, batch composition, seed 3407, checkpoint, and sampler were matched: max and mean absolute train-normalized motion errors were both 0.0. The historical 256 output had been generated in batches of 64 with per-batch seed `3407 + batch_start`; the full-panel CFG=3 run reused that composition and seed sequence.

Primary factorial runs used Arm C EMA at total_it 101000, fixed captions and lengths, temperature 1, direct-z0 prediction, identical token ordering, seed 712046, and matched first DDPM noise. Token order hashes and first noise tensors matched across arms. Later random draws are not fully matched: outer iteration counts consume different numbers of draws, and CFG=4.5 doubles the denoiser batch. No sampler changes were made to force stronger stochastic matching.

## Primary 64-item factorial

Values below are sample means. Paired differences are first arm minus second arm, with percentile 95% CIs from 4,000 source-motion-cluster bootstrap draws (61 source clusters among 64 motions).

| Arm | Outer passes | CFG | Contact speed (cm/s) | Low-frequency drift (cm/s) | High-frequency jitter (cm) | Grounded coverage | B6 sticking probability | FID* | R@1 | Matching distance | CLIP alignment |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 18 | 4.5 | 29.0 | 26.6 | 0.617 | 0.748 | 0.199 | 1.82 | 0.344 | 3.266 | 0.640 |
| M1 | 1 | 4.5 | 61.0 | 51.5 | 1.112 | 0.522 | 0.056 | 4.87 | 0.328 | 4.018 | 0.620 |
| M2 | 18 | 1.0 | 18.8 | 20.7 | 0.481 | 0.845 | 0.366 | 3.75 | 0.250 | 4.197 | 0.505 |
| M3 | 1 | 1.0 | 51.9 | 44.0 | 1.140 | 0.787 | 0.073 | 4.88 | 0.344 | 3.867 | 0.603 |

*FID, diversity, and panel-level retrieval values on 64 items are descriptive and noisy. Sticking is a B6 posterior metric, not independent proof of physical contact; the world-space trajectory metrics are primary.

| Contrast | Contact speed Δ (95% CI), cm/s | Drift Δ (95% CI), cm/s | Jitter Δ (95% CI), cm | Ground coverage Δ (95% CI) |
|---|---:|---:|---:|---:|
| M1−M0: remove iterations at CFG 4.5 | +32.04 [26.47, 37.09] | +24.92 [18.83, 30.08] | +0.494 [0.386, 0.595] | −0.226 [−0.286, −0.165] |
| M3−M2: remove iterations at CFG 1 | +33.02 [28.78, 36.70] | +23.40 [19.12, 27.20] | +0.659 [0.589, 0.729] | −0.058 [−0.096, −0.025] |
| M2−M0: remove CFG extrapolation at 18 passes | −10.15 [−14.61, −6.24] | −5.94 [−10.53, −2.18] | −0.136 [−0.196, −0.078] | +0.098 [+0.065, +0.133] |
| M3−M1: remove CFG extrapolation at 1 pass | −9.18 [−13.48, −4.79] | −7.47 [−11.43, −3.62] | +0.029 [−0.062, +0.124] | +0.265 [+0.201, +0.329] |

Removing iterations worsened physical movement at either CFG setting. Its interaction with CFG was small for contact speed (approximately zero; 95% CI [−3.63, +5.93] cm/s), while the coverage response differed. CFG effects are not uniform across metrics: without iterations, CFG=1 reduced speed and drift but did not measurably reduce jitter. CFG=1 at 18 passes improved physical metrics but lowered CLIP alignment by 0.135 (95% CI [−0.194, −0.077]) and increased matching distance by 0.931 [0.382, 1.511] versus CFG=4.5. No semantic superiority is inferred from the 64-item panel.

Recorded motion and frozen-AE reconstruction provide physical references: contact speed 12.7 and 13.8 cm/s; drift 14.8 and 15.1 cm/s; jitter 0.407 and 0.441 cm; grounded coverage 0.852 and 0.851. Thus even the best primary generated setting remained worse than the physical references on these measures.

Near-plane speed was examined at 5, 10, 20, 40, and 60 mm. M0's estimated near-plane speed rose from 0.373 to 0.573 m/s across these thresholds; M2 rose from 0.263 to 0.438 m/s. The direction of the 18-pass advantage was stable to threshold choice. Signed clearance, penetration, floating, episode duration/fragmentation, airborne metrics, root/joint motion, and per-activity results are retained in the machine-readable tables. Stationary and walking motions were reported separately from running, jumping, and dancing; low activity counts make the latter category estimates imprecise.

## MAR progression and committed-token behavior

Physical errors are largest in the first two outer passes. For M0 (CFG 4.5), contact speed is 61.0/62.1 cm/s at passes 1/2, 46.8 at pass 4, 33.1 at pass 8, and 29.0 at pass 18. Drift falls 51.5/49.8→37.0→30.6→26.6 cm/s; jitter falls 1.112/1.065→0.858→0.709→0.617 cm. For M2 (CFG 1), speed falls 51.9/51.1→35.8→23.2→18.8 cm/s, drift 44.0/43.4→34.1→24.3→20.6, and jitter 1.141/1.154→0.859→0.601→0.481. Most gains occur between passes 2 and 8. CFG=1 continues to improve through about pass 12; CFG=4.5 changes more modestly after that.

This pattern does not support the claim that later token commitments progressively introduce the measured slipping. They improve it on average. It does show that the one-pass result is physically poor and that iterative refinement is useful for this model. The progression is observational within one native sampler, so it does not identify which internal computation causes the gain or whether semantic token compatibility is the mediator.

Latents marked committed do not change on subsequent passes (mean latent change exactly zero). But decoded and integrated world-space trajectories in previously committed regions do move as more tokens are completed. At pass 4, mean displacement on already committed regions was 64.7 cm for M0 and 46.4 cm for M2; at pass 8 it was 21.3 and 23.2 cm, at pass 12 9.7 and 7.2 cm, and at pass 18 1.24 and 0.76 cm. The very large early values occur on a small committed subset and reflect temporal AE decoding plus cumulative root integration; they warn that “committed latent” does not mean frozen world trajectory. They do not by themselves establish incompatible tokens. Full per-pass traces contain latent sequence, masks, commit indices, and conditional/unconditional prediction summaries.

## Selected extension and full-panel CFG=3 check

The dose-response screen covered MAR counts 2/4/8/12 at CFG 1 and 4.5, CFG 2/3 at 18 passes, and Arm B at 18 passes with CFG 1/4.5. Contact speed/drift/jitter improved as iterations increased and largely plateaued around 12–18 passes. At 18 passes, CFG 2 yielded 24.1 cm/s contact speed, 23.9 drift, and 0.527 jitter; CFG 3 yielded 25.2, 24.2, and 0.554; CFG 4.5 yielded 29.0, 26.6, and 0.617 on the primary panel. CFG 3 changed CLIP by −0.007 (95% CI [−0.022, +0.011]) versus CFG 4.5 in the extension; CFG 2 changed CLIP by −0.022 [−0.052, +0.007].

On the complete 256-item panel, matched CFG=3 minus historical CFG=4.5 paired differences were:

- Contact speed −5.75 cm/s [−8.45, −3.29]; grounded coverage +0.054 [+0.039, +0.070].
- Independent all-grounded horizontal speed −0.058 m/s [−0.081, −0.037], low-frequency drift −3.30 cm/s [−4.98, −1.68], and high-frequency jitter −0.057 cm [−0.082, −0.029].
- Grounded weighted absolute clearance changed −2.78 mm [−7.59, +1.01]; airborne swing-foot speed changed −0.017 m/s [−0.061, +0.028]. These intervals do not establish a change in vertical geometry or airborne motion.
- Aggregate FID was 0.899 for CFG=3 versus 0.831 for CFG=4.5; R@1 was 0.164 versus 0.129; matching distance 3.076 versus 3.109; CLIP 0.638 versus 0.632; diversity 9.912 versus 9.631. These 256-set aggregate metrics lack paired motion-level CIs and are modest differences, not proof that semantics improved.

A second matched seed (990017) on the 64-item subset reproduced lower CFG=3 contact speed (−4.41 cm/s [−6.23, −2.83]), lower jitter (−0.048 cm [−0.090, −0.003]), and higher coverage (+0.054 [+0.029, +0.082]); its drift interval crossed zero (−2.21 [−4.46, +0.58]). Semantic results were mixed and the CFG=3 FID was worse than CFG=4.5 on this small second-seed panel. The physical result generalizes across this seed check; semantic preservation remains uncertain.

Arm B 18-pass extension had closely similar physical metrics to Arm C at both CFG values: B−C contact-speed difference +0.75 cm/s [0.52, 0.98] at CFG=1 and +0.37 [−0.24, 0.98] at CFG=4.5; drift and CLIP differences were small with intervals spanning zero. This suggests the MAR/CFG effects are not specific to Arm C endpoint physical training, within the power and seed scope of this screen.

## Answers to the scientific questions

1. **Does removing iterative MAR improve slipping?** No. It substantially worsened contact speed and low-frequency drift at CFG 4.5 and CFG 1, with paired CIs excluding zero.
2. **Does removing CFG extrapolation improve physical consistency?** At 18 passes, yes on this model: CFG=1 and intermediate CFG=2/3 reduced drift/jitter/contact speed. CFG=1 had a marked semantic cost on the 64-item screen. CFG=3 showed modest 256-item aggregate semantic differences and consistent physical improvement, but requires more seeds before recommending a default.
3. **Does MAR help establish coherence across temporal tokens?** The observed output becomes more physically coherent over outer passes. This supports iterative refinement as beneficial, but does not establish that cross-token conditioning itself is causal; the diffusion head remains token-wise.
4. **At which iterations do large errors emerge?** They are already present in passes 1–2. Most measured physical improvement appears by passes 4–8; CFG=1 improves through about 12, with smaller later changes.
5. **Are errors associated with progressive commitment?** Physical metrics improve as commitment progresses, so errors do not accumulate monotonically with later commits. Previously committed latent values remain fixed while decoded world-space trajectories shift substantially early on. This demonstrates decoder/root integration coupling, not token incompatibility.
6. **Do jitter and drift respond differently?** They both worsen sharply at one pass. Under CFG removal with one pass, drift improves but jitter does not; at 18 passes, lower CFG improves both.
7. **Are effects independent of endpoint physical training?** Arm B and C extensions are similar at matched 18-pass CFG settings. This is evidence of limited dependence, not a definitive equivalence test.
8. **Can physical improvement avoid semantic compromise?** CFG=3 on the full panel offers a promising modest trade-off: physical gains with similar aggregate semantic measures. The second seed has mixed quality metrics, so this is not yet established robustly.
9. **Does this explain poor transfer from endpoint reconstruction?** It provides a plausible, non-causal explanation: endpoint training uses clean unmasked reference context and nearly clean t=0 reference latents, while native generation starts fully masked and repeatedly refines with CFG. The one-pass versus 18-pass contrast and CFG effects show inference procedure matters, but do not isolate which train/inference mismatch explains transfer failure.
10. **Implication for future physics-informed diffusion training?** Evaluate objectives under the native multi-pass sampler and a range of CFG values, with physical measurements through the generation trajectory and multiple seeds. A future training comparison should preserve native inference and assess semantic quality alongside trajectory geometry. This inference ablation alone does not justify a new physical likelihood or a training run.

## Limitations and recommendation

The factorial screen uses 64 motions and one seed; source clusters overlap within the panel. The full-panel CFG=3 check uses the exact historical CFG=4.5 output but only one full-panel generated seed; its second seed is 64 items. B6 contact classes are posterior estimates, and “grounded” remains distinct from verified load-bearing support. Motion category samples for running, jumping, and dancing are small. The model's token-wise denoiser does not jointly denoise a whole sequence. Effects therefore support an inference-procedure contribution, not a causal account of learned temporal contact reasoning.

**Recommendation:** retain the native 18-pass procedure. Do not use a single MAR pass. Treat CFG=3 as a candidate to replicate with additional seeds and a larger B-arm sample before choosing a lower CFG operating point. For future training research, test train/inference alignment against the native MAR trajectory while keeping the sampler and physical evaluation fixed; make no claim that this study validates a particular training objective.

## Reproducibility and artifacts

- Primary runner: `scripts/run_mar_cfg_ablation.py`
- Sampler contract verification: `scripts/verify_mar_cfg_sampler_contract.py`
- Progression analysis and plots: `scripts/analyze_mar_cfg_progression.py`
- Representative animations: `representatives/M0_walking_iteration1_vs18.gif`, `representatives/M0_stationary_iteration1_vs18.gif`
- Selected dose response and Arm B: `scripts/run_mar_cfg_extension.py`, `extension/extension_report.json`
- Full panel CFG=3 and second-seed check: `scripts/run_mar_cfg_cfg3_full_panel.py`, `full_panel/cfg3_full_panel_report.json`
- Final decoded motions and latents: `generations/`, `extension/generations/`, `full_panel/generations/`
- Outer-pass latent/mask traces and denoiser prediction summaries: `progression/`
- Paired motion-level results and all category/threshold metrics: compressed JSON alongside this report.
- Runtime device for generation: NVIDIA RTX A6000, GPU2. Checkpoint SHA-256: `f7588cb6ebe1879820527fd429b23c68e4f2435d52d421cd63435f5755eba706`.
