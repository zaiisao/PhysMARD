# PhysMARD — CFG Origin and Mathematical Consistency Audit

## Executive findings

The complete inference-only dose response shows a consistent tradeoff across the official pretrained model and Arms A, B, and C. Raising CFG from 1 to 4.5 increases grounded contact motion, low-frequency drift, high-frequency jitter, and contact fragmentation while reducing B6 grounded coverage and geometric flat-ground agreement. The same increase improves text-motion metrics substantially. This pattern is similar in Arms B and C: endpoint physical velocity supervision did not meaningfully change the CFG response.

This supports a contribution from CFG extrapolation to the observed physical/semantic tradeoff. It does **not** establish that CFG is the sole cause of slipping. The four-motion inner/outer branch diagnostic finds substantial branch sensitivity at high diffusion noise, but small branch-induced physical differences at the final inner timestep. Native M0 approximate distributional reproduction was acceptable; bitwise reproduction of the saved stochastic trajectory was not achieved in the separate rerun, despite matching model, panel, seed, and sampler settings.

No training, fine-tuning, checkpoint modification, geometry correction, IK, or physics-guided denoising was performed.

## Methods and reproducibility

- Models: public pretrained MARDM-DDPM-XL (epsilon prediction), Arm A native MSE, Arm B VLB, Arm C VLB plus endpoint physical velocity (direct-$x_0$ prediction); EMA weights for all.
- Panel: existing stratified 64-item development subset; two seeds, 712046 and 712047.
- Grid: CFG 0, 1, 2, 3, and 4.5; native 18 outer MAR passes and complete 50-step inner DDPM; temperature 1; same panel order, captions, lengths, frozen AE, and native decoder.
- Generation: all 40 model/scale/seed cells saved as latent tensors, decoded normalized motions, physical motions, and evaluation-normalized arrays. See `generation_manifest.json` for checkpoint hashes, cell paths, seed protocol, and parity results. The native CFG=1 replay check was bitwise exact for both seeds. The same per-seed Gaussian bank and token order were replayed across each model/scale. For CFG>1, effective first-branch Gaussian noise is preserved by duplicating the recorded N noise tensors into the paired batch; the CFG wrapper discards the second branch state at each denoiser call. Model predictions still diverge, as intended.
- Inference device: NVIDIA RTX A6000; generation ran on physical GPU 2 and evaluation on physical GPU 0 in the project MARDM Python environment.
- Paired inference comparisons average the two seeds within each motion, then bootstrap source-motion clusters (4,000 draws). FID is descriptive at 64 generated motions; it is not a stable population estimate.
- Motion quality and physical baselines for Recorded and AE reconstruction are reused from the corrected Phase 8D analysis on the same 64-item panel. Baseline metrics are included in `cfg_origin_dose_response.json`.

### CFG algebra and source audit

`models/MARDM.py::forward_with_CFG` forms conditional and force-masked predictions from the same noisy token state and MAR context. `models/DiffMLPs.py::SimpleMLPAdaLN.forward_with_cfg` combines the denoiser output as

\[
\hat y_w=\hat y_u+w(\hat y_c-\hat y_u).
\]

At CFG=1, this equals the conditional output; at CFG=0, it equals the unconditional output. Direct-$x_0$ arms mix $x_0$ predictions, while the public pretrained model mixes epsilon predictions. For fixed $x_t,t$, the epsilon-to-$x_0$ conversion is affine:

\[
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}},
\]

so conversion commutes with CFG. The numerical test spans float32/float64, six diffusion timesteps, and five CFG values (60 cases); the maximum linearity discrepancy is \(3.82\times10^{-6}\). Parameterization does not itself explain CFG differences. Learned conditional/unconditional functions and training history can differ.

Arm C’s endpoint reconstruction physical likelihood was applied to conditional and text-dropped training examples, but no guidance-weighted \(w>1\) prediction was explicitly constrained. That is a training/inference objective mismatch, not proof that CFG extrapolation caused the physical errors.

## Population dose response

The table gives mean motion-level metrics across two seeds. Paired CFG 4.5 minus CFG 1 differences use clustered bootstrap confidence intervals.

| Model | CFG | Contact speed (cm/s) | Low-frequency drift (cm/s) | Jitter (cm) | Grounded coverage | FID | CLIP alignment |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 1 | 15.49 | 17.89 | 0.449 | 0.863 | 4.45 | 0.503 |
| Original | 3 | 22.76 | 22.99 | 0.562 | 0.787 | 1.91 | 0.633 |
| Original | 4.5 | 26.84 | 25.82 | 0.621 | 0.748 | 1.72 | 0.645 |
| A native MSE | 1 | 18.84 | 20.94 | 0.504 | 0.846 | 4.07 | 0.502 |
| A native MSE | 3 | 24.52 | 23.46 | 0.580 | 0.769 | 1.71 | 0.602 |
| A native MSE | 4.5 | 27.46 | 26.36 | 0.638 | 0.747 | 1.38 | 0.611 |
| B VLB | 1 | 19.52 | 21.39 | 0.497 | 0.837 | 3.07 | 0.528 |
| B VLB | 3 | 24.46 | 23.08 | 0.580 | 0.778 | 1.73 | 0.607 |
| B VLB | 4.5 | 27.89 | 25.34 | 0.627 | 0.744 | 1.43 | 0.624 |
| C VLB + endpoint velocity | 1 | 18.80 | 20.94 | 0.471 | 0.837 | 3.11 | 0.525 |
| C VLB + endpoint velocity | 3 | 24.17 | 23.57 | 0.566 | 0.779 | 1.78 | 0.612 |
| C VLB + endpoint velocity | 4.5 | 27.16 | 25.08 | 0.607 | 0.743 | 1.45 | 0.620 |

For Arm C, CFG 4.5 minus CFG 1 increases contact speed by **8.36 cm/s** (95% CI [5.92, 11.14]), drift by **4.14 cm/s** ([1.93, 6.28]), and jitter by **0.136 cm** ([0.095, 0.179]); grounded coverage falls **0.094** ([−0.134, −0.059]). Contact speed, drift, and jitter differences have the same direction for every model, with intervals excluding zero.

Reducing CFG from 4.5 to 3 gives smaller physical changes while preserving most text alignment. For Arm C, CFG 3 minus 4.5 contact speed is −2.99 cm/s (95% CI [−3.96, −2.02]), jitter −0.042 cm ([−0.087, 0.019]), grounded coverage +0.036 ([0.016, 0.061]); FID worsens from 1.45 to 1.78 and CLIP alignment changes from 0.620 to 0.612. This makes CFG 3 a plausible operating-point candidate, not an established winner.

### Endpoint-physics dependence

The paired interaction compares each model’s CFG(4.5−1) change with another model’s change. Arm C minus Arm B is effectively zero for contact speed (−0.004 cm/s, 95% CI [−0.405, 0.465]), drift (+0.19 cm/s [−0.73, 1.02]), jitter (+0.006 cm [−0.013, 0.025]), and coverage (approximately zero [−0.011, 0.008]). Thus the CFG dose response is not detectably different between B and C on this panel. Arms A/B/C also have much closer response slopes to each other than to the original pretrained model for some metrics; the exact paired interaction table is in the machine-readable result.

The same physical direction appears in both stationary and walking subsets for Arm C: CFG 4.5−1 contact speed is +5.55 cm/s (95% CI [2.71, 8.91]) for stationary motions and +4.76 cm/s ([1.70, 8.38]) for walking. Estimates for running, jumping, and dancing are also retained in the machine-readable category tables; sample counts are smaller.

The result is not a classification-only effect. For Arm C, CFG 1 to 4.5 changes B6 sticking probability from 0.365 to 0.199 and sliding probability from 0.472 to 0.544, but B6-independent flat-foot geometry also worsens: posterior sliding probability conditional on flat contact rises from 0.479 to 0.687, and support-plane three-point ground probability at 20 mm decreases. Horizontal speed is higher at CFG 4.5 under every near-plane threshold from 5 to 60 mm. Full threshold sensitivity, penetration, floating, signed clearance, episode duration, root/joint velocity, and per-activity estimates are in the JSON.

Recorded motion has Phase 8D contact speed 12.73 cm/s, drift 14.83 cm/s, jitter 0.407 cm, and grounded coverage 0.852. Frozen AE reconstruction is 13.79 cm/s, 15.09 cm/s, 0.441 cm, and 0.851. Both are substantially below generated CFG=4.5 Arm C in contact speed/drift/jitter while maintaining higher grounded coverage. The AE reference preserves the recorded physical regime; the CFG tradeoff does not close the generation gap.

## Branch and MAR progression diagnostics

The conditional/unconditional decomposition was measured at outer passes 1, 4, 8, and 18 and inner reverse indices 0, 24, and 49 (diffusion timesteps 49, 25, and 0). It uses recorded clean-reference contexts and generated native CFG=4.5 contexts, shared noisy inputs, fixed coherent B6 contact paths, fixed support heights, and the same physical contact geometry across CFG values.

- At pass 18 / timestep 0, mean conditional/unconditional B6 state-posterior total variation across four representative motions is 0.0045 for the original model and 0.0018 for Arm C; hard-state disagreement is 0.0072 and 0.0026. Disagreement is higher early in some contexts and falls in later passes.
- The four representatives are jumping, dancing, running, and deliberate foot lift, so this is a mechanism probe, not a stationary/walking population estimate.
- At pass 18 / timestep 0, fixed-contact RMS horizontal speed changes little over CFG: 0.6332 to 0.6338 m/s for the original model, and 0.5596 to 0.5597 m/s for C. At timestep 49, original generated-context fixed-mask speed rises from 3.39 m/s at CFG 0 to 8.41 m/s at CFG 4.5. That is an early noisy denoiser prediction, not a final trajectory speed.
- Decoder-feature CFG nonlinearity and contact-residual JVP error are markedly smaller near timestep 0 than at high noise. For one jumping representative, original-model generated-context CFG 4.5 contact residual JVP relative error is 0.062 at pass 18 / timestep 0. These small representative checks do not explain the population dose response by themselves.
- Existing native MAR progression analysis shows that physical errors are largest early and decrease over passes; committed latent tokens still affect decoded world trajectories through the temporal AE receptive field and cumulative root integration. We reuse its stationary/walking animations and progression plot as context, rather than treating it as a new CFG-specific causal test.

## Baseline reproduction

The prior native MAR audit reported exact reproduction of its historical M0 when the same seed 3407, batch composition, checkpoint, and sampler were used. For this CFG origin sweep, Arm C CFG 4.5 is an approximate aggregate reproduction of the prior M0 distribution: current contact speed 27.16 vs 29.00 cm/s, drift 25.08 vs 26.60 cm/s, jitter 0.607 vs 0.617 cm, and coverage 0.743 vs 0.748.

A separate unchanged native rerun on seed 712046 and the same motion IDs/panel indices did **not** reproduce `M0_final.npz` bitwise (train-normalized mean absolute difference 0.513; max 33.59). Token order and first DDPM noise matched the saved M0 trace in direct checks. The cause of later stochastic divergence was not isolated. The new dose response therefore uses the explicitly recorded/replayed noise protocol consistently across every arm; its internally paired results are valid for that protocol, but should not be described as exact trajectory reproduction of the historical M0 sample.

## Answers to the scientific questions

1. **Does removing CFG extrapolation improve physical consistency?** Yes, in the controlled population dose response: CFG 1 lowers contact speed, drift, and jitter and increases contact coverage relative to CFG 4.5 across all four model families.
2. **Does removing CFG compromise semantics?** Yes. FID, matching distance, R-precision, and CLIP alignment are much worse at CFG 1 than at CFG 3–4.5. This is not a successful physical improvement by itself.
3. **Does this effect depend on endpoint physics training?** There is no detectable CFG-response interaction between Arm B and C. Endpoint velocity training did not make high-CFG generations less vulnerable to physical degradation on this panel.
4. **Does MAR itself establish contact coherence?** Earlier MAR progression evidence shows contact metrics improve during later passes, especially from early to middle passes. The current branch probe is compatible with predictions stabilizing over passes, but does not identify MAR commitment as the cause.
5. **Where do branch errors emerge?** Conditional/unconditional prediction differences and nonlinear decoder effects are largest at high inner-DDPM noise. The final near-clean branch contact response is small in representative contexts. The population result is consistent with trajectory-level effects accumulated across repeated guided steps, but this study does not establish that mechanism.
6. **Do jitter and persistent drift respond differently?** Both worsen as CFG rises. Their dose-response slopes are not identical, but both have positive paired CFG 4.5−1 differences across all four models.
7. **Is physical improvement available without a semantic cost?** No tested scale dominates. CFG 3 is a plausible compromise with modest physical improvement over 4.5 and relatively small semantic change; additional seeds/full-panel confirmation are needed.
8. **Does CFG explain endpoint-to-generation transfer?** It provides one concrete mismatch: Arm C physical likelihood was not evaluated on CFG-extrapolated predictions, and high CFG worsens physical outcomes in free generation. This may contribute to poor transfer but cannot be the sole explanation, since CFG 1 still has substantial absolute physical error and endpoint/generation contexts differ in other ways.
9. **What training implication follows?** Future physical training should be evaluated across native MAR progression and CFG values, and may need guided-prediction-aware training if CFG 3–4.5 remains the desired semantic operating range. This inference audit does not justify a training run or a new physical likelihood.

## Recommendation

Keep native 18-pass MAR generation. Treat CFG 3 as a candidate operating point and replicate it with additional seeds on the 256-item panel, comparing semantic quality and geometric trajectories. If the CFG response holds, test a focused training/inference alignment diagnostic that supervises the actual guided reconstruction prediction while preserving native inference. Do not claim CFG alone explains slipping or that CFG 1 is a practical replacement.

## Artifacts

- `cfg_origin_dose_response.json`: paired physical, B6, geometry, semantics, activity splits, threshold sensitivity, and bootstrap intervals.
- `per_motion_metrics.json.gz`, `semantic_metrics.json`, `flat_geometry_per_motion.json.gz`, and resumable `flat_geometry_per_motion.jsonl`.
- `generation_manifest.json`, `generations/*.npz`, and native baseline check `native_baseline_reproduction.json`.
- `branch_decomposition_representatives.npz`, `branch_latent_components.npz`, `branch_contact_nonlinearity_report.json`, and `branch_decomposition_summary.json`.
- Figures: `cfg_physical_dose_response.png`, `cfg_semantic_dose_response.png`, `branch_disagreement_and_contact_response.png`, and `mar_progression_physical_semantic.png`.
- Representative animations: `representatives/M0_stationary_iteration1_vs18.gif` and `representatives/M0_walking_iteration1_vs18.gif`.
- Reproduction scripts: `run_cfg_origin_generation.py`, `eval_cfg_origin_dose_response.py`, `aggregate_cfg_origin_results.py`, `run_cfg_branch_decomposition.py`, `eval_cfg_branch_decomposition.py`, `test_cfg_parameterization_math.py`, and `verify_cfg_origin_native_baseline.py`.
