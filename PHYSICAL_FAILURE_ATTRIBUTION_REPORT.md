# PhysMARD physical failure attribution

1. **Has the diffusion model learned the intended constraints?** The physical arms reduce the training residual and fixed sticking speed. At validation t=25, EMA J3 versus J2 lowers speed by 0.163 m/s (95% CI 0.113–0.214), while root travel falls 1.377 m. Cancellation changes by +0.015 (CI −0.009 to +0.047). This supports residual learning with substantial movement suppression.
2. **Does it generalize?** The same estimator improves speed by 0.151 m/s on eight training motions and 0.163 m/s on eight validation motions. Both show suppression. We found no clear motion preserving physical advantage on either panel.
3. **Does it preserve motion quality?** At validation t=25, J3 travels 0.294 m versus 1.671 m for J2. At native CFG=1 with fixed P3 conditions, travel is 1.107 versus 2.371 m. Text alignment also tends to be lower in J3 at CFG=1. These results do not support preserved motion.
4. **Where does the advantage disappear?** The all-mask advantage survives a complete inner reverse chain and native generation at CFG=1, with reduced travel. In a half reference context probe, J3−J2 speed is −0.00006 m/s (CI −0.00192 to +0.00189). At higher text guidance the advantage reverses on the point estimate. No motion preserving advantage was established to track through inference.
5. **How much does the AE introduce?** On the shared eight validation motions, AE minus GT fixed sticking speed is +0.0102 m/s (CI 0.0061–0.0149). The earlier 128 motion audit found +0.00977 m/s with its own fixed paths.
6. **Does the decoder amplify realistic errors?** It responds strongly to structured errors. At t=25, J3 actual errors yield 0.222 m decoded joint RMS from AE at latent RMS 0.148, versus 0.043 m for equal norm isotropic noise. Actual errors produce lower sticking speed than the covariance control by 0.205 m/s (CI 0.140–0.263). The controls do not establish a decoder defect or selective amplification of physical error.
7. **How much does CFG add?** For J3, fixed P3 speed rises from 0.170 to 0.765 m/s at CFG 4.5, a paired +0.595 (CI 0.389–0.842). J2 rises by 0.175 m/s, so the interaction is +0.419 (CI 0.082–0.886).
8. **What remains at CFG=1?** For J3, CFG=1 remains 0.130 m/s above AE (CI 0.065–0.202). About 19% of the excess over GT remains at CFG=1 (CI 11–30%); 22% of total measured speed remains (CI 14–34%). J0 retains about 71% of excess (CI 31–121%), illustrating model dependence. The remaining excess combines imperfect prediction, context and assembly effects, contact assumptions, and decoder interaction. The paired experiments constrain these effects without assigning unique causal shares.
9. **What should be investigated next?** Test whether the actual Scheme 1 objective can retain reference movement while improving fixed contact coordination on a small set of feasible latents. Compare the existing objective with its individual components at equal movement constraints, then inspect the gradient directions accessible through the trainable generator. This discriminates objective incentives from parameter access before considering more training.

## Design and evidence

The isolated branch starts from Scheme 1 commit `81f7975`. J0 uses A, J1 uses A+B, J2 uses A−C+D and J3 uses A+B−C+D. The controlled contrasts are J1−J0 and J3−J2. A is native denoising, B is the weighted physical residual, C is the measurement log partition and D is the geometry KL charge. The generator has 18 trainable tensors. The joint arms also update the posterior. The experiment evaluates the existing +1,000 updates and earlier checkpoints with raw and EMA weights. No checkpoints were changed. The bounded local fits restored the in-memory parameters afterward.

The validation panel contains eight source motions from the existing generation screen, spanning dancing, foot lifts, jumping, running, standing and walking. The training panel contains eight length stratified training split motions. These are not claimed to be exact optimizer history replays. Generation uses two seeds per source. The source motion is the bootstrap unit, with seed or draw values averaged within source. Reported intervals use 4,000 resamples and are exploratory. The panel is too small for reliable category estimates or population claims.

Physical scoring uses fixed external P3 geometry and contact paths inferred from the reference. P3 is not an independent force measurement. The fixed sticking speed averages horizontal support point velocities on consecutive sticking frames with the same landmark. Root travel sums horizontal root displacement. The cancellation ratio is the world support speed divided by the sum of root and relative support speeds, averaged on sticking transitions. Smaller ratios can indicate cancellation, but are unstable when both components are tiny. Height and penetration are measured on fixed sticking support points. Additional metrics include episode displacement, jitter, swing, pose error, and whole body speed. The generated motions need not match the reference caption's exact trajectory.

The training matched evaluator uses the repository's native mask, random replacements, token timesteps and training mode dropout for A. B uses the actual all mask probe and two deterministic denoiser calls through `ddim_x0(reduced_steps=0)`. Its sequence timestep is shared across tokens and its residual uses the inverse posterior variance weight. The controlled grid t=5,25,45 is not a uniform timestep expectation. The objective batch evaluator additionally uses the original four motion batch reduction and uniform timesteps. The own posterior evaluator samples conditions from each checkpoint while scoring physical metrics against fixed external paths.

The direct prediction and physical estimator use the same noisy input within each checkpoint. The CFG token parity probe compares complete 50 step chains at identical initial states and innovations. Its maximum difference from native doubled sampling is 1.2e−7 at CFG 1 and zero at CFG 2 and 4.5. Reverse probes record predicted clean latents, not noisy states. They cross all mask and half visible reference context with q noising and Gaussian initialization. The half visible probe retains reference latents on visible tokens, so its whole sequence metrics include those tokens. Full MAR rollouts record assembled clean token predictions at selected passes. Fixed P3 and sampled text prior rollouts are separate. The text prior samples geometry and a contact chain from each checkpoint's text conditioned population and prior.

## Physical learning and inference

At t=25 the validation J3−J2 physical estimator lowers whole body speed by 0.343 m/s (CI 0.183–0.540). Its cancellation ratio shows no improvement. The direct xstart estimator gives a smaller speed change of −0.044 m/s (CI −0.061 to −0.027) with travel −0.386 m. The own posterior check gives −0.162 m/s (CI −0.213 to −0.113) under the physical estimator. The raw physical estimator also changes speed by −0.133 m/s (CI −0.182 to −0.086).

Under complete text prior generation at CFG=1, J3−J2 speed is −0.262 m/s (CI −0.493 to −0.089), travel is −0.892 m (CI −1.797 to −0.193), and cancellation is −0.013 (CI −0.044 to +0.017). The fixed P3 generation contrast is −0.301 m/s with travel −1.263 m. The apparent speed benefit therefore survives generation at CFG=1, but accompanies reduced movement. Comparing S2 to S3 also changes the visible context and the target fraction. The crossed probes allow the initialization and context effects to be inspected separately.

The controlled direct predictor at t=25 has J3−J2 speed differences of +0.0001, +0.0002, +0.0004 and −0.0463 m/s at mask ratios 0.25, 0.5, 0.75 and 1.0. The full mask interval is −0.064 to −0.031. The partial probes preserve reference latents on visible tokens. This makes the context and changed fraction inseparable in the whole sequence metric. Contact state transition counts and category summaries are saved under `results/masks/`.

At t=25 the validation physical residual components fall from 1606 to 79 for height, 188 to 32 for pitch and 7277 to 461 for velocity (J2 to J3). Fixed support height error falls from 7.4 to 3.5 mm and penetration fraction from 0.616 to 0.236. These improvements coexist with the large movement reduction. In the four motion batch evaluation with uniform timesteps, validation EMA B averages 0.000326 for J2 and 0.000027 for J3. Native A averages 0.00903 and 0.00907. The batch objective tables include C and D separately; their scales and the different posteriors matter when interpreting totals.

Matched contact edits change the left foot's middle third at t=25. Under the Scheme 1 estimator, J3 slide minus stick pad speed is −0.011 m/s (CI −0.022 to −0.002). Air minus stick pad height is −0.0012 m (CI −0.0048 to +0.0017). Root and upper body also move by several millimeters. Sliding permits motion without requiring it, so the sign alone is not a failure criterion. These edits do not show a clear increase in localized, physically appropriate response over J2. The native generation contact plan screen in the evidence inventory provides complementary evidence.

## Decoder sensitivity

The perturbation experiment adds each actual direct prediction error to its encoded reference at five magnitudes. Controls preserve total valid token error norm. A temporal shuffle preserves the set of token errors; a covariance draw uses the empirical centered token error matrix plus its mean; isotropic noise is a weaker control. All perturbations exclude padding. Curves and per source values are in `results/reverse_decoder/`. At t=25 the J3 actual error produces about 0.014 m decoded joint RMS at 5% magnitude and 0.222 m at full magnitude. A physical speed change can be smaller despite a larger pose error, as motion suppression changes the result. The experiment measures the decoder and error direction together. A matched norm does not match spatial or temporal structure, and the units of latent RMS and joint RMS differ.

## Guidance and sampling

The coupled text CFG runs hold geometry, contact paths and diffusion innovations fixed across scales. J3 speed is 0.170, 0.330, 0.460 and 0.765 m/s at CFG 1, 2, 3 and 4.5. J2 gives 0.471, 0.577, 0.632 and 0.646. The J3−J2 contrast changes from −0.301 at CFG 1 to +0.118 at 4.5 (CI −0.099 to +0.361). The interaction is more informative than the uncertain final contrast alone.

J3 text alignment rises from 0.453 to 0.662, paired +0.209 (CI +0.043 to +0.375). Root travel rises 1.493 m, pose temporal RMS rises 0.062 m and bone length RMSE to reference rises 0.017 m. The stronger guidance increases motion amplitude and semantic alignment while worsening fixed sticking speed and support height. The fixed P3 budget below is descriptive. It does not assign CFG an exclusive causal share of error.

The native screen uses stochastic DDPM and 18 MAR passes. The manuscript's proposed initial setting uses deterministic DDIM with 10 outer passes and an inner subsequence of a 50 step schedule. We compared DDPM and full 50 step DDIM at both 10 and 18 passes with fixed P3 conditions and CFG=1. For J3, DDIM minus DDPM at 18 passes changes speed by +0.023 m/s (CI −0.007 to +0.059). MAR10 minus MAR18 under DDPM changes speed by −0.021 m/s (CI −0.085 to +0.018). These small panel results do not identify either setting as a remedy. Changing the MAR count changes the schedule as well as the number of passes.

## Local objective and optimization probe

Four training sources were fitted independently for 20 steps from J2 EMA, with
the posterior frozen and the same 18 trainable generator tensors. A, B and A+B
used a fresh AdamW optimizer at 1e−4, fixed native noise and mask, and the actual
Scheme 1 physical estimator at t=25. The A-only fit changed speed by −0.002
m/s (CI −0.017 to +0.013). B-only changed speed by −0.191 (−0.235 to −0.154),
travel by −0.742 m (−1.380 to −0.243), and cancellation ratio by −0.159
(−0.224 to −0.093). A+B changed speed by −0.110 (−0.171 to −0.049), travel by
−0.418 m (−0.984 to +0.047), and cancellation by −0.069 (−0.093 to −0.049).
Parameter L2 displacement averaged 2.03, 1.40 and 2.18 for A, B and A+B.

This shows that the restricted parameters can change the actual physical
estimator locally. B alone improves cancellation on these fitted sources, with
substantial lost travel. Adding A reduces the magnitude of both effects in this
bounded fit. New noise and four validation motions were scored separately.
The validation results average over the four fitted models for each target
motion. These experiments do not measure Jacobian rank, prove an unavoidable
objective conflict, or establish a motion preserving solution. Fixed noise,
the short budget, initialization and optimizer may change the outcome.

## Interpretation against the requested outcomes

A is unsupported on this panel because motion preservation fails. B applies to some residual components, although independent speed and height also improve. C is strongly supported for speed under the physical estimator and CFG 1. D lacks evidence because the same suppression occurs on both splits. E is unsupported for the all mask residual. These classifications vary by context and component.

## Attribution and remaining alternatives

* **Objective incentive, supported.** The residual and speed improve in training and validation while travel falls markedly. Historical proportional attenuation improves Eq.51 without improving cancellation. Height can improve separately from velocity. Component weights, fixed contact interpretation, and the all mask estimator can all contribute.
* **Generalization of a motion preserving constraint, unsupported.** We see similar suppression on train and validation, not a clear train-only advantage. Small panels and the limited update budget leave broader generalization unresolved.
* **Context mismatch, supported as an interaction.** The speed difference is large under all mask and nearly zero in the half reference probe. Visible references and a smaller changed fraction limit attribution. The all mask reverse chain retains suppression, so reverse diffusion alone does not erase a demonstrated physical advantage.
* **Decoder contribution, measurable but limited.** Clean AE adds about 0.010 m/s on this panel. Structured prediction errors affect decoded motion substantially, but the tested controls do not show that the decoder preferentially converts them into larger sticking error. Local gradient conditioning and trainable parameter access remain open.
* **CFG interaction, supported.** Text guidance increases the physical error and changes the relative physical arm advantage. It also improves text alignment. Contact guidance experiments on J3 and P0 exist in the independent screen; contact null bypass is untrained. The new matched text comparisons include J0 and J2 controls.
* **Objective versus optimization, unresolved in part.** The objective admits suppression, and historical exact context fits demonstrate local capacity. This does not establish the capacity of the restricted generator to learn motion preserving corrections over varied contexts. The training duration, optimizer, loss weight, frozen backbone, and posterior history remain alternatives. Negative gradient cosine near a stationary point would not prove fundamental incompatibility.

## Reproduction and limitations

See [evidence inventory](experiments/physical_failure_attribution/EVIDENCE_INVENTORY.md) for historical provenance and definitions. Scripts, manifests, per case data, source bootstrap summaries, and figures are under [the experiment directory](experiments/physical_failure_attribution/). Run the `evaluate_*.py` scripts with the MARDM Python environment and `--device cuda:2` when that GPU is available, followed by the scoring and summary scripts. The semantic scorer needs the existing `checkpoints/t2m` and `glove` assets linked in its working directory. Generated motions and representative error arrays remain under `/disk4/jaehoon/physmard_physical_failure_attribution_20261216/`. No checkpoints were changed.

The [attribution plot](experiments/physical_failure_attribution/results/attribution.svg) and [decoder curves](experiments/physical_failure_attribution/results/reverse_decoder/decoder_sensitivity.svg) show the main contrasts. The descriptive budget subtracts matched stage means. It does not decompose causality. The fixed P3 CFG budget holds external conditions constant and differs from the text prior rollout. Motion level bootstrap intervals omit uncertainty from training seeds and model selection. Fixed P3 paths can mislabel real contact. The training posterior inherited a documented indexing defect in its source fit. The current generator uses a restricted trainable subset and one training run per arm. A wider panel with independently verified contact intervals and multiple training seeds would be needed for stronger claims.
## Matched quantitative tables

All values use the eight shared validation source motions. Generation seeds are averaged within source. Speed is m/s, travel is m. Intervals are paired 95% source bootstrap intervals.

| Stage | J0 speed | J1 speed | J2 speed | J3 speed | J1−J0 [CI] | J3−J2 [CI] | J3 travel |
|---|---:|---:|---:|---:|---:|---:|---:|
| GT | 0.030 | 0.030 | 0.030 | 0.030 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 2.111 |
| AE | 0.040 | 0.040 | 0.040 | 0.040 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 2.111 |
| S0 physical estimator t25 | 0.221 | 0.057 | 0.221 | 0.058 | -0.164 [-0.215, -0.114] | -0.163 [-0.214, -0.113] | 0.294 |
| S1 direct t25 | 0.219 | 0.175 | 0.219 | 0.175 | -0.044 [-0.062, -0.027] | -0.044 [-0.061, -0.027] | 1.285 |
| S2 all mask reverse q | 0.588 | 0.054 | 0.593 | 0.054 | -0.534 [-0.722, -0.353] | -0.538 [-0.730, -0.353] | 0.156 |
| S3 half oracle reverse Gaussian | 0.079 | 0.079 | 0.079 | 0.079 | -0.000 [-0.002, +0.002] | -0.000 [-0.002, +0.002] | 2.065 |
| S4 fixed P3 MAR18 | 0.470 | 0.174 | 0.471 | 0.170 | -0.296 [-0.574, -0.087] | -0.301 [-0.578, -0.088] | 1.107 |
| S5 text prior MAR18 | 0.527 | 0.259 | 0.558 | 0.296 | -0.268 [-0.489, -0.096] | -0.262 [-0.493, -0.089] | 1.328 |
| CFG 1.0 fixed P3 | 0.470 | 0.174 | 0.471 | 0.170 | -0.296 [-0.574, -0.087] | -0.301 [-0.578, -0.088] | 1.107 |
| CFG 2.0 fixed P3 | 0.575 | 0.331 | 0.577 | 0.330 | -0.245 [-0.387, -0.119] | -0.247 [-0.389, -0.120] | 1.608 |
| CFG 3.0 fixed P3 | 0.635 | 0.464 | 0.632 | 0.460 | -0.171 [-0.276, -0.062] | -0.172 [-0.266, -0.075] | 1.987 |
| CFG 4.5 fixed P3 | 0.647 | 0.789 | 0.646 | 0.765 | +0.143 [-0.099, +0.415] | +0.118 [-0.099, +0.361] | 2.600 |

### Descriptive sliding budget

| Arm | Quantity | Estimate [95% CI] |
|---|---|---:|
| J0 | AE minus GT | 0.0102 [0.0061, 0.0149] |
| J0 | CFG1 minus AE | 0.4294 [0.1643, 0.7584] |
| J0 | CFG4.5 minus CFG1 | 0.1770 [-0.1261, 0.4301] |
| J0 | CFG4.5 minus GT | 0.6167 [0.4672, 0.7200] |
| J0 | excess fraction remaining CFG1 | 0.7129 [0.3066, 1.2075] |
| J0 | total fraction remaining CFG1 | 0.7263 [0.3384, 1.1972] |
| J1 | AE minus GT | 0.0102 [0.0061, 0.0149] |
| J1 | CFG1 minus AE | 0.1337 [0.0654, 0.2104] |
| J1 | CFG4.5 minus CFG1 | 0.6153 [0.3843, 0.8830] |
| J1 | CFG4.5 minus GT | 0.7592 [0.5228, 1.0426] |
| J1 | excess fraction remaining CFG1 | 0.1895 [0.1047, 0.3151] |
| J1 | total fraction remaining CFG1 | 0.2203 [0.1349, 0.3490] |
| J2 | AE minus GT | 0.0102 [0.0061, 0.0149] |
| J2 | CFG1 minus AE | 0.4309 [0.1653, 0.7628] |
| J2 | CFG4.5 minus CFG1 | 0.1753 [-0.1265, 0.4265] |
| J2 | CFG4.5 minus GT | 0.6164 [0.4642, 0.7192] |
| J2 | excess fraction remaining CFG1 | 0.7156 [0.3106, 1.2059] |
| J2 | total fraction remaining CFG1 | 0.7288 [0.3432, 1.1948] |
| J3 | AE minus GT | 0.0102 [0.0061, 0.0149] |
| J3 | CFG1 minus AE | 0.1297 [0.0655, 0.2018] |
| J3 | CFG4.5 minus CFG1 | 0.5947 [0.3889, 0.8309] |
| J3 | CFG4.5 minus GT | 0.7346 [0.5154, 0.9899] |
| J3 | excess fraction remaining CFG1 | 0.1904 [0.1086, 0.2991] |
| J3 | total fraction remaining CFG1 | 0.2222 [0.1405, 0.3352] |
