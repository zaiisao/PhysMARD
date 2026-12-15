# Scheme 1 +1,000 native generation screen

## Protocol

The existing native MAR evaluation path generated 80 cases per arm and weight variant, for 640 total cases across J0–J3, raw/EMA, eight stratified validation motions, two matched seeds, and five plans (natural, shifted, stick, slide, air). Sampling used MAR=18, CFG=4.5, temperature 1, and the native `p_sample_loop`. Every arm used the same saved P3 geometry and contact-condition archive. This makes the comparison a generator intervention under fixed conditions. It does not evaluate sampling conditions from the jointly trained posterior.

The recorded generated motion arrays are retained at `/disk4/jaehoon/physmard_scheme1_joint_training_20261216/generation/{J0,J1,J2,J3}/`. `manifest.json` records each archive path, byte size, and SHA-256. Compact per-case CSVs, paired contrasts, and bootstrap summaries are included here. Bootstrap resampling treats motion ID as the cluster and averages the two seeds within each motion.

## Main results

The eight-motion panel is exploratory. Intervals are paired 95% source-motion-cluster bootstrap intervals.

* Under the natural plan, fixed sticking speed was 0.681/0.658 m/s for J0 raw/EMA, 0.799/0.899 for J1, 0.672/0.658 for J2, and 0.786/0.865 for J3. J3 minus J0 was +0.106 m/s raw (95% CI −0.036 to +0.301) and +0.207 EMA (−0.046 to +0.484). This is a concerning direction, but unresolved on this small panel.
* J3 reduced mean absolute support-height error relative to J0 by about 24 mm raw and 9 mm EMA. At the same time, natural-plan near-floor speed increased from 0.250 to 0.363 m/s raw and from 0.263 to 0.334 m/s EMA. Penetration frequency and maximum depth were also higher under J3. Height improvement alone therefore does not indicate better physical behavior.
* J3's natural-plan pose RMS increased by about 0.010 m raw and 0.015 m EMA relative to J0. Root travel was similar within wide intervals. Movement suppression is not the explanation for the increased fixed sticking speed in this screen.
* CLIP alignment was lower for J3 than J0 by 0.055 raw and 0.053 EMA on point estimates. The paired confidence intervals include zero. Matching distance was higher by 0.145 raw and 0.211 EMA, with wide intervals. These are small-panel semantic indicators, not benchmark FID or definitive quality claims.
* Within-arm slide-minus-stick target-foot speed was +0.054 m/s for J0 raw and +0.086 for J0 EMA. J3 gave +0.073 raw (CI +0.011 to +0.129) but −0.030 EMA (−0.083 to +0.030). J3's difference from J0 was +0.019 raw (−0.033 to +0.071) and −0.116 EMA (−0.189 to −0.042). Air-minus-stick clearance was +0.025 m for J3 EMA (CI +0.0002 to +0.055), but its paired increment over J0 remained unresolved (+0.022 m, −0.005 to +0.052).
* J2, which trains the posterior without physics, remained close to J0 on natural-plan physical metrics. Its fixed-P3 counterfactual attention response also remained close to J0. J1 and J3 did not show reliable joint improvement over their controls.

## Decision at +1,000

The screen does not support extending J1, J2, or J3 to +5,000 as promising physical-improvement arms. J3 has a small raw slide-versus-stick directional signal and an EMA airborne-clearance signal, but neither shows a stable advantage over J0 across raw/EMA, and the absolute sticking/near-ground metrics raise concern. Preserve all +1,000 checkpoints and optimizer state. No checkpoint is selected as a physically improved model from this screen.

The attention diagnostics and this generation screen jointly suggest that contact tokens can affect denoising, but the effect remains broad and is not reliably translated into better native physical outcomes. Geometry remains markedly underused. Since all arms were generated under fixed P3 conditions, the campaign has not yet measured the full text-conditioned prior behavior of the joint posterior. The current results do not justify claiming that the learned posterior improved generation.

## Compatibility note

The scorer initially could not resolve its expected relative `checkpoints/t2m` evaluator directory and `./glove` vectors from the isolated worktree. Temporary symlinks to the existing assets at `/disk1/jaehoon/MARDM/checkpoints/t2m` and `/home/sogang/jaehoon/MARDM/glove` enabled scoring. No checkpoint or evaluator weights were changed. Both symlinks were removed after scoring.
