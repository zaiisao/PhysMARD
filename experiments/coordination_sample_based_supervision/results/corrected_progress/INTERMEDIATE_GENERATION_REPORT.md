# Corrected restart: intermediate generation results

## Protocol and scope

This is a screening comparison on eight distinct validation motion IDs, two paired seeds, and five contact plans. It uses the established MAR=18, CFG=4.5, temperature=1 native sampler. Statistics are paired within motion and bootstrapped by motion ID. Raw and EMA are reported separately. The panel is too small for broad quality claims, and these are intermediate—not benchmark—results.

The +1,000 native-control A raw/EMA outputs were reused from the prior run because A does not use either defective auxiliary path and its sampler/settings match. Corrected B raw/EMA +1,000 and A/C raw/EMA +300 were generated from saved checkpoints. Per-motion tables and paired cluster-bootstrap summaries are in this directory. Generated NPZs remain on server storage; exact paths and hashes are in `generation_artifacts_manifest.json`.

## B versus native control at +1,000

Positive differences below mean the B metric is larger than A. For physical speeds, larger is generally worse.

| Metric | Raw B−A mean [95% motion-cluster CI] | EMA B−A mean [95% motion-cluster CI] |
|---|---:|---:|
| Fixed-path sticking speed (m/s) | +0.052 [0.008, 0.099] | +0.007 [−0.025, 0.049] |
| Root path length (m) | +0.381 [0.206, 0.529] | +0.076 [−0.018, 0.155] |
| Near-floor speed (m/s) | −0.034 [−0.059, −0.009] | −0.022 [−0.049, 0.013] |
| CLIP alignment cosine | +0.012 [0.006, 0.019] | +0.015 [−0.001, 0.039] |

The raw checkpoint has higher fixed-path sticking speed and root travel. Lower near-floor speed occurs alongside a 0.033 increase in airborne fraction, so this alone does not establish improved contact coordination. EMA physical differences are unresolved on this small panel. EMA slide-minus-stick target-foot speed response differs from A by +0.010 m/s [−0.036, 0.063], and air-minus-stick clearance response differs by +0.007 m [−0.001, 0.021]. Neither contact-response contrast is resolved. These results do not support extending B to +3,000 as a promising arm at this milestone.

## C versus native control at +300

The raw checkpoint is severely degraded on this screen. Relative to A, fixed-path sticking speed is +1.173 m/s [0.911, 1.465], root path is +5.56 m [3.37, 8.39], near-floor speed is +1.076 m/s [0.695, 1.555], and CLIP alignment is −0.313 [−0.453, −0.182]. EMA differences are much smaller and mostly unresolved, consistent with EMA lag, but EMA slide-minus-stick response is weaker than A by −0.086 m/s [−0.186, −0.006].

This generation evidence is consistent with the training trace that triggered the C stop. It is a failure signal, not evidence that the normalized sampled objective improved physical behavior.

## Interpretation

The fixed one-step B objective has not shown an improvement in native physical generation at +1,000. EMA results are mostly unresolved, while the raw result worsens sticking speed and increases root travel. The sampled C arm exhibited persistent component-energy and denominator inflation, and its raw +300 motion outputs are strongly degraded. No objective is selected as a successful physical improvement. Continue only the remaining already-authorized evaluation and document the stopping decision; do not extend training based on this screen.
