# Prediction-conditioned distillation progress

## Current status

Arms A, B, and C completed +1,000 matched optimizer updates. Raw/EMA
checkpoints, optimizer states, logs, and RNG state remain on the experiment
server under `/disk4/jaehoon/physmard_prediction_conditioned_distillation_20261216/`.
The fixed-context reconstruction and 32-motion native-generation screens are
complete. Generation used correction-disabled MAR=18, CFG=4.5, temperature 1,
two matched seeds, raw/EMA weights, posterior-conditioned and text-only
conditions. Checkpoints and generated arrays are kept off Git.

## Source-history fixed-context replay

The original eight-source training calibration panel barely overlapped the
optimizer stream. A follow-up evaluates 16 unique source IDs selected from
Arm A's saved optimizer history and 16 validation IDs disjoint by canonical
source ID. All arms, milestones, and variants use the same fixed contexts and
targets. The selected training IDs exactly match history keys.

This is same-source/new-context evaluation. The history preserves source IDs,
but not the exact crop, caption, P3 draw, mask, timestep, or noise for each
training update. It therefore cannot establish exact batch memorization.

At +1,000, absolute recovery remains negative for every arm and split. Raw
seen-source means are A `−0.731`, B `−0.599`, C `−0.585`; raw validation means
are A `−0.681`, B `−0.555`, C `−0.546`. EMA seen-source means are A `−0.409`,
B `−0.326`, C `−0.314`; EMA validation means are A `−0.480`, B `−0.386`, C
`−0.378`. EMA C−B is `+0.0117` `[+0.0065,+0.0175]` on seen source IDs and
`+0.0078` `[+0.0017,+0.0153]` on validation IDs. C−A is `+0.0947` and
`+0.1021`, respectively. These are consistent relative advantages, but all
arms remain farther from the correction target than at initialization.

The per-motion results, contexts, manifest, and paired source-bootstrap
contrasts are in `results/seen_source_fixed_context/`. The bootstrap resamples
the 16 unique motion IDs with 10,000 replicates and seed `2026121624`.

## Native-generation decision

The native screen found no reliable C-over-A reduction in posterior-conditioned
fixed-plan sticking speed. Raw text-only C samples had lower near-ground
speed (`−0.015 m/s`), root travel (`−0.128 m`), and swing-foot speed
(`−0.020 m/s`), while B showed similar movement reductions. This is consistent
with movement suppression rather than selective correction. EMA physical
metrics were mostly unresolved and the 32-sample FID is exploratory.

No native-generation benefit or positive absolute target recovery is claimed.
The seen-source panel strengthens the conclusion that the current recipe
does not recover its target under new contexts, but exact training-batch fit
remains unknown. Do not extend this recipe or proceed to on-policy rollout
distillation on the current evidence.
