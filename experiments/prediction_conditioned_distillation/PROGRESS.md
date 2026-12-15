# Prediction-conditioned distillation progress

## Current status

Arms A, B, and C reached +1,000 matched optimizer updates. Raw and EMA
checkpoints, optimizer states, logs, and RNG state remain on the experiment
server under `/disk4/jaehoon/physmard_prediction_conditioned_distillation_20261216/`.
Training used the MARDM environment and GPUs 0, 1, and 2 at different times;
no unrelated process was terminated. A and C completed on GPU 0, while B was
resumed on GPU 2 after initial slow progress on GPU 1.

The fixed-context reconstruction and 32-motion native-generation screens are
complete. Native generation used correction-disabled MAR=18, CFG=4.5,
temperature 1, two matched seeds, raw and EMA weights, and both frozen
posterior-conditioned and text-only conditions. Checkpoints and generated
arrays are kept off Git.

## Preliminary held-out target-recovery result

The current held-out panel contains eight validation source IDs. At every
available +100, +300, and +1,000 checkpoint, all scored predictions remain
farther from the fixed corrected target than the frozen initialization. Thus
the absolute recovery statistic is negative for every reported arm/checkpoint
so far. This does not establish successful learning of the physical correction.

At +300, paired source-bootstrap differences in recovery were B−A `+0.140`
(`[+0.048,+0.298]`), C−A `+0.143` (`[+0.055,+0.294]`), and C−B `+0.003`
(`[-0.006,+0.012]`). C has not separated from the uncorrected teacher control
at this checkpoint. At +1,000, B−A is `+0.258` (`[+0.103,+0.523]`), C−A is
`+0.262` (`[+0.115,+0.513]`), and C−B is `+0.004` (`[-0.014,+0.019]`).
These are exploratory intervals from only eight source IDs.

The fixed-context replay used eight disjoint train-split calibration IDs and
eight validation IDs with identical contexts across milestones. The saved Arm
A history shows only one calibration ID appeared in optimization, and then
only once. These are therefore not a true source-fit panel. At +1,000, the
mean recovery is negative for every arm, split, and raw/EMA variant. For raw
weights, train-source means are A `−0.911`, B `−0.753`, C `−0.754`; held-out
means are A `−1.549`, B `−1.363`, C `−1.336`. For EMA, train-source means are
A `−0.674`, B `−0.536`, C `−0.540`; held-out means are A `−1.042`, B `−0.803`,
C `−0.780`. Thus none of the arms fits the fixed correction target in this
protocol. C has a small held-out EMA advantage over B at +1,000 (`+0.023`,
95% paired bootstrap interval `[+0.003,+0.048]`), but both remain substantially
negative and the result does not establish useful target recovery.

The earlier per-milestone train-split values used a different sampled context
at each milestone and should not be interpreted longitudinally. The fixed
replay records are under `results/fixed_context_evaluation/`; its input
contexts and full checkpoints remain on server storage.

## Execution note

At one point, a stochastic mask draw selected no valid tokens. The campaign
now retries only that native mask draw once, records retry counts, and raises
for zero-length contexts or any other error. All arms were resumed from their
saved matched +100 states. This is a runtime robustness correction, not an
objective or data change.

## Decision

No native-generation benefit or learned correction is claimed. The fixed
context result indicates failure to learn the target on both source and held-
out cases, so the current native-generation evaluation is primarily a
downstream guardrail and not evidence of successful distillation.

The native screen found no reliable C-over-A reduction in posterior-conditioned
fixed-plan sticking speed. For raw text-only generation, C−A reductions in
near-ground speed (`−0.015 m/s`), root travel (`−0.128 m`), and swing-foot
speed (`−0.020 m/s`) were observed, but B showed similar changes and C−B
intervals included zero. The pattern is consistent with movement suppression,
not a selective physical correction. EMA physical metrics were mostly
unresolved. Small-panel FID remains exploratory.
