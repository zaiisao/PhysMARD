# Prediction-conditioned distillation progress

## Current status

Arms A, B, and C reached +1,000 matched optimizer updates. Raw and EMA
checkpoints, optimizer states, logs, and RNG state remain on the experiment
server under `/disk4/jaehoon/physmard_prediction_conditioned_distillation_20261216/`.
Training used the MARDM environment and GPUs 0, 1, and 2 at different times;
no unrelated process was terminated. A and C completed on GPU 0, while B was
resumed on GPU 2 after initial slow progress on GPU 1.

The fixed-context reconstruction evaluation and native-generation comparison
are still in progress. The generation script has correction disabled and uses
native MAR=18, CFG=4.5, and temperature 1. Checkpoints and generated arrays are
kept off Git.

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

The earlier per-milestone training-source values used a different sampled
context at each milestone and are not a longitudinal source-fit curve. A
separate fixed-context train/validation evaluation is running to address this.

## Execution note

At one point, a stochastic mask draw selected no valid tokens. The campaign
now retries only that native mask draw once, records retry counts, and raises
for zero-length contexts or any other error. All arms were resumed from their
saved matched +100 states. This is a runtime robustness correction, not an
objective or data change.

## Decision

No native-generation benefit or learned correction is claimed yet. Continue
through fixed-context recovery and matched native generation before deciding
whether any target-learning or sampler-transfer stage has passed.
