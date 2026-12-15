# Executive summary

## Decision

At +1,000 updates, prediction-conditioned correction distillation has not
demonstrated useful correction recovery or better native physical generation.
Do not extend these arms to +3,000 on the current evidence. The smooth
support-point oracle remains feasible as an inference operator, but this
training recipe has not transferred it into the native student.

## Results

- Arms A, B, and C completed the matched +1,000-update budget. Native
  reconstruction losses and cumulative parameter displacement were similar.
- Fixed-context target recovery was near zero at initialization and negative
  after training for every arm on the eight train-split calibration motions
  and eight validation motions. Only one calibration motion ID appeared in
  Arm A's 1,000-update history, once, so this is not a true memorized-source
  fit test.
- The C auxiliary loss decreased about 17% between sampled training-log
  windows, while fixed-context recovery still worsened. C's +1,000 EMA
  held-out recovery exceeded B by `0.023` with a small-panel interval of
  `[0.003,0.048]`, but both remained negative. Relative improvement over B
  does not mean correction recovery.
- Native MAR=18, CFG=4.5 generation was evaluated on 32 validation captions
  with two matched seeds, using raw and EMA weights, posterior contact plans,
  and text-only conditions. No robust improvement in fixed-plan sticking or
  independent near-ground speed was found for C over A in the
  posterior-conditioned setting.
- Raw text-only C samples had lower near-ground speed, root travel, and swing
  speed than A. B showed similar movement reductions, and C−B intervals
  included zero. This is more consistent with a shared distillation-related
  movement change than a localized physical correction.
- EMA physical differences were small or unresolved. Semantic metrics were
  mixed. FID is exploratory with only 32 motions and must not be treated as a
  benchmark result.

## Recommendation

Stop this distillation recipe at +1,000. Do not claim a native physical
benefit. The next direction, if pursued, should first separate training-batch
target fitting from cross-context generalization using examples actually
observed during optimization. That question is not answered by the present
calibration panel. Keep the inference-time oracle separate from any native
student claim.

Compact numerical results are in `results/`. Checkpoint and full generated
motion archives remain on server storage and are identified by hashes in the
manifests.
