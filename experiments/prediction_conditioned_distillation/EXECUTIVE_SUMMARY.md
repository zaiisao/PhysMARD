# Executive summary

## Decision

At +1,000 updates, prediction-conditioned correction distillation has not
demonstrated absolute correction recovery or better native physical
generation. A follow-up panel drawn from actual optimizer-history source IDs
shows that Arm C is modestly better than B and A on the target-recovery score
under new contexts, but its absolute score remains negative for every motion.
Do not extend these arms to +3,000 on the current evidence. The smooth
support-point oracle remains feasible as an inference operator, but the
training recipe has not transferred a useful correction into the native
student.

## Results

- Arms A, B, and C completed the matched +1,000-update budget. Native
  reconstruction losses and cumulative parameter displacement were similar.
- In the original 8+8 fixed-context panel, target recovery was near zero at
  initialization and negative after training. That calibration panel barely
  overlapped the training stream, so it could not assess source exposure.
- A follow-up selected 16 unique canonical source IDs spread over Arm A's
  saved optimizer history and 16 validation IDs disjoint by canonical source
  ID. The selected train IDs exactly matched history keys, but crop, caption,
  posterior draw, mask, timestep, and noise were newly sampled. This is a
  same-source, new-context test, not exact training-batch replay.
- At +1,000 EMA, mean recovery remained negative for C on seen-source IDs
  (`−0.314`) and held-out IDs (`−0.378`). Yet C−B was positive on average on
  source IDs (`+0.0117`, 95% source-bootstrap CI `[+0.0065,+0.0175]`) and
  held-out IDs (`+0.0078`, `[+0.0017,+0.0153]`). C−A was larger (`+0.0947`
  and `+0.1021`, respectively). The same ordering appeared for raw weights.
  This is a consistent relative advantage, not positive correction recovery.
- The C auxiliary loss decreased about 17% between sampled training-log
  windows. Native MAR=18, CFG=4.5 generation on 32 validation captions with
  two matched seeds found no robust C-over-A physical improvement in the
  posterior-conditioned setting. Raw text-only C samples had lower near-ground
  speed, root travel, and swing speed than A. B showed similar movement
  reductions, consistent with suppression rather than a localized correction.
- EMA physical differences were small or unresolved. Semantic metrics were
  mixed. FID is exploratory with only 32 motions and is not benchmark evidence.

## Recommendation

Stop this distillation recipe at +1,000. Do not claim a native physical
benefit. The source-history replay resolves the prior source-coverage gap at
the motion-ID level, but training contexts were not saved, so exact batch fit
versus context generalization remains unresolved. Since target recovery is
still negative on seen-source motions and no native physical gain was found,
do not start on-policy rollout distillation or extend training. Keep the
inference-time oracle separate from any native-student claim.

Compact numerical results are in `results/`. The optimizer-history source
replay, manifests, per-motion records, and 10,000-replicate paired bootstrap
contrasts are under `results/seen_source_fixed_context/`. Checkpoints and full
generated-motion archives remain on server storage and are identified by
hashes in the manifests.
