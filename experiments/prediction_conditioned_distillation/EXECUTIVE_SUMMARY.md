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
- A bounded fixed-context fit repeated two newly generated contexts from eight
  history-exposed source IDs for 300 updates. Native-plus-target EMA recovery
  remained negative (`−3.997` mean at +100; `−24.338` at +300). By +300 the
  native and auxiliary gradients were nearly antiparallel (cosines `−0.9997`
  and `−0.9993` on the two contexts), and target MSE rose while native loss
  fell. A 100-update auxiliary-only access control reached small, unresolved
  seen-context EMA recovery (`+0.130`, CI for change from step zero
  `[−0.096,+0.349]`) but remained negative on disjoint validation (`−0.249`).
  This suggests some local target accessibility and a strong native/physical
  objective conflict, without held-out transfer.
- A single reversible AdamW step from the saved +300 states confirmed that the
  conflict survives optimizer moments. At C, the combined update was almost
  opposite the native-only update increment (cosines `−0.963` and `−0.899`)
  and smaller in norm. At A, adding the auxiliary term enlarged the step 2.6–
  4.3× because the native gradient had become small. Despite these sizable
  parameter-space differences, held-out support-speed changes were at most
  about `0.00011 m/s`, and target-recovery differences were small. This is
  optimizer-mechanism evidence, not a successful correction.
- Four stochastic MAR/noise contexts per source showed only moderate target
  direction repeatability. Mean pairwise cosine on overlapping selected
  tokens was `0.201` for eight train sources and `0.279` for eight disjoint
  validation sources. Applying a leave-one-context-out mean correction
  reversed the intended fixed-path effect. Own-context targets reduced
  support speed by `0.052–0.058 m/s`, while averaged targets increased it by
  `0.010–0.019 m/s`. The paired difference in speed reduction was
  `−0.063 m/s` `[−0.089,−0.037]` for train sources and `−0.077 m/s`
  `[−0.107,−0.051]` for validation sources. This rules out naive cross-context
  target averaging as a fix.
- A per-motion screen at C +300 found positive native/target gradient cosine
  on 6/8 train sources and 8/8 disjoint validation sources, with mean cosines
  `0.340` and `0.658`. These were newly generated contexts, not an exact
  replay of the minibatches with near-`−1` cosine. The mismatch points to
  stochastic-context or minibatch dependence. It justifies one reversible
  train-only conflict-gated AdamW comparison, but does not yet establish a
  useful training rule.
- The gated AdamW comparison retained 6/8 train gradients. On eight held-out
  sources, target-recovery change was `+0.010` for the gate versus `+0.042`
  unfiltered. Fixed-path support-speed changes were only `−0.000050` and
  `−0.000070 m/s`, respectively. Gating reduced the incremental auxiliary
  update by about 80% without a measurable physical benefit. No continuation
  or rollout is justified.

## Recommendation

Stop this distillation recipe. Do not claim a native physical benefit. The
source-history replay resolves the source-coverage gap at the motion-ID level,
and the fixed-context follow-up shows objective conflict on newly created
contexts, but neither recovers the original historical stochastic training
batches. The auxiliary-only control does not transfer to held-out examples.
Since absolute held-out recovery and native physical gains are absent, do not
start on-policy rollout distillation or extend training. Keep the inference-
time oracle separate from any native-student claim.

Compact numerical results are in `results/`. The optimizer-history source
replay, manifests, per-motion records, and 10,000-replicate paired bootstrap
contrasts are under `results/seen_source_fixed_context/`. Checkpoints and full
generated-motion archives remain on server storage and are identified by
hashes in the manifests. The source-fit gate, gradient interactions, and
20,000-replicate paired source-cluster contrasts are under
`results/fixed_context_source_fit/` and described in `SOURCE_FIT_DIAGNOSTIC.md`.
The reversible optimizer-state comparison is under
`results/fixed_context_source_fit/adamw_reversible/` and described in
`ADAMW_REVERSIBLE_DIAGNOSTIC.md`.
The context-repeatability and leave-one-context-out test is in
`TARGET_CONTEXT_CONSISTENCY.md` and `results/target_context_consistency/`.
The per-motion gradient screen is in `PER_EXAMPLE_GRADIENT_CONFLICT.md` and
`results/per_example_gradient_conflict/`.
The reversible gated update is in `REVERSIBLE_PER_EXAMPLE_GATE.md` and
`results/reversible_per_example_gate/`.
