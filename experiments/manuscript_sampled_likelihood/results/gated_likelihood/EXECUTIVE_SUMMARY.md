# Executive summary — gated Eq. 51 diagnostics

## Scope

Eight workers completed a frozen, reversible diagnostic on P0 and Arm A, using both one-step (B) and truncated sampled (C) estimators, raw and EMA parameters, and two stochastic seeds. The analysis compares the full Eq. 51 likelihood with successively gated variants. The sampled estimator differentiates through the configured final three transitions. These are gradient/update diagnostics, not persistent training.

## Main findings

- **Removing slide/free-velocity equalities has the clearest favorable signal.** For EMA matrix-gradient responses, `velocity_gated − full_eq51` increased root travel and swing speed in both checkpoints and both estimators. The cancellation metric also increased modestly. Fixed-path sticking-speed changes were close to zero, which is consistent with preserving the sticking term while removing pressure to suppress sliding/free motion. This supports gating those non-sticking velocity equalities when the goal is to avoid motion suppression.
- **The direction-level effect does not translate uniformly to a completed sampled update.** In native MAR reversible responses, B shows modest favorable changes in several movement metrics, while C is smaller and less resolved. The evidence therefore does not establish a general sampled-estimator advantage.
- **Removing airborne-height equality adds little consistent benefit.** Differences between `height_gated` and `velocity_gated` were small. Some penetration summaries increased slightly, so this ablation is not a clear improvement.
- **Removing non-flat pitch is not supported as a general change.** `constraint_only − height_gated` had mixed responses. In several comparisons, penetration increased, and reduced sticking speed co-occurred with reduced motion. Do not infer that this is a better likelihood from its selected metrics alone.
- **Native reconstruction changes were small.** The reported reconstruction-loss contrasts were generally near zero, with isolated small changes. These do not establish a broad reconstruction cost or benefit.

## Interpretation and limits

Results are exploratory. The matrix analysis uses a 12-source panel, two draws, and small calibration/holdout subsets. Reversible native-MAR responses are also limited in panel size. Confidence intervals and source-level pairing are included in the merged summary, but they do not turn this screening study into a definitive generation evaluation. The remaining `constraint_only` group still contains contact height, flat pitch, and sticking velocity, so any residual suppression cannot be attributed to sticking velocity alone.

**Practical conclusion:** the data favor excluding slide/free velocity equalities as a focused safeguard against suppression while retaining sticking supervision. They do not establish that sampled supervision is superior to one-step supervision, nor that deleting airborne-height or non-flat-pitch terms improves final generated motion. No checkpoint was trained or changed.
