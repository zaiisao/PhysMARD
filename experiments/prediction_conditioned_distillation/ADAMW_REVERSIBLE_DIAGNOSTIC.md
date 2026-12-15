# Reversible AdamW response to the fixed-target conflict

## Question and comparison

The nearest completed result is the repeated fixed-context source-fit experiment in `SOURCE_FIT_DIAGNOSTIC.md`. That experiment measured native and auxiliary gradients and ran 300 updates, but its gradient cosine was Euclidean. This bounded comparison asks whether the saved AdamW moments and diagonal preconditioning preserve or alter that conflict in an actual next-step parameter displacement.

From each matched native-only A and native-plus-target C checkpoint at +300, the diagnostic restored the exact raw trainable parameters and AdamW state. For each of two fixed training contexts, it applied one reversible step using either the native objective alone or the native objective plus the original fixed-target coefficient. Both branches began with identical parameters, moments, learning rate, fixed context, and stochastic replay. The eight disjoint validation sources were evaluated after each branch. No checkpoint was modified or saved. The complete contexts and checkpoint hashes are in the manifest.

Execution used the MARDM Python 2.2.0 CUDA environment on GPU 0, an NVIDIA RTX A6000. No training or native generation was performed.

## Results

At the C +300 checkpoint, native and target gradients remained almost exactly opposed on the two calibration contexts, with cosines `−0.99969` and `−0.99926`. Weighted target-to-native gradient norm ratios were `1.001` and `0.998`. The resulting AdamW combined update was much smaller than the native-only update, at `0.0128` versus `0.0472` parameter L2 for context 0 and `0.0118` versus `0.0269` for context 1. The incremental combined-minus-native update was nearly opposite the native update, with cosines `−0.963` and `−0.899`. The saved moments therefore did not neutralize the conflict.

At A +300, the native gradient had become very small relative to the correction gradient. Weighted norm ratios were `51.4` and `30.3`. Adding the correction term enlarged the actual AdamW displacement from `0.0136` to `0.0586` and from `0.0127` to `0.0335`. This is a warning that the fixed coefficient can dominate when the native gradient collapses. It is not evidence that the larger update is useful.

The one-step decoded changes were small. On seen context 0, combined versus native update changed mean target-recovery score by `+1.55` at C and `+3.04` at A, while support speed changed by only `−0.00059 m/s` and `−0.00105 m/s`. Context 1 changes were smaller. These normalized recovery values have unstable denominators for small correction targets and should not be read as substantial physical correction.

On the eight held-out sources, excluding one no-op target from recovery, combined-minus-native recovery averaged `+0.027` and `+0.003` at C across the two contexts. Support-speed changes were only `−0.00011` and `−0.00002 m/s`. Across the same held-out rows, combined and native updates had nearly indistinguishable root and non-contact response RMSE. This is a one-step, eight-source evaluation with no inference over independent training runs. It does not establish generalization or generation improvement.

## Interpretation and decision

The fixed-target conflict is expressed in actual AdamW displacement, not just raw gradient cosine. At the C state, the correction increment opposes the native update and strongly attenuates it. At the A state, the correction dominates because the native gradient is tiny. Neither behavior produced meaningful held-out physical response in this bounded step.

This closes the immediate optimizer-preconditioning question. It does not justify another continuation using the same fixed target and coefficient, an optimizer-only adjustment, or rollout distillation. No experiment in this campaign produced improved uncorrected native generation. A future candidate would need a materially different target or objective compatibility mechanism and would need to pass positive absolute source recovery plus disjoint held-out recovery before any training extension.

## Files

- `results/fixed_context_source_fit/adamw_reversible/per_motion.csv` has paired per-source one-step responses.
- `results/fixed_context_source_fit/adamw_reversible/update_summary.csv` has update norms and cosines.
- `results/fixed_context_source_fit/adamw_reversible/manifest.json` records exact checkpoint/context hashes, device, coefficient, and reversibility scope.
- `reversible_adamw_conflict.py` reproduces the diagnostic.
