# Coordination-oriented sample-based supervision

## Urgent implementation correction

The first B/C campaign used two defective paths. `decode()` returns denormalized AE outputs, but the original `physical_parts()` applied the feature mean and standard deviation again. Also, `reverse_chain(diff, net, x, h, indices, total_k, checkpoint_tail)` was called positionally with `(K, True, tail_checkpoint)`, so `total_k` became `True` and only one tail step was differentiated regardless of the requested K.

The corrected contract is explicit: `physical_parts()` receives already-physical features; `coord_stats()` converts the normalized ground-truth reference once and leaves decoded predictions unchanged. `reverse_chain()` now has keyword-only `total_k` and `checkpoint_tail`, asserts the gradient-enabled tail count, and all call sites name those arguments. The regression suite passes all requested checks, including K=3 versus K=5 graph distinction and exact sampler forward parity.

## Corrected bounded preflight

The corrected preflight ran on an NVIDIA RTX A6000, using the original P0 initializer and inherited optimizer state. It retained the same two calibration motions, four disjoint held-out motion IDs, fixed settings, and reversible-update protocol. The native sampler parity error remained zero. Parameter, optimizer, EMA, and RNG restoration all passed.

| Auxiliary estimator | Recalibrated coefficient | Weighted aux/native gradient norm | Actual incremental AdamW update norm |
|---|---:|---:|---:|
| B, one-step | 0.00393513 | 0.10 | 0.00617 |
| C, sampled K=3 | 0.04726602 | 0.10 | 0.00691 |
| C, sampled K=5 diagnostic | 0.04225343 | 0.10 | 0.00677 |

K=3 remains selected for cost. The sampled estimator still differentiates only the final K inner reverse DDPM transitions, with the prefix and first MAR pass detached and discrete reveal decisions fixed. It is a truncated-gradient approximation.

## Status and artifact interpretation

The original A run is unaffected because it has no auxiliary physical path. Its checkpoints may be reused as the native-only reference. The original B/C runs, logs, and checkpoints are retained in server storage for provenance, but are marked invalid for corrected comparisons because of the double denormalization and, for C, the incorrect gradient-tail depth. Corrected B/C restarts use a separate output root, both begin from the original P0 checkpoint with matching inherited optimizer initialization, and use the corrected coefficients above. No old artifacts are overwritten.

Training logs now measure separate native and auxiliary gradient norms, weighted auxiliary/native ratio, and their cosine every 100 updates on the actual training batch. These measurements are diagnostic and do not modify gradients or optimizer updates.

## Files

* `campaign.py` contains the corrected coordinate contract, keyword-only reverse-chain API, tail-count assertion, and periodic gradient-strength logging.
* `preflight.py` is unchanged in experimental design and calls the corrected shared helpers.
* `test_campaign_regressions.py` contains the four requested minimal regression tests.
* `results/preflight_corrected/` contains the corrected preflight manifest, numerical rows, and report.
* `CONFIG.json` records corrected coefficients and invalidates the earlier B/C auxiliary calibration.

The preflight is an implementation and stability gate, not evidence that either objective improves physical generation.
