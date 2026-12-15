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

The original A run is unaffected because it has no auxiliary physical path. Its checkpoints may be reused as the native-only reference. The original B/C runs, logs, and checkpoints are retained in server storage for provenance, but are marked invalid for corrected comparisons because of the double denormalization and, for C, the incorrect gradient-tail depth. Corrected B/C restarts used a separate output root, began from the original P0 checkpoint with matching inherited optimizer initialization, and used the corrected coefficients above. No old artifacts were overwritten.

Corrected B completed +1,000. Its monitored weighted auxiliary/native gradient ratios at +100, +200, +300, +400, +500, +600, +700, +800, +900, and +1,000 were 1.18, 0.57, 0.032, 0.019, 0.049, 0.287, 0.154, 0.351, 0.241, and 0.190. Cosines varied by batch and were generally small. This confirms that initialization calibration did not predict a stable per-update ratio. The coefficient was held constant as specified, and the diagnostics did not modify updates.

Corrected C reached a valid +300 checkpoint and was stopped after continued root/relative component-energy inflation. The +300 batch had root energy 2.59, relative energy 3.46, world energy 1.11, denominator 6.05, and coordination ratio 0.184. Immediately preceding batches also had root and relative energies above 1.5 and denominator above 4. The objective value fell as these energies grew, consistent with denominator exploitation. The +300 checkpoint and full saved history are preserved. Updates after +300 were not saved and were discarded when stopping.

Training logs measure separate native and auxiliary gradient norms, weighted auxiliary/native ratio, and their cosine every 100 updates on the actual training batch. These measurements are diagnostic and do not modify gradients or optimizer updates. Corrected raw/EMA generation evaluation is complete for B+1,000 vs A+1,000 and C+300 vs A+300 on the paired eight-motion panel.

The corrected generation screen found no support for extending B to +3,000. Raw B−A at +1,000 increased fixed-path sticking speed by 0.052 m/s [0.008, 0.099] and root path by 0.381 m [0.206, 0.529]. EMA B−A changes in fixed sticking speed (+0.007 m/s [−0.025, 0.049]) and root path (+0.076 m [−0.018, 0.155]) were unresolved. The EMA difference-in-differences for slide-minus-stick target speed was +0.010 m/s [−0.036, 0.063], also unresolved.

Raw C−A at +300 showed severe degradation in fixed sticking speed (+1.173 m/s [0.911, 1.465]), root path (+5.56 m [3.37, 8.39]), near-floor speed (+1.076 m/s [0.695, 1.555]), and CLIP alignment (−0.313 [−0.453, −0.182]). EMA C−A physical changes were smaller and mostly unresolved, but the raw checkpoint and training trace support stopping C. Full compact results and the small-panel limitation are documented in `results/corrected_progress/INTERMEDIATE_GENERATION_REPORT.md`.

## Files

* `campaign.py` contains the corrected coordinate contract, keyword-only reverse-chain API, tail-count assertion, and periodic gradient-strength logging.
* `preflight.py` is unchanged in experimental design and calls the corrected shared helpers.
* `test_campaign_regressions.py` contains the four requested minimal regression tests.
* `results/preflight_corrected/` contains the corrected preflight manifest, numerical rows, and report.
* `CONFIG.json` records corrected coefficients and invalidates the earlier B/C auxiliary calibration.

The preflight is an implementation and stability gate, not evidence that either objective improves physical generation.
