# Experiment report

## Execution

The requested scripts ran from commit 17236f6 in the independent research worktree. GPU 0 was an NVIDIA RTX A6000. Host CUDA was verified with the MARDM Python environment using PyTorch 2.2.0. The sandbox lacked NVIDIA devices, so the commands ran in the host execution environment. Other GPU jobs were left running. Both scripts exited successfully without compatibility changes.

The offline script was run with the specified CSV and stdout saved as offline_teacher_audit_independent.json. The GPU command used cuda:0, 8 source and 8 held-out motions, 8 steps, radius 0.10, passes 0 and 8, diffusion time 24 and 3 individual sources. The manifest records the seed, indices and paths. No checkpoint was written. Each fit restored the original parameters.

## Measurements

The oracle projects the current decoded prediction with fixed contact intent and geometry. It accepts an improving latent step only within 5 mm root and non-contact coordinate RMSE and 10 mm maximum bone-length change. The correction is masked to the current uncommitted tokens. A no-op has zero target and undefined recovery. The archive teacher and its residual are constructed from the archived motion. Native and forward-noised archive inputs share the captured outer context, guidance and timestep.

Recovery is 1 minus squared prediction error to the self target divided by squared target displacement. Zero means no improvement over the frozen prediction, and negative values indicate worse error. Alignment is the cosine between actual and desired latent displacements. Speed gain is baseline minus corrected fixed-intent support speed in m/s. Root and other RMSE and maximum bone change are measured in meters. Free-speed delta is corrected minus baseline speed in m/s. Root travel delta is horizontal path-length change in meters. Free-speed values are undefined where no free transitions exist.

The source proxy pass-0 fit uses 6/8 feasible targets. The native pass-0 fit uses 7/8. Held-out native passes 0 and 8 each have 6/8 feasible targets. Proxy pass 8 has 8/8 source and 7/8 held-out feasible targets. Native source pass 8 has 7/8. Held-out proxy pass 0 has 6/8. All remaining cases are no improving feasible alpha. The offline panel contains 237 nonzero and 83 no-op rows, with repeated plans per source. Mean reduction across all rows was 27.3%, and 36.9% on the selected nonzero rows. Five offline rows exceeded 10 mm bone change, with a maximum of 10.151 mm. All 55 worsening rows were no-ops with small round-trip differences. The offline panel is descriptive.

## Source fitting

Means below include feasible targets only. Root, other and bone columns are in mm. Free delta and speed gain are in m/s. Parameter delta is actual L2 displacement, rounded from fit history. The radius cap was 0.10 for every arm.

| Fit and evaluation | n | Recovery | Alignment | Parameter delta | Speed gain | Root | Other | Bone | Free delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Restricted absolute, proxy | 6 | −25.523 | 0.073 | 0.1000 | 0.13376 | 67.77 | 72.58 | 36.04 | −0.14047 |
| Restricted residual, proxy | 6 | 0.023 | 0.198 | 0.00512 | 0.00589 | 2.40 | 2.48 | 1.46 | −0.00489 |
| Restricted self, proxy | 6 | 0.105 | 0.379 | 0.01215 | 0.01044 | 3.00 | 3.18 | 1.87 | −0.00585 |
| Expanded self, proxy | 6 | 0.222 | 0.539 | 0.01447 | 0.01535 | 2.80 | 2.99 | 2.36 | −0.00588 |
| Restricted self, native | 7 | 0.023 | 0.226 | 0.00215 | 0.00228 | 2.77 | 2.78 | 0.36 | −0.00149 |
| Expanded self, native | 7 | 0.079 | 0.417 | 0.00357 | 0.00440 | 3.39 | 3.40 | 0.58 | −0.00234 |

Oracle speed gains were 0.10656 m/s on source proxy and 0.08894 m/s on source native states. Absolute fitting also produced root travel change −0.1544 m. Its speed gain alone is misleading given the preservation violations. Restricted reconstruction fitting was similarly disruptive, with recovery −25.426 and root RMSE 65.92 mm.

The restricted subset contained 13,701,728 parameters and the expanded subset 276,314,464. Individual source fits for indices 122, 62 and 103 gave restricted recoveries 0.144, 0.226 and 0.324, and expanded recoveries 0.482, 0.235 and 0.477. Their shared counterparts were 0.067, 0.194 and 0.205 for restricted and 0.431, 0.301 and 0.326 for expanded. Individual fitting did not improve every expanded example. Individual displacement ranged from 0.00615 to 0.01445. Some fitted motions exceeded preservation limits, including index 62 with 23.8 mm restricted and 49.8 mm expanded root RMSE. The oracle constraints do not constrain fitted predictions.

## Held-out native states

The following values use feasible records only. All rows have n = 6. Fits use pass 0 source states and are evaluated on fixed captured contexts. Root, other and bone are in mm.

| Fit | Pass | Recovery | Alignment | Speed gain m/s | Root | Other | Bone | Free delta m/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Restricted proxy | 0 | −0.00649 | 0.022 | 0.00099 | 2.05 | 2.06 | 0.82 | −0.00095 |
| Expanded proxy | 0 | −0.01095 | 0.033 | 0.00114 | 1.98 | 2.00 | 1.17 | −0.00215 |
| Restricted native | 0 | 0.00118 | 0.042 | 0.00014 | 0.43 | 0.45 | 0.32 | −0.00033 |
| Expanded native | 0 | 0.00444 | 0.079 | 0.00046 | 0.44 | 0.45 | 0.46 | −0.00065 |
| Restricted native | 8 | 0.00002 | −0.009 | 0.00001 | 0.13 | 0.13 | 0.16 | 0.00019 |
| Expanded native | 8 | 0.00127 | 0.062 | 0.00012 | 0.12 | 0.12 | 0.31 | −0.00022 |

Oracle gains were 0.09043 and 0.06379 m/s at passes 0 and 8. Held-out native pass-0 oracle root and other RMSE were 1.42 and 1.49 mm, mean maximum bone change 5.83 mm and free delta +0.00262 m/s. The restricted and expanded native fits had root travel deltas −0.00020 and −0.00070 m at pass 0. Undefined free-phase values are omitted from that metric's mean.

## Interpretation and uncertainty

The native replay parity error was zero. Source fits and held-out evaluations use distinct motion IDs. The script records every target, fit, step and paired contrast. derived_statistics.json adds source-level bootstrap intervals with 4,000 resamples. These intervals describe this small selected panel and fixed fits. They omit variation from refitting, checkpoint choice, noise seeds and panel selection. Pass-specific feasible subsets can differ.

The self target improves source recovery relative to archive residuals, while held-out native recovery remains small. The native fit has a source advantage on native states, with uncertain held-out recovery gains. The forward-noised archive is a proxy for training inputs. These results cannot establish exposure bias. Eight bounded projected-gradient steps with backtracking are not an exact Jacobian-rank measurement or persistent training. Algorithm choice and the realized displacement remain alternative explanations.

Run summarize_independent.py from the repository root with the MARDM Python environment to regenerate the derived statistics. The original script outputs and execution log are in this directory. FAILURE_MECHANISM_MATRIX.md records the proposed mechanisms and minimal discriminating follow-ups.
