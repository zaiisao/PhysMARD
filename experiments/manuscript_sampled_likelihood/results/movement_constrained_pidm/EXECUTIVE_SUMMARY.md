# Executive summary — movement-constrained PIDM diagnostic

## Result

The constrained PIDM candidates do **not** show a reliable held-out sticking-speed advantage over scalar attenuation of the existing PIDM update at a calibration-matched root-trajectory drift. Effects are small and mixed across checkpoints, estimators, seeds, and blocks. The frontier is useful as a feasibility diagnostic, but it does not establish a superior constrained correction.

## Calibration-matched comparison

`delta_stick` is constrained candidate minus matched scalar/native control, so negative values favor the constrained candidate. The script matched by calibration root drift and selected the scalar comparator using calibration sticking speed. Across all matched candidate/block comparisons:

| Checkpoint / estimator | Matches | Constrained lower sticking speed | Mean Δ sticking speed | Mean Δ held-out root drift |
|---|---:|---:|---:|---:|
| A / B | 10 | 3/10 | −0.000065 m/s | +0.000147 m/s |
| A / C | 9 | 4/9 | +0.000025 m/s | −0.000120 m/s |
| P0 / B | 3 | 1/3 | +0.000051 m/s | −0.000009 m/s |
| P0 / C | 3 | 1/3 | −0.000025 m/s | +0.000018 m/s |

Only 1–4 matches per group met both the candidate's calibration and held-out constraint thresholds. In those fully feasible subsets, sample counts were too small for a strong conclusion and no consistent sticking-speed advantage appeared. The exact rows are in `calibration_matched_comparisons.csv`.

## Reading the frontier

- Scalar attenuation itself changed held-out sticking speed only slightly, generally by fractions of a millimeter per second.
- Some constrained candidates reached lower root-trajectory error or similar sticking speed, but these trade-offs were not consistent across checkpoint and estimator. For example, P0/C projected candidates tended to have higher root drift and slightly higher sticking speed than native, while A/C showed modest root-drift reductions with sticking changes comparable to scalar attenuation.
- Source-cluster bootstrap intervals versus native are in `paired_source_bootstrap.csv`. They are exploratory and often include zero. The calibration-matched table has only a few blocks per group and is not evidence of broad generalization.
- The projected `C_*` parameter displacements are direct reversible interventions, not an AdamW training rule. The experiment does not show that a persistent constrained optimizer would behave the same way.

## Decision

This diagnostic does not justify preferring constrained PIDM over scalar attenuation. It also does not rule out better corrections outside the script's low-rank local subspace. No training or checkpoint modification was performed.
