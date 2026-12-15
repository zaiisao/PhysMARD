# Movement-constrained PIDM: frozen diagnostic

All points are actual finite native MAR interventions; C uses direct low-rank projected displacements, not AdamW. Calibration chooses candidates; holdout is not used in the solver. Constraints refer to the frozen checkpoint. A and B are replayed only as paired controls.

| Checkpoint | Estimator | Arm | Blocks | Root RMS | Stick speed | Cal feasible | Holdout feasible |
|---|---|---|---:|---:|---:|---:|---:|
| A | B | A_native | 4 | 0.0251057 | 0.515626 |  |  |
| A | B | B_0.125 | 4 | 0.0251186 | 0.515608 |  |  |
| A | B | B_0.250 | 4 | 0.0251685 | 0.5156 |  |  |
| A | B | B_0.500 | 4 | 0.0253071 | 0.515525 |  |  |
| A | B | B_0.750 | 4 | 0.0254561 | 0.515551 |  |  |
| A | B | B_1.00 | 4 | 0.025711 | 0.515556 |  |  |
| A | B | C_0.25 | 4 | 0.0236836 | 0.515376 | 0.5 | 0.5 |
| A | B | C_0.50 | 4 | 0.0241755 | 0.515521 | 0.5 | 0.5 |
| A | B | C_0.75 | 4 | 0.0248952 | 0.515566 | 0.5 | 0.5 |
| A | B | C_1.00 | 4 | 0.0257111 | 0.515557 | 1.0 | 0.5 |
| A | B | C_min_drift | 4 | 0.0241942 | 0.517172 | 0.5 | 0.25 |
| A | B | initial | 4 | 0 | 0.516421 |  |  |
| A | C | A_native | 4 | 0.0251057 | 0.515626 |  |  |
| A | C | B_0.125 | 4 | 0.0247974 | 0.515518 |  |  |
| A | C | B_0.250 | 4 | 0.024454 | 0.515528 |  |  |
| A | C | B_0.500 | 4 | 0.0238882 | 0.515388 |  |  |
| A | C | B_0.750 | 4 | 0.0233812 | 0.5153 |  |  |
| A | C | B_1.00 | 4 | 0.0229871 | 0.515323 |  |  |
| A | C | C_0.25 | 4 | 0.0203493 | 0.515401 | 0.75 | 0.5 |
| A | C | C_0.50 | 4 | 0.0211984 | 0.515354 | 0.5 | 0.5 |
| A | C | C_0.75 | 4 | 0.022012 | 0.515306 | 0.5 | 0.75 |
| A | C | C_1.00 | 4 | 0.0229866 | 0.515321 | 1.0 | 0.75 |
| A | C | C_min_drift | 4 | 0.0204291 | 0.515341 | 0.75 | 0.5 |
| A | C | initial | 4 | 0 | 0.516421 |  |  |
| P0 | B | A_native | 4 | 0.120615 | 0.529457 |  |  |
| P0 | B | B_0.125 | 4 | 0.120147 | 0.529279 |  |  |
| P0 | B | B_0.250 | 4 | 0.119663 | 0.529166 |  |  |
| P0 | B | B_0.500 | 4 | 0.118728 | 0.528999 |  |  |
| P0 | B | B_0.750 | 4 | 0.117846 | 0.528849 |  |  |
| P0 | B | B_1.00 | 4 | 0.117047 | 0.528827 |  |  |
| P0 | B | C_0.25 | 4 | 0.120408 | 0.529273 | 0.25 | 0.0 |
| P0 | B | C_0.50 | 4 | 0.117883 | 0.52879 | 0.5 | 0.25 |
| P0 | B | C_0.75 | 4 | 0.117411 | 0.528819 | 0.25 | 0.25 |
| P0 | B | C_1.00 | 4 | 0.11705 | 0.528825 | 0.75 | 0.25 |
| P0 | B | C_min_drift | 4 | 0.165645 | 0.52929 | 0.75 | 0.0 |
| P0 | B | initial | 4 | 0 | 0.50929 |  |  |
| P0 | C | A_native | 4 | 0.120615 | 0.529457 |  |  |
| P0 | C | B_0.125 | 4 | 0.120915 | 0.529466 |  |  |
| P0 | C | B_0.250 | 4 | 0.121229 | 0.529505 |  |  |
| P0 | C | B_0.500 | 4 | 0.122175 | 0.529543 |  |  |
| P0 | C | B_0.750 | 4 | 0.123521 | 0.529688 |  |  |
| P0 | C | B_1.00 | 4 | 0.125168 | 0.529915 |  |  |
| P0 | C | C_0.25 | 4 | 0.129978 | 0.530501 | 0.5 | 0.0 |
| P0 | C | C_0.50 | 4 | 0.127995 | 0.530205 | 0.75 | 0.0 |
| P0 | C | C_0.75 | 4 | 0.126585 | 0.529992 | 0.75 | 0.25 |
| P0 | C | C_1.00 | 4 | 0.125181 | 0.529895 | 1.0 | 0.25 |
| P0 | C | C_min_drift | 4 | 0.128045 | 0.530817 | 0.75 | 0.0 |
| P0 | C | initial | 4 | 0 | 0.50929 |  |  |

Calibration-matched comparisons are in calibration_matched_comparisons.csv (negative delta_stick favors C, delta_drift reports held-out movement difference). No matching comparator means no valid calibration comparison, not a win. See paired_source_bootstrap.csv for source-clustered intervals versus native. The plot is descriptive over blocks, not a proof of dominance. A failed low-rank local projection does not rule out globally feasible directions. No training was performed.
