# GT/corruption fixed-posterior directional loss landscape

All gradients are with respect to denormalized physical RIC features. Baseline P3 q_mu geometry is fixed for both P3 scores. `p3_measurement_nll` averages emission log densities under baseline soft state marginals; `p3_marginal_nll` instead exactly sums over the seven-state chain under the normalized P3 text/geometry prior, allowing the state posterior to reassign under each perturbed motion. B6 measurement scores use baseline P3 state marginals. One baseline FFBS path and geometry are held fixed for Eq.51. The conditions move the full root/skeleton rigidly, preserving leg geometry. Bootstrap intervals resample 32 source motions after pairing each source condition.

For `d = corrupted - reference`, a positive derivative at the reference means the objective rises locally under corruption. A positive gradient cosine at the corrupted point means gradient descent points toward the reference along this one-dimensional corruption ray. The 5%/10% probes normalize a feature-space negative-gradient step to that fraction of the corruption L2 norm.

## Directional and finite-step summary

| Route | Condition | Objective | Finite Δ | dL at reference / ||d|| | Recovery cosine at corrupted | 10% step reduces origin distance | dL-positive source fraction | N |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gt | root_drift_006mps | p3_measurement_nll | +170.1 [+143.3, +196.9] | -44.18 [-197.1, +95.77] | +0.7299 [+0.6591, +0.7981] | +0.07072 [+0.06308, +0.07788] | 0.53 | 32 |
| gt | root_drift_006mps | p3_marginal_nll | +163.2 [+136.2, +191.1] | -44.18 [-197.8, +96.54] | +0.7222 [+0.6483, +0.7915] | +0.06991 [+0.06212, +0.07743] | 0.53 | 32 |
| gt | root_drift_006mps | b6_measurement_nll | +1504 [+1274, +1746] | -103.8 [-1281, +1037] | +0.7285 [+0.6574, +0.7975] | +0.07057 [+0.06287, +0.07785] | 0.53 | 32 |
| gt | root_drift_006mps | eq51_total | +340.8 [+286.3, +394] | -68.77 [-365.4, +217.8] | +0.7056 [+0.6304, +0.7756] | +0.06813 [+0.0601, +0.07573] | 0.50 | 32 |
| gt | root_drift_006mps | eq51_velocity | +340.8 [+288.3, +395.8] | -68.77 [-366.6, +212.6] | +0.7081 [+0.6322, +0.7791] | +0.0684 [+0.06051, +0.07624] | 0.50 | 32 |
| gt | root_drift_006mps | eq51_height | +3.189e-06 [-2.988e-07, +8.106e-06] | -9.463e-06 [-2.884e-05, +5.302e-07] | -4.607e-09 [-1.341e-08, +2.287e-10] | — | 0.22 | 32 |
| gt | root_drift_006mps | eq51_pitch | +8.561e-06 [-2.868e-06, +2.158e-05] | +1.664e-05 [+6.432e-06, +2.835e-05] | +8.529e-09 [+3.311e-09, +1.495e-08] | — | 0.41 | 32 |
| gt | root_drift_015mps | p3_measurement_nll | +1067 [+905.7, +1231] | -44.18 [-196.7, +97.97] | +0.838 [+0.7726, +0.8907] | +0.08236 [+0.07561, +0.08804] | 0.53 | 32 |
| gt | root_drift_015mps | p3_marginal_nll | +888 [+730.4, +1052] | -44.18 [-197.4, +97] | +0.7307 [+0.6557, +0.799] | +0.07083 [+0.06288, +0.07846] | 0.53 | 32 |
| gt | root_drift_015mps | b6_measurement_nll | +9403 [+7961, +1.088e+04] | -103.8 [-1265, +1056] | +0.8335 [+0.7675, +0.8859] | +0.08188 [+0.07473, +0.08765] | 0.53 | 32 |
| gt | root_drift_015mps | eq51_total | +2136 [+1824, +2465] | -68.77 [-366.1, +210.3] | +0.8166 [+0.7529, +0.8722] | +0.08003 [+0.07318, +0.08589] | 0.50 | 32 |
| gt | root_drift_015mps | eq51_velocity | +2136 [+1818, +2461] | -68.77 [-363.4, +214.8] | +0.8173 [+0.7535, +0.8722] | +0.08011 [+0.0733, +0.08603] | 0.50 | 32 |
| gt | root_drift_015mps | eq51_height | +4.679e-06 [-9.835e-07, +1.341e-05] | -3.785e-06 [-1.152e-05, +2.18e-07] | -1.843e-09 [-5.361e-09, +8.877e-11] | — | 0.22 | 32 |
| gt | root_drift_015mps | eq51_pitch | +2.079e-06 [-3.733e-06, +8.896e-06] | +6.657e-06 [+2.592e-06, +1.123e-05] | +3.412e-09 [+1.284e-09, +5.951e-09] | — | 0.41 | 32 |
| gt | root_jitter_5mm_3hz | p3_measurement_nll | +200.2 [+169.8, +230.8] | +103 [+26.98, +178.3] | +0.6666 [+0.6059, +0.7222] | +0.06385 [+0.0576, +0.0698] | 0.75 | 32 |
| gt | root_jitter_5mm_3hz | p3_marginal_nll | +191.6 [+160.8, +222.6] | +103 [+29.02, +179.8] | +0.6548 [+0.591, +0.7131] | +0.06261 [+0.05588, +0.0688] | 0.75 | 32 |
| gt | root_jitter_5mm_3hz | b6_measurement_nll | +1759 [+1495, +2031] | +914.6 [+241.8, +1585] | +0.6632 [+0.6018, +0.7196] | +0.06349 [+0.05697, +0.06924] | 0.72 | 32 |
| gt | root_jitter_5mm_3hz | eq51_total | +400 [+339.4, +459.1] | +185.2 [+14.01, +357.7] | +0.6504 [+0.5883, +0.708] | +0.06214 [+0.05565, +0.06826] | 0.72 | 32 |
| gt | root_jitter_5mm_3hz | eq51_velocity | +400 [+341.7, +459.2] | +185.2 [+14.86, +355.6] | +0.6521 [+0.5908, +0.7097] | +0.06232 [+0.05581, +0.06838] | 0.72 | 32 |
| gt | root_jitter_5mm_3hz | eq51_height | +3.874e-07 [-9.537e-07, +1.55e-06] | -8.859e-06 [-2.705e-05, +5.02e-07] | -4.312e-09 [-1.259e-08, +1.979e-10] | — | 0.22 | 32 |
| gt | root_jitter_5mm_3hz | eq51_pitch | +6.862e-06 [-1.021e-06, +1.532e-05] | +1.555e-05 [+6.102e-06, +2.666e-05] | +7.966e-09 [+3.11e-09, +1.386e-08] | — | 0.41 | 32 |
| gt | heading_drift_020rad | p3_measurement_nll | +7.789 [+4.712, +11.6] | +16.59 [-50.2, +83] | +0.1645 [+0.1093, +0.2317] | +0.01169 [+0.005903, +0.01844] | 0.56 | 32 |
| gt | heading_drift_020rad | p3_marginal_nll | +7.149 [+4.264, +10.8] | +16.59 [-50.74, +81.54] | +0.1577 [+0.1012, +0.2253] | +0.01101 [+0.005259, +0.01793] | 0.56 | 32 |
| gt | heading_drift_020rad | b6_measurement_nll | +68.7 [+42.16, +102.3] | +186.9 [-246.6, +629.4] | +0.1595 [+0.1069, +0.2245] | +0.01116 [+0.00581, +0.01796] | 0.59 | 32 |
| gt | heading_drift_020rad | eq51_total | +16.6 [+9.762, +25.51] | +77.24 [-83.17, +245.4] | +0.1616 [+0.1054, +0.2267] | +0.01139 [+0.005683, +0.01824] | 0.59 | 32 |
| gt | heading_drift_020rad | eq51_velocity | +16.6 [+9.805, +25.28] | +77.25 [-81.18, +246.4] | +0.1638 [+0.1065, +0.2311] | +0.01162 [+0.005872, +0.01853] | 0.59 | 32 |
| gt | heading_drift_020rad | eq51_height | +1.103e-06 [-1.729e-06, +4.232e-06] | -1.336e-06 [-4.899e-05, +3.238e-05] | -3.922e-09 [-4.128e-08, +3.597e-08] | — | 0.50 | 32 |
| gt | heading_drift_020rad | eq51_pitch | -6.571e-06 [-1.76e-05, +3.07e-06] | +0.0001393 [-6.768e-05, +0.0004191] | -3.719e-08 [-1.218e-07, +4.03e-08] | — | 0.34 | 32 |
| gt | root_raise_30mm | p3_measurement_nll | +168.1 [+124.4, +217.9] | +16.77 [-9.403, +45.63] | +0.03603 [+0.03007, +0.04241] | -0.001395 [-0.002003, -0.0007794] | 0.50 | 32 |
| gt | root_raise_30mm | p3_marginal_nll | +132.6 [+95.69, +175.9] | +16.75 [-8.299, +44.71] | +0.03052 [+0.02401, +0.03746] | -0.001945 [-0.002584, -0.001259] | 0.50 | 32 |
| gt | root_raise_30mm | b6_measurement_nll | +2093 [+1721, +2489] | +546.6 [+378.7, +732.5] | +0.04268 [+0.03479, +0.05147] | -0.0007289 [-0.001499, +0.0001315] | 0.94 | 32 |
| gt | root_raise_30mm | eq51_total | +339.1 [+251.8, +437.5] | +34.85 [-15.69, +92.51] | +0.03463 [+0.02847, +0.04098] | -0.001534 [-0.00215, -0.0008889] | 0.50 | 32 |
| gt | root_raise_30mm | eq51_velocity | +2.439e-05 [-6.109e-06, +6.336e-05] | +1.722e-06 [-5.905e-07, +5.295e-06] | +1.441e-10 [-1.845e-11, +3.969e-10] | -0.004988 [-0.004988, -0.004988] | 0.50 | 32 |
| gt | root_raise_30mm | eq51_height | +339.1 [+252.7, +435.4] | +34.85 [-17.19, +92.83] | +0.2711 [+0.2569, +0.2855] | — | 0.50 | 32 |
| gt | root_raise_30mm | eq51_pitch | +1.263e-06 [-8.74e-06, +1.05e-05] | -8.781e-07 [-4.262e-06, +1.84e-06] | +3.486e-10 [-1.14e-09, +1.758e-09] | — | 0.50 | 32 |
| ae | root_drift_006mps | p3_measurement_nll | +171.6 [+143.6, +201] | +23.34 [-168.6, +214] | +0.6781 [+0.6104, +0.7435] | +0.06514 [+0.05794, +0.07197] | 0.53 | 32 |
| ae | root_drift_006mps | p3_marginal_nll | +163.2 [+134.5, +192.9] | +23.38 [-172, +212.3] | +0.6648 [+0.5953, +0.733] | +0.06374 [+0.05637, +0.071] | 0.53 | 32 |
| ae | root_drift_006mps | b6_measurement_nll | +1517 [+1269, +1774] | +499.9 [-1069, +2109] | +0.6737 [+0.6033, +0.7392] | +0.06468 [+0.05736, +0.07171] | 0.50 | 32 |
| ae | root_drift_006mps | eq51_total | +343.7 [+286.6, +402.4] | +59.87 [-300.6, +419.9] | +0.6591 [+0.5885, +0.7264] | +0.06313 [+0.05562, +0.07022] | 0.53 | 32 |
| ae | root_drift_006mps | eq51_velocity | +343.7 [+287.8, +400.7] | +59.87 [-302.5, +412.4] | +0.6613 [+0.5913, +0.7297] | +0.06336 [+0.056, +0.07038] | 0.53 | 32 |
| ae | root_drift_006mps | eq51_height | +1.997e-06 [-8.643e-07, +6.527e-06] | -4.523e-06 [-1.924e-05, +4.067e-06] | -1.291e-09 [-8.434e-09, +3.312e-09] | — | 0.41 | 32 |
| ae | root_drift_006mps | eq51_pitch | +3.546e-06 [-1.246e-05, +1.94e-05] | +6.417e-06 [-4.383e-06, +1.741e-05] | +2.27e-09 [-2.17e-09, +6.845e-09] | — | 0.34 | 32 |
| ae | root_drift_015mps | p3_measurement_nll | +1066 [+900.5, +1234] | +23.34 [-168.9, +209.9] | +0.8175 [+0.7528, +0.8726] | +0.08013 [+0.07313, +0.08588] | 0.53 | 32 |
| ae | root_drift_015mps | p3_marginal_nll | +865.1 [+706.2, +1033] | +23.38 [-171.8, +214.2] | +0.6958 [+0.6197, +0.7677] | +0.06709 [+0.05898, +0.07477] | 0.53 | 32 |
| ae | root_drift_015mps | b6_measurement_nll | +9387 [+7863, +1.091e+04] | +499.9 [-1072, +2075] | +0.8112 [+0.7415, +0.8682] | +0.07946 [+0.07207, +0.0855] | 0.50 | 32 |
| ae | root_drift_015mps | eq51_total | +2135 [+1808, +2473] | +59.87 [-291.8, +415.3] | +0.7983 [+0.733, +0.8553] | +0.07805 [+0.07133, +0.08414] | 0.53 | 32 |
| ae | root_drift_015mps | eq51_velocity | +2135 [+1807, +2468] | +59.87 [-297.4, +416.5] | +0.799 [+0.7352, +0.8559] | +0.07813 [+0.07115, +0.08424] | 0.53 | 32 |
| ae | root_drift_015mps | eq51_height | +1.937e-06 [-3.755e-06, +1.097e-05] | -1.809e-06 [-7.653e-06, +1.629e-06] | -5.162e-10 [-3.39e-09, +1.337e-09] | — | 0.41 | 32 |
| ae | root_drift_015mps | eq51_pitch | +4.761e-06 [-1.343e-05, +2.426e-05] | +2.567e-06 [-1.897e-06, +6.932e-06] | +9.078e-10 [-8.994e-10, +2.695e-09] | — | 0.34 | 32 |
| ae | root_jitter_5mm_3hz | p3_measurement_nll | +198.8 [+169, +228.2] | +115.6 [+34.58, +195.1] | +0.6296 [+0.5708, +0.6842] | +0.0599 [+0.05366, +0.06582] | 0.66 | 32 |
| ae | root_jitter_5mm_3hz | p3_marginal_nll | +188.6 [+158.3, +220] | +115.6 [+36.29, +194.8] | +0.6157 [+0.5533, +0.6766] | +0.05846 [+0.05175, +0.06475] | 0.66 | 32 |
| ae | root_jitter_5mm_3hz | b6_measurement_nll | +1745 [+1475, +2012] | +1024 [+339.6, +1685] | +0.6244 [+0.5639, +0.6803] | +0.05936 [+0.05298, +0.06539] | 0.66 | 32 |
| ae | root_jitter_5mm_3hz | eq51_total | +396.7 [+338.6, +456] | +200.9 [+17.52, +382] | +0.6164 [+0.5558, +0.6738] | +0.05851 [+0.05207, +0.06445] | 0.66 | 32 |
| ae | root_jitter_5mm_3hz | eq51_velocity | +396.7 [+336.6, +457.5] | +200.9 [+13.21, +384] | +0.618 [+0.5573, +0.6748] | +0.05868 [+0.05236, +0.06473] | 0.66 | 32 |
| ae | root_jitter_5mm_3hz | eq51_height | -2.98e-07 [-2.503e-06, +1.907e-06] | -4.237e-06 [-1.795e-05, +3.836e-06] | -1.209e-09 [-7.762e-09, +3.111e-09] | — | 0.41 | 32 |
| ae | root_jitter_5mm_3hz | eq51_pitch | +6.549e-06 [-1.142e-05, +2.516e-05] | +5.988e-06 [-4.241e-06, +1.611e-05] | +2.117e-09 [-2.045e-09, +6.41e-09] | — | 0.34 | 32 |
| ae | heading_drift_020rad | p3_measurement_nll | +6.783 [+4.363, +9.572] | -34.59 [-148.2, +60.55] | +0.1038 [+0.07335, +0.1426] | +0.005452 [+0.002385, +0.009358] | 0.50 | 32 |
| ae | heading_drift_020rad | p3_marginal_nll | +6.079 [+3.856, +8.513] | -34.6 [-147.9, +60.9] | +0.09607 [+0.06548, +0.1338] | +0.004669 [+0.001587, +0.008486] | 0.50 | 32 |
| ae | heading_drift_020rad | b6_measurement_nll | +59.97 [+39.58, +83.71] | -249.2 [-1167, +488.1] | +0.1026 [+0.07318, +0.1387] | +0.00532 [+0.002339, +0.009081] | 0.56 | 32 |
| ae | heading_drift_020rad | eq51_total | +14.38 [+9.24, +20.04] | -24.17 [-260.6, +177.2] | +0.1023 [+0.0731, +0.1407] | +0.005295 [+0.002318, +0.009094] | 0.53 | 32 |
| ae | heading_drift_020rad | eq51_velocity | +14.38 [+9.356, +20.4] | -24.18 [-266.7, +182.3] | +0.1032 [+0.07289, +0.1418] | +0.005381 [+0.002318, +0.009175] | 0.53 | 32 |
| ae | heading_drift_020rad | eq51_height | -8.345e-07 [-5.96e-06, +3.219e-06] | +4.36e-06 [-6.117e-05, +5.678e-05] | +1.239e-08 [-2.641e-08, +5.851e-08] | — | 0.53 | 32 |
| ae | heading_drift_020rad | eq51_pitch | +4.5e-06 [-1.419e-05, +2.159e-05] | +0.0001053 [-0.0001232, +0.0003624] | +6.751e-08 [-1.023e-08, +1.52e-07] | — | 0.62 | 32 |
| ae | root_raise_30mm | p3_measurement_nll | +160.5 [+117.4, +209.9] | +12.14 [-13.47, +41.39] | +0.02338 [+0.02005, +0.02741] | -0.002658 [-0.003, -0.00226] | 0.47 | 32 |
| ae | root_raise_30mm | p3_marginal_nll | +126.2 [+87.99, +170.3] | +12.12 [-13.96, +41.53] | +0.0189 [+0.01553, +0.02269] | -0.003104 [-0.003442, -0.002722] | 0.47 | 32 |
| ae | root_raise_30mm | b6_measurement_nll | +2037 [+1678, +2431] | +511.4 [+345, +699.4] | +0.02773 [+0.02441, +0.03138] | -0.002224 [-0.002551, -0.001851] | 0.94 | 32 |
| ae | root_raise_30mm | eq51_total | +328.2 [+241.1, +428.4] | +27.8 [-24.74, +86.2] | +0.02285 [+0.01935, +0.02687] | -0.002711 [-0.003062, -0.002314] | 0.44 | 32 |
| ae | root_raise_30mm | eq51_velocity | -1.192e-06 [-3.231e-05, +2.754e-05] | +2.311e-06 [+3.091e-07, +4.252e-06] | +1.313e-10 [+1.632e-11, +2.453e-10] | -0.004988 [-0.004988, -0.004988] | 0.66 | 32 |
| ae | root_raise_30mm | eq51_height | +328.2 [+239.2, +428.1] | +27.8 [-24.65, +85.87] | +0.2711 [+0.257, +0.2853] | — | 0.44 | 32 |
| ae | root_raise_30mm | eq51_pitch | -7.309e-06 [-1.81e-05, +1.743e-06] | -8.927e-07 [-4.413e-06, +2.024e-06] | -1.562e-10 [-1.615e-09, +1.146e-09] | — | 0.59 | 32 |

## Interim interpretation

For the 0.15 m/s rigid root-drift corruption on recorded motions, Eq.51 increases by +2.14e+03 [+1.82e+03, +2.47e+03], and the P3 measurement NLL increases by +1.07e+03 [+906, +1.23e+03]. Yet the mean clean-reference directional derivative remains -68.8 [-366, +210] for Eq.51, with a confidence interval spanning zero. At the corrupted point, the recovery cosine becomes +0.817 [+0.753, +0.872]; a 10%-of-corruption-norm step reduces distance to the original motion by +0.08 [+0.0732, +0.0859]. The endpoint corruption is penalized and local descent at the corrupted point points back toward GT, while the first-order signal at GT is not consistently corrective.
For 5 mm, 3 Hz root jitter, the Eq.51 clean-reference derivative is +185 [+14, +358], and the recovery cosine at the corrupted point is +0.65 [+0.588, +0.708]. A 10% normalized negative-gradient step reduces origin distance by +0.0621 [+0.0557, +0.0683]. This is more consistent evidence that these factors reject high-frequency perturbations.
For the 30 mm rigid vertical corruption, Eq.51's height component has a positive recovery cosine (+0.271 [+0.257, +0.285]), while the full Eq.51 gradient is much less aligned (+0.0346 [+0.0285, +0.041]). The normalized 10% full-objective step slightly increases distance to the uncorrupted reference (-0.00153 [-0.00215, -0.000889]). This suggests the aggregate gradient contains large directions outside the simple vertical correction, although the present probe does not identify all of those directions.

The AE route preserves the broad root-drift and jitter patterns. Therefore, the non-monotone landscape is already present on recorded GT features and is not introduced by AE reconstruction. This supports an objective/representation interaction while stopping short of claims about parameter updates or native generation.

## Reading limits

- A positive full endpoint difference can coexist with a negative directional derivative at the clean reference. That indicates a non-monotone local landscape, not a contradiction.
- `p3_marginal_nll` permits state reassignment but holds baseline q-mean geometry fixed. It is a measurement-space likelihood over derived foot measurements, not a normalized density over all 67D motions. The fixed-soft-marginal P3 and B6 scores do not permit reassignment.
- P3 and B6 measurement NLLs use fixed baseline P3 geometry; B6 uses fixed baseline P3 state marginals. This isolates motion sensitivity from geometry re-inference. B6 does not use its own re-inferred contact path here.
- P3 geometry is the deterministic q-mean representative, not a full geometry-posterior integral. B6 and P3 scores have different learned calibration and Gaussian constants, so their absolute values are not compared.
- Finite feature-space steps do not test AE-latent feasibility, denoiser parameter updates, or native generation. They only test local direction under these controlled rigid corruptions.
- P3 ancestry includes the historical path-score indexing defect documented in `POSTERIOR_PROVENANCE_AUDIT.md`.
