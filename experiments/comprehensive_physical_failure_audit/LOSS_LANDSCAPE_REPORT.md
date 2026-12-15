# GT/corruption fixed-posterior directional loss landscape

## State-marginalized P3 extension

A follow-up on the same 32 validation motions and rigid corruption directions computes P3's exact seven-state chain log-partition at fixed baseline q-mean geometry. This permits state reassignment under each corrupted motion. It is compared with the earlier expected measurement NLL using baseline posterior state marginals. At the clean reference, directional derivatives agree to numerical precision. Under 0.15 m/s root drift, exact reassignment reduces the finite P3 corruption penalty by `179.5` nats (95% CI `[-226.3, -137.3]`) and lowers corrupted-point recovery cosine by `0.107` (`[-0.145, -0.074]`). Under 5 mm, 3 Hz jitter, the recovery-cosine change is smaller at `−0.0118` (`[-0.0198, -0.0051]`). Allowing the posterior to call sustained slip a slide weakens that correction signal. This may be appropriate observation classification, but it limits the likelihood's force as an intended-contact penalty. Geometry remains fixed, and P3 ancestry is not resolved by this comparison.

Full paired rows and source-bootstrap summaries are under `results/p3_marginal_landscape/`.

All gradients are with respect to denormalized physical RIC features. Baseline P3 q_mu geometry and soft state marginals are held fixed for P3/B6 measurement scores. One baseline FFBS path and geometry are held fixed for Eq.51. The conditions move the full root/skeleton rigidly, preserving leg geometry. Bootstrap intervals resample 32 source motions after pairing each source condition.

For `d = corrupted - reference`, a positive derivative at the reference means the objective rises locally under corruption. A positive gradient cosine at the corrupted point means gradient descent points toward the reference along this one-dimensional corruption ray. The 5%/10% probes normalize a feature-space negative-gradient step to that fraction of the corruption L2 norm.

## Directional and finite-step summary

| Route | Condition | Objective | Finite Δ | dL at reference / ||d|| | Recovery cosine at corrupted | 10% step reduces origin distance | dL-positive source fraction | N |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gt | root_drift_006mps | p3_measurement_nll | +170.1 [+143.5, +196.8] | -44.18 [-195.4, +99.01] | +0.7299 [+0.6581, +0.7954] | +0.07072 [+0.06299, +0.07795] | 0.53 | 32 |
| gt | root_drift_006mps | b6_measurement_nll | +1504 [+1264, +1744] | -103.8 [-1249, +1050] | +0.7285 [+0.6566, +0.7954] | +0.07057 [+0.06282, +0.07777] | 0.53 | 32 |
| gt | root_drift_006mps | eq51_total | +340.8 [+287.3, +394.5] | -68.77 [-368.2, +211.1] | +0.7056 [+0.6305, +0.777] | +0.06813 [+0.0603, +0.07569] | 0.50 | 32 |
| gt | root_drift_006mps | eq51_velocity | +340.8 [+285.7, +395.5] | -68.77 [-363.6, +208.7] | +0.7081 [+0.6329, +0.7808] | +0.0684 [+0.06042, +0.07596] | 0.50 | 32 |
| gt | root_drift_006mps | eq51_height | +3.189e-06 [-2.682e-07, +7.989e-06] | -9.463e-06 [-2.882e-05, +5.201e-07] | -4.607e-09 [-1.354e-08, +2.171e-10] | — | 0.22 | 32 |
| gt | root_drift_006mps | eq51_pitch | +8.561e-06 [-2.846e-06, +2.094e-05] | +1.664e-05 [+6.539e-06, +2.876e-05] | +8.529e-09 [+3.338e-09, +1.482e-08] | — | 0.41 | 32 |
| gt | root_drift_015mps | p3_measurement_nll | +1067 [+903.4, +1231] | -44.18 [-196.6, +98.95] | +0.838 [+0.7754, +0.8898] | +0.08236 [+0.07552, +0.08792] | 0.53 | 32 |
| gt | root_drift_015mps | b6_measurement_nll | +9403 [+7950, +1.087e+04] | -103.8 [-1265, +1042] | +0.8335 [+0.7673, +0.8876] | +0.08188 [+0.0748, +0.08768] | 0.53 | 32 |
| gt | root_drift_015mps | eq51_total | +2136 [+1815, +2469] | -68.77 [-361.7, +221.3] | +0.8166 [+0.7499, +0.8711] | +0.08003 [+0.07298, +0.08606] | 0.50 | 32 |
| gt | root_drift_015mps | eq51_velocity | +2136 [+1809, +2464] | -68.77 [-366.5, +216.8] | +0.8173 [+0.7533, +0.872] | +0.08011 [+0.07306, +0.08604] | 0.50 | 32 |
| gt | root_drift_015mps | eq51_height | +4.679e-06 [-1.013e-06, +1.362e-05] | -3.785e-06 [-1.154e-05, +2.105e-07] | -1.843e-09 [-5.368e-09, +8.105e-11] | — | 0.22 | 32 |
| gt | root_drift_015mps | eq51_pitch | +2.079e-06 [-3.815e-06, +8.874e-06] | +6.657e-06 [+2.653e-06, +1.126e-05] | +3.412e-09 [+1.305e-09, +5.915e-09] | — | 0.41 | 32 |
| gt | root_jitter_5mm_3hz | p3_measurement_nll | +200.2 [+170, +230.6] | +103 [+26.22, +178.5] | +0.6666 [+0.6052, +0.7223] | +0.06385 [+0.05739, +0.06983] | 0.75 | 32 |
| gt | root_jitter_5mm_3hz | b6_measurement_nll | +1759 [+1490, +2028] | +914.6 [+251.9, +1601] | +0.6632 [+0.6007, +0.7196] | +0.06349 [+0.05702, +0.06938] | 0.72 | 32 |
| gt | root_jitter_5mm_3hz | eq51_total | +400 [+340.2, +459.8] | +185.2 [+13.28, +356.5] | +0.6504 [+0.5894, +0.7089] | +0.06214 [+0.05573, +0.0684] | 0.72 | 32 |
| gt | root_jitter_5mm_3hz | eq51_velocity | +400 [+340.9, +460.4] | +185.2 [+9.963, +353.2] | +0.6521 [+0.5931, +0.7096] | +0.06232 [+0.05593, +0.06842] | 0.72 | 32 |
| gt | root_jitter_5mm_3hz | eq51_height | +3.874e-07 [-9.537e-07, +1.55e-06] | -8.859e-06 [-2.693e-05, +5.093e-07] | -4.312e-09 [-1.257e-08, +1.954e-10] | — | 0.22 | 32 |
| gt | root_jitter_5mm_3hz | eq51_pitch | +6.862e-06 [-1.498e-06, +1.533e-05] | +1.555e-05 [+6.114e-06, +2.666e-05] | +7.966e-09 [+3.064e-09, +1.373e-08] | — | 0.41 | 32 |
| gt | heading_drift_020rad | p3_measurement_nll | +7.789 [+4.711, +11.63] | +16.59 [-51.84, +82.75] | +0.1645 [+0.1085, +0.2317] | +0.01169 [+0.00584, +0.0186] | 0.56 | 32 |
| gt | heading_drift_020rad | b6_measurement_nll | +68.7 [+42.4, +101.9] | +186.9 [-258.5, +627.3] | +0.1595 [+0.107, +0.224] | +0.01116 [+0.005727, +0.0177] | 0.59 | 32 |
| gt | heading_drift_020rad | eq51_total | +16.6 [+9.621, +25.26] | +77.24 [-78.05, +246.8] | +0.1616 [+0.1068, +0.2282] | +0.01139 [+0.005705, +0.01816] | 0.59 | 32 |
| gt | heading_drift_020rad | eq51_velocity | +16.6 [+9.834, +25.1] | +77.25 [-82.99, +248.1] | +0.1638 [+0.1072, +0.2315] | +0.01162 [+0.005865, +0.01868] | 0.59 | 32 |
| gt | heading_drift_020rad | eq51_height | +1.103e-06 [-1.729e-06, +4.262e-06] | -1.336e-06 [-4.652e-05, +3.214e-05] | -3.922e-09 [-4.173e-08, +3.57e-08] | — | 0.50 | 32 |
| gt | heading_drift_020rad | eq51_pitch | -6.571e-06 [-1.745e-05, +2.995e-06] | +0.0001393 [-7.016e-05, +0.0004182] | -3.719e-08 [-1.226e-07, +3.942e-08] | — | 0.34 | 32 |
| gt | root_raise_30mm | p3_measurement_nll | +168.1 [+124.7, +216.6] | +16.77 [-8.796, +45.71] | +0.03603 [+0.02996, +0.04236] | -0.001395 [-0.001982, -0.0007698] | 0.50 | 32 |
| gt | root_raise_30mm | b6_measurement_nll | +2093 [+1736, +2487] | +546.6 [+378.7, +732.7] | +0.04268 [+0.03474, +0.05142] | -0.0007289 [-0.001495, +0.0001397] | 0.94 | 32 |
| gt | root_raise_30mm | eq51_total | +339.1 [+254.4, +439.6] | +34.85 [-16.64, +92.72] | +0.03463 [+0.02859, +0.04114] | -0.001534 [-0.002155, -0.0008976] | 0.50 | 32 |
| gt | root_raise_30mm | eq51_velocity | +2.439e-05 [-5.767e-06, +6.51e-05] | +1.722e-06 [-5.927e-07, +5.239e-06] | +1.441e-10 [-1.806e-11, +4.018e-10] | -0.004988 [-0.004988, -0.004988] | 0.50 | 32 |
| gt | root_raise_30mm | eq51_height | +339.1 [+254.1, +436.7] | +34.85 [-17.05, +92.21] | +0.2711 [+0.2566, +0.2851] | — | 0.50 | 32 |
| gt | root_raise_30mm | eq51_pitch | +1.263e-06 [-8.751e-06, +1.049e-05] | -8.781e-07 [-4.28e-06, +1.845e-06] | +3.486e-10 [-1.169e-09, +1.728e-09] | — | 0.50 | 32 |
| ae | root_drift_006mps | p3_measurement_nll | +171.6 [+143.2, +200.9] | +23.34 [-170, +210.5] | +0.6781 [+0.6103, +0.7421] | +0.06514 [+0.05775, +0.07191] | 0.53 | 32 |
| ae | root_drift_006mps | b6_measurement_nll | +1517 [+1264, +1773] | +499.9 [-1047, +2056] | +0.6737 [+0.6036, +0.7403] | +0.06468 [+0.05722, +0.07162] | 0.50 | 32 |
| ae | root_drift_006mps | eq51_total | +343.7 [+288, +400.8] | +59.87 [-300.7, +420.3] | +0.6591 [+0.5882, +0.7248] | +0.06313 [+0.05565, +0.07028] | 0.53 | 32 |
| ae | root_drift_006mps | eq51_velocity | +343.7 [+288.6, +400.5] | +59.87 [-299.2, +417.5] | +0.6613 [+0.5912, +0.7291] | +0.06336 [+0.05596, +0.0707] | 0.53 | 32 |
| ae | root_drift_006mps | eq51_height | +1.997e-06 [-8.047e-07, +6.646e-06] | -4.523e-06 [-1.932e-05, +4.101e-06] | -1.291e-09 [-8.438e-09, +3.346e-09] | — | 0.41 | 32 |
| ae | root_drift_006mps | eq51_pitch | +3.546e-06 [-1.246e-05, +1.919e-05] | +6.417e-06 [-4.408e-06, +1.711e-05] | +2.27e-09 [-2.208e-09, +6.884e-09] | — | 0.34 | 32 |
| ae | root_drift_015mps | p3_measurement_nll | +1066 [+904.3, +1236] | +23.34 [-175.7, +210.5] | +0.8175 [+0.7537, +0.8719] | +0.08013 [+0.07317, +0.08596] | 0.53 | 32 |
| ae | root_drift_015mps | b6_measurement_nll | +9387 [+7890, +1.085e+04] | +499.9 [-1048, +2066] | +0.8112 [+0.7428, +0.8678] | +0.07946 [+0.07232, +0.08568] | 0.50 | 32 |
| ae | root_drift_015mps | eq51_total | +2135 [+1809, +2469] | +59.87 [-301.2, +412.9] | +0.7983 [+0.7342, +0.8552] | +0.07805 [+0.07113, +0.08401] | 0.53 | 32 |
| ae | root_drift_015mps | eq51_velocity | +2135 [+1804, +2464] | +59.87 [-294.6, +417.1] | +0.799 [+0.7344, +0.856] | +0.07813 [+0.07125, +0.08409] | 0.53 | 32 |
| ae | root_drift_015mps | eq51_height | +1.937e-06 [-3.695e-06, +1.124e-05] | -1.809e-06 [-7.707e-06, +1.613e-06] | -5.162e-10 [-3.316e-09, +1.34e-09] | — | 0.41 | 32 |
| ae | root_drift_015mps | eq51_pitch | +4.761e-06 [-1.358e-05, +2.381e-05] | +2.567e-06 [-1.815e-06, +6.814e-06] | +9.078e-10 [-8.495e-10, +2.735e-09] | — | 0.34 | 32 |
| ae | root_jitter_5mm_3hz | p3_measurement_nll | +198.8 [+169.1, +228.6] | +115.6 [+37.14, +194.5] | +0.6296 [+0.5701, +0.685] | +0.0599 [+0.05382, +0.06588] | 0.66 | 32 |
| ae | root_jitter_5mm_3hz | b6_measurement_nll | +1745 [+1487, +2015] | +1024 [+333.8, +1740] | +0.6244 [+0.5636, +0.6801] | +0.05936 [+0.05293, +0.06533] | 0.66 | 32 |
| ae | root_jitter_5mm_3hz | eq51_total | +396.7 [+338.2, +457.3] | +200.9 [+17.59, +389.2] | +0.6164 [+0.556, +0.6743] | +0.05851 [+0.05226, +0.06459] | 0.66 | 32 |
| ae | root_jitter_5mm_3hz | eq51_velocity | +396.7 [+337.3, +456.7] | +200.9 [+22.53, +384.1] | +0.618 [+0.5583, +0.674] | +0.05868 [+0.0521, +0.06464] | 0.66 | 32 |
| ae | root_jitter_5mm_3hz | eq51_height | -2.98e-07 [-2.444e-06, +1.79e-06] | -4.237e-06 [-1.791e-05, +3.798e-06] | -1.209e-09 [-7.913e-09, +3.173e-09] | — | 0.41 | 32 |
| ae | root_jitter_5mm_3hz | eq51_pitch | +6.549e-06 [-1.197e-05, +2.469e-05] | +5.988e-06 [-4.322e-06, +1.579e-05] | +2.117e-09 [-2.04e-09, +6.405e-09] | — | 0.34 | 32 |
| ae | heading_drift_020rad | p3_measurement_nll | +6.783 [+4.348, +9.675] | -34.59 [-150, +63.23] | +0.1038 [+0.0727, +0.1416] | +0.005452 [+0.00232, +0.009414] | 0.50 | 32 |
| ae | heading_drift_020rad | b6_measurement_nll | +59.97 [+39.78, +84.34] | -249.2 [-1196, +486.8] | +0.1026 [+0.07323, +0.1393] | +0.00532 [+0.002358, +0.009081] | 0.56 | 32 |
| ae | heading_drift_020rad | eq51_total | +14.38 [+9.288, +20.09] | -24.17 [-270, +183.3] | +0.1023 [+0.07232, +0.1403] | +0.005295 [+0.002232, +0.00914] | 0.53 | 32 |
| ae | heading_drift_020rad | eq51_velocity | +14.38 [+9.24, +20.04] | -24.18 [-260.6, +177.2] | +0.1032 [+0.07375, +0.1419] | +0.005381 [+0.002387, +0.009216] | 0.53 | 32 |
| ae | heading_drift_020rad | eq51_height | -8.345e-07 [-6.199e-06, +3.219e-06] | +4.36e-06 [-5.981e-05, +5.588e-05] | +1.239e-08 [-2.6e-08, +5.686e-08] | — | 0.53 | 32 |
| ae | heading_drift_020rad | eq51_pitch | +4.5e-06 [-1.314e-05, +2.123e-05] | +0.0001053 [-0.0001247, +0.0003722] | +6.751e-08 [-1.195e-08, +1.522e-07] | — | 0.62 | 32 |
| ae | root_raise_30mm | p3_measurement_nll | +160.5 [+117.4, +210] | +12.14 [-13.75, +41.23] | +0.02338 [+0.01994, +0.02731] | -0.002658 [-0.002993, -0.002265] | 0.47 | 32 |
| ae | root_raise_30mm | b6_measurement_nll | +2037 [+1682, +2431] | +511.4 [+342.7, +693] | +0.02773 [+0.02439, +0.03128] | -0.002224 [-0.002556, -0.001859] | 0.94 | 32 |
| ae | root_raise_30mm | eq51_total | +328.2 [+241, +425.6] | +27.8 [-24.69, +87.44] | +0.02285 [+0.01937, +0.02678] | -0.002711 [-0.003059, -0.002322] | 0.44 | 32 |
| ae | root_raise_30mm | eq51_velocity | -1.192e-06 [-3.112e-05, +2.778e-05] | +2.311e-06 [+2.719e-07, +4.253e-06] | +1.313e-10 [+1.808e-11, +2.482e-10] | -0.004988 [-0.004988, -0.004988] | 0.66 | 32 |
| ae | root_raise_30mm | eq51_height | +328.2 [+241.8, +428.8] | +27.8 [-24.23, +86.92] | +0.2711 [+0.2568, +0.285] | — | 0.44 | 32 |
| ae | root_raise_30mm | eq51_pitch | -7.309e-06 [-1.851e-05, +1.684e-06] | -8.927e-07 [-4.464e-06, +1.995e-06] | -1.562e-10 [-1.615e-09, +1.156e-09] | — | 0.59 | 32 |

## Interim interpretation

For the 0.15 m/s rigid root-drift corruption on recorded motions, Eq.51 increases by +2.14e+03 [+1.82e+03, +2.47e+03], and the P3 measurement NLL increases by +1.07e+03 [+903, +1.23e+03]. Yet the mean clean-reference directional derivative remains -68.8 [-362, +221] for Eq.51, with a confidence interval spanning zero. At the corrupted point, the recovery cosine becomes +0.817 [+0.75, +0.871]; a 10%-of-corruption-norm step reduces distance to the original motion by +0.08 [+0.073, +0.0861]. The endpoint corruption is penalized and local descent at the corrupted point points back toward GT, while the first-order signal at GT is not consistently corrective.
For 5 mm, 3 Hz root jitter, the Eq.51 clean-reference derivative is +185 [+13.3, +356], and the recovery cosine at the corrupted point is +0.65 [+0.589, +0.709]. A 10% normalized negative-gradient step reduces origin distance by +0.0621 [+0.0557, +0.0684]. This is more consistent evidence that these factors reject high-frequency perturbations.
For the 30 mm rigid vertical corruption, Eq.51's height component has a positive recovery cosine (+0.271 [+0.257, +0.285]), while the full Eq.51 gradient is much less aligned (+0.0346 [+0.0286, +0.0411]). The normalized 10% full-objective step slightly increases distance to the uncorrupted reference (-0.00153 [-0.00215, -0.000898]). This suggests the aggregate gradient contains large directions outside the simple vertical correction, although the present probe does not identify all of those directions.

The AE route preserves the broad root-drift and jitter patterns. Therefore, the non-monotone landscape is already present on recorded GT features and is not introduced by AE reconstruction. This supports an objective/representation interaction while stopping short of claims about parameter updates or native generation.

## Reading limits

- A positive full endpoint difference can coexist with a negative directional derivative at the clean reference. That indicates a non-monotone local landscape, not a contradiction.
- P3 and B6 measurement NLLs use fixed baseline P3 geometry and posterior marginals, which isolates motion sensitivity from posterior relabeling. B6 does not use its own re-inferred contact path here.
- P3 geometry is the deterministic q-mean representative, not a full geometry-posterior integral. B6 and P3 scores have different learned calibration and Gaussian constants, so their absolute values are not compared.
- Finite feature-space steps do not test AE-latent feasibility, denoiser parameter updates, or native generation. They only test local direction under these controlled rigid corruptions.
- P3 ancestry includes the historical path-score indexing defect documented in `POSTERIOR_PROVENANCE_AUDIT.md`.
