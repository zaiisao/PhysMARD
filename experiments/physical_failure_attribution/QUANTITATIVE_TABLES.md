## Matched quantitative tables

All values use the eight shared validation source motions. Generation seeds are averaged within source. Speed is m/s, travel is m. Intervals are paired 95% source bootstrap intervals.

| Stage | J0 speed | J1 speed | J2 speed | J3 speed | J1−J0 [CI] | J3−J2 [CI] | J3 travel |
|---|---:|---:|---:|---:|---:|---:|---:|
| GT | 0.030 | 0.030 | 0.030 | 0.030 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 2.111 |
| AE | 0.040 | 0.040 | 0.040 | 0.040 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 2.111 |
| S0 physical estimator t25 | 0.221 | 0.057 | 0.221 | 0.058 | -0.164 [-0.215, -0.114] | -0.163 [-0.214, -0.113] | 0.294 |
| S1 direct t25 | 0.219 | 0.175 | 0.219 | 0.175 | -0.044 [-0.062, -0.027] | -0.044 [-0.061, -0.027] | 1.285 |
| S2 all mask reverse q | 0.588 | 0.054 | 0.593 | 0.054 | -0.534 [-0.722, -0.353] | -0.538 [-0.730, -0.353] | 0.156 |
| S3 half oracle reverse Gaussian | 0.079 | 0.079 | 0.079 | 0.079 | -0.000 [-0.002, +0.002] | -0.000 [-0.002, +0.002] | 2.065 |
| S4 fixed P3 MAR18 | 0.470 | 0.174 | 0.471 | 0.170 | -0.296 [-0.574, -0.087] | -0.301 [-0.578, -0.088] | 1.107 |
| S5 text prior MAR18 | 0.527 | 0.259 | 0.558 | 0.296 | -0.268 [-0.489, -0.096] | -0.262 [-0.493, -0.089] | 1.328 |
| CFG 1.0 fixed P3 | 0.470 | 0.174 | 0.471 | 0.170 | -0.296 [-0.574, -0.087] | -0.301 [-0.578, -0.088] | 1.107 |
| CFG 2.0 fixed P3 | 0.575 | 0.331 | 0.577 | 0.330 | -0.245 [-0.387, -0.119] | -0.247 [-0.389, -0.120] | 1.608 |
| CFG 3.0 fixed P3 | 0.635 | 0.464 | 0.632 | 0.460 | -0.171 [-0.276, -0.062] | -0.172 [-0.266, -0.075] | 1.987 |
| CFG 4.5 fixed P3 | 0.647 | 0.789 | 0.646 | 0.765 | +0.143 [-0.099, +0.415] | +0.118 [-0.099, +0.361] | 2.600 |

### Descriptive sliding budget

| Arm | Quantity | Estimate [95% CI] |
|---|---|---:|
| J0 | AE minus GT | 0.0102 [0.0061, 0.0149] |
| J0 | CFG1 minus AE | 0.4294 [0.1643, 0.7584] |
| J0 | CFG4.5 minus CFG1 | 0.1770 [-0.1261, 0.4301] |
| J0 | CFG4.5 minus GT | 0.6167 [0.4672, 0.7200] |
| J0 | excess fraction remaining CFG1 | 0.7129 [0.3066, 1.2075] |
| J0 | total fraction remaining CFG1 | 0.7263 [0.3384, 1.1972] |
| J1 | AE minus GT | 0.0102 [0.0061, 0.0149] |
| J1 | CFG1 minus AE | 0.1337 [0.0654, 0.2104] |
| J1 | CFG4.5 minus CFG1 | 0.6153 [0.3843, 0.8830] |
| J1 | CFG4.5 minus GT | 0.7592 [0.5228, 1.0426] |
| J1 | excess fraction remaining CFG1 | 0.1895 [0.1047, 0.3151] |
| J1 | total fraction remaining CFG1 | 0.2203 [0.1349, 0.3490] |
| J2 | AE minus GT | 0.0102 [0.0061, 0.0149] |
| J2 | CFG1 minus AE | 0.4309 [0.1653, 0.7628] |
| J2 | CFG4.5 minus CFG1 | 0.1753 [-0.1265, 0.4265] |
| J2 | CFG4.5 minus GT | 0.6164 [0.4642, 0.7192] |
| J2 | excess fraction remaining CFG1 | 0.7156 [0.3106, 1.2059] |
| J2 | total fraction remaining CFG1 | 0.7288 [0.3432, 1.1948] |
| J3 | AE minus GT | 0.0102 [0.0061, 0.0149] |
| J3 | CFG1 minus AE | 0.1297 [0.0655, 0.2018] |
| J3 | CFG4.5 minus CFG1 | 0.5947 [0.3889, 0.8309] |
| J3 | CFG4.5 minus GT | 0.7346 [0.5154, 0.9899] |
| J3 | excess fraction remaining CFG1 | 0.1904 [0.1086, 0.2991] |
| J3 | total fraction remaining CFG1 | 0.2222 [0.1405, 0.3352] |
