# PhysMARD offline follow-up

P1 minus P0; native generation archives only. Units: m, m/s, squared m/s, degrees, or dimensionless.

Analyzed 38582 case-region rows. Missing archives: none.

| Source | Analysis | Plan | Region | Metric | Mean | 95% CI | n |
|---|---|---|---|---|---:|---|---:|
| posterior_conditioned | lag | natural | fixed_stick | best_lag_abs_frames_P0 | 1.536 | [1.3553, 1.724] | 30 |
| posterior_conditioned | lag | natural | fixed_stick | best_lag_abs_frames_P1 | 1.4133 | [1.209, 1.5907] | 30 |
| posterior_conditioned | lag | natural | fixed_stick | oracle_norm_gain_P0 | 0.15102 | [0.11597, 0.18786] | 30 |
| posterior_conditioned | lag | natural | fixed_stick | oracle_norm_gain_P1 | 0.13126 | [0.098456, 0.16897] | 30 |
| posterior_conditioned | lag | natural | fixed_stick | zero_norm_delta | -0.028798 | [-0.060817, 0.0033686] | 30 |
| posterior_conditioned | plan_response | air | air-stick | left_pad_height_P0 | 0.036437 | [0.015087, 0.064838] | 32 |
| posterior_conditioned | plan_response | air | air-stick | left_pad_height_P1 | 0.023027 | [-0.012693, 0.056737] | 32 |
| posterior_conditioned | plan_response | air | air-stick | left_pad_height_delta | -0.01341 | [-0.038182, 0.0021549] | 32 |
| posterior_conditioned | plan_response | air | air-stick | left_pad_speed_P0 | 0.11414 | [0.063649, 0.17407] | 32 |
| posterior_conditioned | plan_response | air | air-stick | left_pad_speed_P1 | 0.123 | [0.056393, 0.20238] | 32 |
| posterior_conditioned | plan_response | air | air-stick | left_pad_speed_delta | 0.0088598 | [-0.032537, 0.048624] | 32 |
| posterior_conditioned | plan_response | slide | slide-stick | left_pad_height_P0 | 0.018486 | [0.0072903, 0.033711] | 32 |
| posterior_conditioned | plan_response | slide | slide-stick | left_pad_height_P1 | 0.01402 | [0.003555, 0.030427] | 32 |
| posterior_conditioned | plan_response | slide | slide-stick | left_pad_height_delta | -0.0044653 | [-0.011411, 0.0015581] | 32 |
| posterior_conditioned | plan_response | slide | slide-stick | left_pad_speed_P0 | 0.10347 | [0.041086, 0.17224] | 32 |
| posterior_conditioned | plan_response | slide | slide-stick | left_pad_speed_P1 | 0.090584 | [0.037891, 0.16017] | 32 |
| posterior_conditioned | plan_response | slide | slide-stick | left_pad_speed_delta | -0.012885 | [-0.055072, 0.028594] | 32 |
| posterior_conditioned | spectrum | natural | dc | normalized_residual_delta | -0.018009 | [-0.085782, 0.04669] | 30 |
| posterior_conditioned | spectrum | natural | dc | residual_energy_delta | -0.14091 | [-0.21499, -0.071371] | 30 |
| posterior_conditioned | spectrum | natural | high | normalized_residual_delta | -0.022217 | [-0.051097, 0.0066575] | 30 |
| posterior_conditioned | spectrum | natural | high | residual_energy_delta | -0.015425 | [-0.024033, -0.0082861] | 30 |
| posterior_conditioned | spectrum | natural | low | normalized_residual_delta | -0.046191 | [-0.071441, -0.02163] | 30 |
| posterior_conditioned | spectrum | natural | low | residual_energy_delta | -0.20231 | [-0.31925, -0.11439] | 30 |
| posterior_conditioned | spectrum | natural | mid | normalized_residual_delta | -0.022526 | [-0.042481, -0.0022181] | 30 |
| posterior_conditioned | spectrum | natural | mid | residual_energy_delta | -0.070755 | [-0.13542, -0.02363] | 30 |
| posterior_conditioned | state_geometry | natural | fixed_natural:air | flat_pitch_abs_deg_delta | NA | NA | 0 |
| posterior_conditioned | state_geometry | natural | fixed_natural:air | height_abs_delta | -0.025781 | [-0.034432, -0.017563] | 28 |
| posterior_conditioned | state_geometry | natural | fixed_natural:air | height_signed_delta | -0.027426 | [-0.036659, -0.018876] | 28 |
| posterior_conditioned | state_geometry | natural | fixed_natural:air | penetration_over_10mm_delta | 0.03251 | [0.0031819, 0.062414] | 28 |
| posterior_conditioned | state_geometry | natural | fixed_natural:contact | flat_pitch_abs_deg_delta | -2.5623 | [-3.3989, -1.8827] | 31 |
| posterior_conditioned | state_geometry | natural | fixed_natural:contact | height_abs_delta | -0.0090202 | [-0.012108, -0.0063378] | 32 |
| posterior_conditioned | state_geometry | natural | fixed_natural:contact | height_signed_delta | -0.010102 | [-0.013189, -0.0071537] | 32 |
| posterior_conditioned | state_geometry | natural | fixed_natural:contact | penetration_over_10mm_delta | 0.023715 | [0.0051519, 0.043096] | 32 |
| posterior_conditioned | state_geometry | natural | fixed_natural:flat | flat_pitch_abs_deg_delta | -2.5623 | [-3.3797, -1.8483] | 31 |
| posterior_conditioned | state_geometry | natural | fixed_natural:flat | height_abs_delta | -0.0088077 | [-0.01249, -0.0057557] | 31 |
| posterior_conditioned | state_geometry | natural | fixed_natural:flat | height_signed_delta | -0.010199 | [-0.013836, -0.0068954] | 31 |
| posterior_conditioned | state_geometry | natural | fixed_natural:flat | penetration_over_10mm_delta | 0.025427 | [0.0041748, 0.048615] | 31 |
| posterior_conditioned | state_velocity | natural | fixed_natural:air | cancellation_delta | 0.044004 | [-0.0068185, 0.10413] | 28 |
| posterior_conditioned | state_velocity | natural | fixed_natural:air | normalized_residual_delta | -0.044004 | [-0.098533, 0.0076199] | 28 |
| posterior_conditioned | state_velocity | natural | fixed_natural:air | speed_delta | -0.18618 | [-0.24973, -0.1201] | 28 |
| posterior_conditioned | state_velocity | natural | fixed_natural:slide_likelihood | cancellation_delta | 0.00075075 | [-0.055132, 0.054332] | 30 |
| posterior_conditioned | state_velocity | natural | fixed_natural:slide_likelihood | normalized_residual_delta | -0.00075075 | [-0.054777, 0.053349] | 30 |
| posterior_conditioned | state_velocity | natural | fixed_natural:slide_likelihood | speed_delta | -0.1523 | [-0.21637, -0.09571] | 30 |
| posterior_conditioned | state_velocity | natural | fixed_natural:stick | cancellation_delta | 0.028363 | [0.0061269, 0.052655] | 32 |
| posterior_conditioned | state_velocity | natural | fixed_natural:stick | normalized_residual_delta | -0.028363 | [-0.052931, -0.0063333] | 32 |
| posterior_conditioned | state_velocity | natural | fixed_natural:stick | speed_delta | -0.12343 | [-0.16161, -0.089034] | 32 |
| text_prior | lag | natural | fixed_stick | best_lag_abs_frames_P0 | 1.6162 | [1.4125, 1.818] | 32 |
| text_prior | lag | natural | fixed_stick | best_lag_abs_frames_P1 | 1.556 | [1.3655, 1.74] | 32 |
| text_prior | lag | natural | fixed_stick | oracle_norm_gain_P0 | 0.16009 | [0.12637, 0.19567] | 32 |
| text_prior | lag | natural | fixed_stick | oracle_norm_gain_P1 | 0.13835 | [0.1111, 0.16406] | 32 |
| text_prior | lag | natural | fixed_stick | zero_norm_delta | -0.041964 | [-0.071942, -0.016692] | 32 |
| text_prior | plan_response | air | air-stick | left_pad_height_P0 | 0.028072 | [0.012206, 0.052509] | 32 |
| text_prior | plan_response | air | air-stick | left_pad_height_P1 | 0.015804 | [0.0019957, 0.037516] | 32 |
| text_prior | plan_response | air | air-stick | left_pad_height_delta | -0.012267 | [-0.022274, -0.003132] | 32 |
| text_prior | plan_response | air | air-stick | left_pad_speed_P0 | 0.13674 | [0.064494, 0.21276] | 32 |
| text_prior | plan_response | air | air-stick | left_pad_speed_P1 | 0.041631 | [-0.015359, 0.10173] | 32 |
| text_prior | plan_response | air | air-stick | left_pad_speed_delta | -0.095109 | [-0.15633, -0.035082] | 32 |
| text_prior | plan_response | slide | slide-stick | left_pad_height_P0 | 0.012974 | [0.0019957, 0.026477] | 32 |
| text_prior | plan_response | slide | slide-stick | left_pad_height_P1 | 0.0099721 | [-0.00060373, 0.026423] | 32 |
| text_prior | plan_response | slide | slide-stick | left_pad_height_delta | -0.0030021 | [-0.010642, 0.0058875] | 32 |
| text_prior | plan_response | slide | slide-stick | left_pad_speed_P0 | 0.1 | [0.049157, 0.16304] | 32 |
| text_prior | plan_response | slide | slide-stick | left_pad_speed_P1 | 0.032386 | [-0.014338, 0.086074] | 32 |
| text_prior | plan_response | slide | slide-stick | left_pad_speed_delta | -0.067618 | [-0.10797, -0.024715] | 32 |
| text_prior | spectrum | natural | dc | normalized_residual_delta | -0.045904 | [-0.1019, 0.0096416] | 32 |
| text_prior | spectrum | natural | dc | residual_energy_delta | -0.1819 | [-0.26337, -0.11258] | 32 |
| text_prior | spectrum | natural | high | normalized_residual_delta | -0.024771 | [-0.052104, -0.00093425] | 32 |
| text_prior | spectrum | natural | high | residual_energy_delta | -0.015078 | [-0.026615, -0.0049051] | 32 |
| text_prior | spectrum | natural | low | normalized_residual_delta | -0.05753 | [-0.085653, -0.029644] | 32 |
| text_prior | spectrum | natural | low | residual_energy_delta | -0.26724 | [-0.35264, -0.18984] | 32 |
| text_prior | spectrum | natural | mid | normalized_residual_delta | -0.011989 | [-0.038228, 0.01244] | 32 |
| text_prior | spectrum | natural | mid | residual_energy_delta | -0.1161 | [-0.20744, -0.04953] | 32 |
| text_prior | state_geometry | natural | fixed_natural:air | flat_pitch_abs_deg_delta | NA | NA | 0 |
| text_prior | state_geometry | natural | fixed_natural:air | height_abs_delta | -0.014418 | [-0.025708, -0.0031406] | 29 |
| text_prior | state_geometry | natural | fixed_natural:air | height_signed_delta | -0.015539 | [-0.027501, -0.0046567] | 29 |
| text_prior | state_geometry | natural | fixed_natural:air | penetration_over_10mm_delta | 0.049002 | [0.020614, 0.077703] | 29 |
| text_prior | state_geometry | natural | fixed_natural:contact | flat_pitch_abs_deg_delta | -2.7396 | [-3.3748, -2.1816] | 32 |
| text_prior | state_geometry | natural | fixed_natural:contact | height_abs_delta | -0.01298 | [-0.01905, -0.0083911] | 32 |
| text_prior | state_geometry | natural | fixed_natural:contact | height_signed_delta | -0.01399 | [-0.020963, -0.0091246] | 32 |
| text_prior | state_geometry | natural | fixed_natural:contact | penetration_over_10mm_delta | 0.016406 | [-0.0073803, 0.039137] | 32 |
| text_prior | state_geometry | natural | fixed_natural:flat | flat_pitch_abs_deg_delta | -2.7396 | [-3.3773, -2.1473] | 32 |
| text_prior | state_geometry | natural | fixed_natural:flat | height_abs_delta | -0.012178 | [-0.01808, -0.0075326] | 32 |
| text_prior | state_geometry | natural | fixed_natural:flat | height_signed_delta | -0.013006 | [-0.019364, -0.0082486] | 32 |
| text_prior | state_geometry | natural | fixed_natural:flat | penetration_over_10mm_delta | 0.0080107 | [-0.017171, 0.031167] | 32 |
| text_prior | state_velocity | natural | fixed_natural:air | cancellation_delta | 0.0048002 | [-0.053637, 0.063508] | 29 |
| text_prior | state_velocity | natural | fixed_natural:air | normalized_residual_delta | -0.0048002 | [-0.062668, 0.057109] | 29 |
| text_prior | state_velocity | natural | fixed_natural:air | speed_delta | -0.097976 | [-0.16068, -0.020043] | 29 |
| text_prior | state_velocity | natural | fixed_natural:slide_likelihood | cancellation_delta | 0.036576 | [-0.014009, 0.088904] | 30 |
| text_prior | state_velocity | natural | fixed_natural:slide_likelihood | normalized_residual_delta | -0.036576 | [-0.086045, 0.015259] | 30 |
| text_prior | state_velocity | natural | fixed_natural:slide_likelihood | speed_delta | -0.15551 | [-0.20384, -0.10425] | 30 |
| text_prior | state_velocity | natural | fixed_natural:stick | cancellation_delta | 0.04126 | [0.017125, 0.06559] | 32 |
| text_prior | state_velocity | natural | fixed_natural:stick | normalized_residual_delta | -0.04126 | [-0.067196, -0.019084] | 32 |
| text_prior | state_velocity | natural | fixed_natural:stick | speed_delta | -0.15243 | [-0.18299, -0.12325] | 32 |

## Limits
- No ground truth or checkpoint access; contact states are supplied plans, not verified labels.
- Raw unstandardized height/pitch metrics; no claim about Gaussian residual contribution or gradients.
- Lag oracle is descriptive and optimistic (fit and score same episode); no causal intervention or held-out lag selection.
- Spectrum uses per-episode rectangular DFT; equal episode weighting, finite resolution and leakage; no global time series concatenation.
- Plan prior vs posterior differences compare saved draws, not posterior/prior KL or calibration.
- All confidence intervals are exploratory source-motion-cluster bootstrap, not training seed replication or multiplicity-adjusted.
