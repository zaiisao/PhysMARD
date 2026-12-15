# E3 dependency bridge

A=native VLB; B=velocity reconstruction; two matched training checkpoints. Positive interaction on lower-is-better metrics means the B advantage becomes smaller after shuffling; not proof of mediation. CIs bootstrap caption clusters, not independent training runs. Phase 0 is a nominal token boundary, not a proven decoder receptive-field boundary.

| Contrast | Metric | Mean [95% CI] |
|---|---|---:|
| B_minus_A_MAR1_original | near_floor_foot_speed_m_s | -0.0054762 [-0.0085599, -0.001765] |
| B_minus_A_MAR1_original | b6_sticking_weighted_ankle_toe_proxy_speed_m_s | -0.0053022 [-0.0094535, -0.00077501] |
| B_minus_A_MAR1_original | b6_sticking_weighted_root_foot_cancellation_efficiency | +0.0015884 [-0.001709, +0.0050897] |
| B_minus_A_MAR1_original | b6_sticking_probability_mean | +0.00021016 [-2.0534e-05, +0.00043982] |
| B_minus_A_MAR1_original | root_travel_m | -0.037607 [-0.056365, -0.016128] |
| B_minus_A_MAR1_original | swing_foot_speed_m_s | -0.0054249 [-0.0088395, -0.0014345] |
| B_minus_A_MAR1_original | clip_alignment | +0.0020245 [-0.0019576, +0.0077827] |
| B_minus_A_MAR18_original | near_floor_foot_speed_m_s | -0.0042233 [-0.0076932, -0.00070383] |
| B_minus_A_MAR18_original | b6_sticking_weighted_ankle_toe_proxy_speed_m_s | -0.00062859 [-0.0018424, +0.00067029] |
| B_minus_A_MAR18_original | b6_sticking_weighted_root_foot_cancellation_efficiency | +0.0021468 [-0.00107, +0.0053157] |
| B_minus_A_MAR18_original | b6_sticking_probability_mean | +0.0011613 [-0.0010463, +0.0036393] |
| B_minus_A_MAR18_original | root_travel_m | -0.0097733 [-0.042938, +0.020097] |
| B_minus_A_MAR18_original | swing_foot_speed_m_s | -0.0016645 [-0.007214, +0.0037021] |
| B_minus_A_MAR18_original | clip_alignment | +0.00078433 [-0.0056473, +0.0074095] |
| interaction_MAR18_block1 | near_floor_foot_speed_m_s | -0.0002948 [-0.0029111, +0.002776] |
| interaction_MAR18_block1 | b6_sticking_weighted_ankle_toe_proxy_speed_m_s | -0.0039824 [-0.008548, +0.00078615] |
| interaction_MAR18_block1 | b6_sticking_weighted_root_foot_cancellation_efficiency | +0.00070658 [-0.0029632, +0.0045294] |
| interaction_MAR18_block1 | b6_sticking_probability_mean | -0.00090138 [-0.0033475, +0.0012804] |
| interaction_MAR18_block1 | root_travel_m | -0.0020788 [-0.011033, +0.0066199] |
| interaction_MAR18_block1 | swing_foot_speed_m_s | -0.0019688 [-0.0046336, +0.00079641] |
| interaction_MAR18_block1 | clip_alignment | -0.00079484 [-0.0049554, +0.004555] |
