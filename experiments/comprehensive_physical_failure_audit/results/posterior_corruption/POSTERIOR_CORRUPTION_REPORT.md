# P3 contact posterior response to controlled motion corruption

Paired source-motion bootstrap intervals, 10,000 resamples. Two geometry draws and both feet are averaged within each source before resampling. GT and AE routes are summarized separately. The clean AE-minus-GT contrast is paired by source. The fixed-reference speed uses GT-inferred geometry and transition marginals applied to the corrupted motion; re-inferred state probabilities are reported separately.

## Paired changes from each route’s uncorrupted clip

| Route | Corruption | Metric | Mean change [95% CI] | N |
|---|---|---|---:|---:|
| gt | root_drift_006mps | p_transition_stick | -0.011949 [-0.017735, -0.0070629] | 32 |
| gt | root_drift_006mps | p_transition_slide | +0.0068512 [+0.0029156, +0.011998] | 32 |
| gt | root_drift_006mps | p_state_air | +0.0022042 [+0.00064759, +0.0041097] | 32 |
| gt | root_drift_006mps | stick_speed_posterior_weighted | +0.038575 [+0.03445, +0.042644] | 32 |
| gt | root_drift_006mps | fixed_gt_stick_weighted_speed | +0.040214 [+0.036531, +0.043736] | 32 |
| gt | root_drift_006mps | geometry_mean_shift_l2 | +0.0014711 [+0.0012441, +0.0017114] | 32 |
| gt | root_drift_006mps | state_entropy | +0.016679 [+0.0062917, +0.028777] | 32 |
| gt | root_drift_015mps | p_transition_stick | -0.3678 [-0.41914, -0.31804] | 32 |
| gt | root_drift_015mps | p_transition_slide | +0.25624 [+0.2069, +0.31484] | 32 |
| gt | root_drift_015mps | p_state_air | +0.034639 [+0.0088251, +0.071805] | 32 |
| gt | root_drift_015mps | stick_speed_posterior_weighted | +0.10901 [+0.098293, +0.11864] | 32 |
| gt | root_drift_015mps | fixed_gt_stick_weighted_speed | +0.12538 [+0.12002, +0.1305] | 32 |
| gt | root_drift_015mps | geometry_mean_shift_l2 | +0.0042683 [+0.0035463, +0.0050161] | 32 |
| gt | root_drift_015mps | state_entropy | +0.53824 [+0.46055, +0.61032] | 32 |
| gt | root_jitter_5mm_3hz | p_transition_stick | -0.016737 [-0.02517, -0.0097421] | 32 |
| gt | root_jitter_5mm_3hz | p_transition_slide | +0.011365 [+0.0050041, +0.019804] | 32 |
| gt | root_jitter_5mm_3hz | p_state_air | +0.0032527 [+0.001405, +0.0055532] | 32 |
| gt | root_jitter_5mm_3hz | stick_speed_posterior_weighted | +0.038238 [+0.034301, +0.042077] | 32 |
| gt | root_jitter_5mm_3hz | fixed_gt_stick_weighted_speed | +0.040662 [+0.037639, +0.043629] | 32 |
| gt | root_jitter_5mm_3hz | geometry_mean_shift_l2 | +3.811e-05 [+3.0775e-05, +4.6162e-05] | 32 |
| gt | root_jitter_5mm_3hz | state_entropy | +0.021495 [+0.0096204, +0.035115] | 32 |
| gt | heading_drift_020rad | p_transition_stick | -0.0019924 [-0.0048004, -0.00032993] | 32 |
| gt | heading_drift_020rad | p_transition_slide | +0.0016632 [+5.8281e-05, +0.0045455] | 32 |
| gt | heading_drift_020rad | p_state_air | +0.00015183 [-9.9251e-05, +0.00042365] | 32 |
| gt | heading_drift_020rad | stick_speed_posterior_weighted | +0.003979 [+0.002489, +0.0057361] | 32 |
| gt | heading_drift_020rad | fixed_gt_stick_weighted_speed | +0.0041027 [+0.0026564, +0.0058713] | 32 |
| gt | heading_drift_020rad | geometry_mean_shift_l2 | +0.0026618 [+0.002212, +0.0031084] | 32 |
| gt | heading_drift_020rad | state_entropy | -9.0481e-05 [-0.0078583, +0.0045107] | 32 |
| gt | root_raise_30mm | p_transition_stick | -0.028767 [-0.052212, -0.0099148] | 32 |
| gt | root_raise_30mm | p_transition_slide | -0.00031598 [-0.0091912, +0.010194] | 32 |
| gt | root_raise_30mm | p_state_air | +0.058216 [+0.034883, +0.085836] | 32 |
| gt | root_raise_30mm | stick_speed_posterior_weighted | -0.00040798 [-0.001587, +0.00068098] | 32 |
| gt | root_raise_30mm | fixed_gt_stick_weighted_speed | -5.4388e-10 [-1.708e-09, +5.9663e-10] | 32 |
| gt | root_raise_30mm | geometry_mean_shift_l2 | +0.0094309 [+0.0084239, +0.010452] | 32 |
| gt | root_raise_30mm | state_entropy | -0.023313 [-0.04158, -0.0049323] | 32 |
| ae | root_drift_006mps | p_transition_stick | -0.012998 [-0.018397, -0.0082957] | 32 |
| ae | root_drift_006mps | p_transition_slide | +0.007244 [+0.0034111, +0.012113] | 32 |
| ae | root_drift_006mps | p_state_air | +0.0029886 [+0.0010568, +0.0053388] | 32 |
| ae | root_drift_006mps | stick_speed_posterior_weighted | +0.033858 [+0.02986, +0.037922] | 32 |
| ae | root_drift_006mps | fixed_gt_stick_weighted_speed | +0.035807 [+0.032268, +0.039311] | 32 |
| ae | root_drift_006mps | geometry_mean_shift_l2 | +0.0014764 [+0.0012405, +0.00172] | 32 |
| ae | root_drift_006mps | state_entropy | +0.015792 [+0.003999, +0.028543] | 32 |
| ae | root_drift_015mps | p_transition_stick | -0.39646 [-0.44903, -0.34446] | 32 |
| ae | root_drift_015mps | p_transition_slide | +0.27462 [+0.22273, +0.3326] | 32 |
| ae | root_drift_015mps | p_state_air | +0.036685 [+0.010202, +0.072661] | 32 |
| ae | root_drift_015mps | stick_speed_posterior_weighted | +0.099535 [+0.089178, +0.10931] | 32 |
| ae | root_drift_015mps | fixed_gt_stick_weighted_speed | +0.11953 [+0.11411, +0.12472] | 32 |
| ae | root_drift_015mps | geometry_mean_shift_l2 | +0.0042775 [+0.0035536, +0.005015] | 32 |
| ae | root_drift_015mps | state_entropy | +0.56925 [+0.48528, +0.65061] | 32 |
| ae | root_jitter_5mm_3hz | p_transition_stick | -0.017915 [-0.024318, -0.012124] | 32 |
| ae | root_jitter_5mm_3hz | p_transition_slide | +0.011739 [+0.0064226, +0.018186] | 32 |
| ae | root_jitter_5mm_3hz | p_state_air | +0.0041021 [+0.0018364, +0.0066396] | 32 |
| ae | root_jitter_5mm_3hz | stick_speed_posterior_weighted | +0.033659 [+0.029917, +0.037177] | 32 |
| ae | root_jitter_5mm_3hz | fixed_gt_stick_weighted_speed | +0.036581 [+0.034007, +0.039159] | 32 |
| ae | root_jitter_5mm_3hz | geometry_mean_shift_l2 | +3.7354e-05 [+3.0064e-05, +4.5569e-05] | 32 |
| ae | root_jitter_5mm_3hz | state_entropy | +0.016372 [+0.0045361, +0.029389] | 32 |
| ae | heading_drift_020rad | p_transition_stick | -0.0013302 [-0.0027536, -0.00027715] | 32 |
| ae | heading_drift_020rad | p_transition_slide | +0.00054878 [-0.00020452, +0.0016467] | 32 |
| ae | heading_drift_020rad | p_state_air | +0.00032739 [-5.9082e-05, +0.00079149] | 32 |
| ae | heading_drift_020rad | stick_speed_posterior_weighted | +0.0024617 [+0.0015511, +0.003537] | 32 |
| ae | heading_drift_020rad | fixed_gt_stick_weighted_speed | +0.0026466 [+0.0016854, +0.0037521] | 32 |
| ae | heading_drift_020rad | geometry_mean_shift_l2 | +0.0026388 [+0.002202, +0.0030792] | 32 |
| ae | heading_drift_020rad | state_entropy | +0.0029855 [+0.00086537, +0.0053183] | 32 |
| ae | root_raise_30mm | p_transition_stick | -0.027381 [-0.049804, -0.0099626] | 32 |
| ae | root_raise_30mm | p_transition_slide | -0.0028818 [-0.009809, +0.0056132] | 32 |
| ae | root_raise_30mm | p_state_air | +0.060438 [+0.038064, +0.086133] | 32 |
| ae | root_raise_30mm | stick_speed_posterior_weighted | -0.00010554 [-0.00093275, +0.00074455] | 32 |
| ae | root_raise_30mm | fixed_gt_stick_weighted_speed | +4.1473e-10 [-1.1205e-09, +2.1464e-09] | 32 |
| ae | root_raise_30mm | geometry_mean_shift_l2 | +0.0093943 [+0.0084276, +0.010368] | 32 |
| ae | root_raise_30mm | state_entropy | -0.023868 [-0.043603, -0.0031547] | 32 |

## Interpretation limits

- These are posterior responses to observed rigid-motion corruptions, not posterior accuracy against hidden contact intent. A shift from sticking to sliding can be an appropriate reading of the corrupted trajectory.
- Root drift and jitter move both feet and the whole skeleton. They do not test unilateral slip or local ankle/foot perturbations.
- The posterior checkpoint is P3, a provisional adaptation whose source fit used the historical cross-batch path-scoring bug. See `POSTERIOR_PROVENANCE_AUDIT.md`.
- Results describe the inference path and do not demonstrate that a posterior-derived label is a useful corrective training target.
- No training, optimizer update, posterior refit, or test-split access occurred.
