# Executive summary

The independent diagnostic supports prediction-conditioned correction targets and shows limited transfer to unseen motions. On six feasible source proxy states, restricted recovery averaged 0.105 for self targets and 0.023 for transplanted archive residuals. The paired gain was 0.082, with a descriptive 95% bootstrap interval of 0.033–0.127. The absolute archive target drove large displacements and strongly negative recovery.

Adding the diffusion head improved source proxy recovery to 0.222. Individual restricted fits recovered 0.144–0.324 on three selected feasible sources, compared with 0.067–0.205 for the corresponding shared fit. Expanded individual fits reached 0.235–0.482. These fits used eight temporary projected-gradient steps and a parameter L2 limit of 0.10. Actual displacements were generally much smaller.

Native-state fitting improved source recovery on native states, especially with the expanded subset. On six feasible held-out native states at pass 0, restricted and expanded native fits recovered 0.0012 and 0.0044 respectively. Their fixed-intent support-speed gains were 0.00014 and 0.00046 m/s against 0.0904 m/s for the oracle. At pass 8, held-out expanded recovery was 0.0013 and gain was 0.00012 m/s. Useful generalization remains unestablished.

The offline panel had 237 nonzero corrections and 83 no-ops across 320 rows from 32 sources. The selected nonzero subset is descriptive. In the new native pass-0 panel, 7/8 source and 6/8 held-out targets were feasible. No-op targets are excluded from recovery summaries.

The forward-noised generated archive is a proxy. These comparisons do not establish exposure bias. The temporary bounded fits do not measure exact Jacobian rank or prove a fundamental capacity limit. No persistent training or checkpoint changes were made. See FAILURE_MECHANISM_MATRIX.md for alternatives and follow-ups and EXPERIMENT_REPORT.md for metrics and procedure.
