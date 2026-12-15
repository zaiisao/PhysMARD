# Contact-posterior provenance audit

## Finding

The saved source run for the manuscript posterior contains a batch-indexing defect in `path_log_prob`. Its implementation indexed `edge[:, t-1, idx0, idx1]` and `edge_ll[:, t-1, idx0, idx1]`, using each example's transition indices against every batch row. With batch size greater than one, this creates cross-example path scores. The corrected implementation indexes the matching row explicitly, `edge[batch_index, t-1, idx0, idx1]`.

This provenance is directly verifiable. The source snapshot at `/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd/code_snapshot/manuscript_posterior.py` has SHA-256 `659a530bc6c6b804ef207f9d9d74e9e02fdc68e695d1907b6ee1992f24bf1bda`. That hash matches the pre-fix implementation in commit `1dc1343`. The current corrected source hash, introduced at `c787421`, is `45e01109a91d1aab3ad9e6589b6cea08a0ca3f9c99e84ecee953b022fae77c49`.

The saved fit manifest records `omega_weak=10.0` and 64 completed updates. Its update loss includes `-10 * weak_logq`, so the affected path score was part of optimization. The run stopped after epoch 1 because validation geometry means moved substantially outside the expected anatomical range and recorded-foot measurement compatibility worsened. That stop reason is independent evidence of a poor fit, although it does not isolate the indexing defect as the cause.

The subsequent `eq86_factorial_20261204/arms_remaining` manifest explicitly reports that the archived initialization weak NLL is invalid under corrected paired-batch scoring: archived `1085.45`, corrected reproduction `240.02`, with `comparison_valid=false`. It identifies the source run above. In the four-arm 64-update continuation, P3 uses `omega_weak=0`, so its own continuation updates do not directly optimize the weak-path term. However, its source posterior initialization descends from the affected fit. This means the bug's effect on P3 initialization is provenance-confirmed, while its quantitative effect on later generator outputs has not been isolated.

## Scope of the conclusion

This finding changes how posterior-derived contact paths, geometry, and compatibility scores should be interpreted. It does not establish that the posterior bug explains the generator's root–foot coordination failure. The separate audits show direct root and heading gradient paths through RIC recovery, likelihood preference for proportional movement attenuation, state/pitch concerns during pivots, and measurable but smaller AE reconstruction error. These mechanisms can coexist.

The existing contact-conditioned generation archive remains valid as a record of what the saved system produced under its saved conditions. Its conditioning posterior should be labeled as descended from a source fit whose weak-path training term used cross-batch indexing. It should not be treated as a clean validation of a correctly trained posterior.

## Exact checks completed

- Matched source snapshot SHA-256 to the pre-fix implementation.
- Confirmed the saved source manifest's `omega_weak=10.0` and 64-update status.
- Confirmed the factorial manifest's archived-versus-corrected weak-NLL mismatch and invalid-comparison flag.
- Existing exact HMM enumeration tests verify current log-partition, marginals, FFBS sampling frequencies, and paired-batch path scores.

No checkpoint was modified, and no posterior was retrained for this audit.
