# Implementation and historical-result bug audit — interim

This document records confirmed defects found during the campaign. It is not yet a complete repository-wide table. Each claim is scoped to the implementation and artifacts named below.

| Finding | Classification | Evidence | Historical conclusions affected |
|---|---|---|---|
| P3 `path_log_prob` used transition index vectors across every batch row through `edge[:, t, idx0, idx1]` and `edge_ll[:, t, idx0, idx1]`. | Confirmed consequential bug | Saved source snapshot SHA matches the pre-fix implementation. Its fit used `omega_weak=10` for 64 updates. The later factorial manifest reports the archived weak NLL `1085.45` is invalid and corrected paired-batch reproduction is `240.02`. | The weak-path training term in the source posterior fit and any posterior initialization descended from it. P3's own 64-update continuation used `omega_weak=0`, so that continuation did not directly optimize the corrupt weak term. The effect on generated motion has not been isolated. See `POSTERIOR_PROVENANCE_AUDIT.md`. |
| The `root_raise_30mm` probe initially changed only RIC root-height channel 3. Canonical recovery leaves non-root joint Y values in separate channels, so the initial version moved only the root joint. | Confirmed diagnostic implementation defect, corrected before accepting results | Direct recovery check found root Y changed by 30 mm but ankle Y did not. The final script adds 30 mm to root height and all non-root RIC joint-Y channels, with an assertion that recovered ankle Y moves exactly 30 mm. The initial outputs were overwritten and are not included in the accepted results. | No accepted result. The corrected run is used in `results/posterior_corruption/`. |
| Initial posterior corruption metric aggregation used a scalar conversion before indexing the per-foot value, and initial AE decode axis handling assumed a fixed layout. | Confirmed diagnostic implementation defects, corrected before accepting results | Runtime exceptions identified both. Final run completed all 32 motions. The decoder layout now follows an explicit channel-axis check. | No accepted result. |
| Historical contact-conditioning coordination campaign double-denormalized predictions and passed the reverse-chain depth arguments positionally so only one transition retained gradients. | Confirmed consequential bugs in that campaign; corrected in its follow-up commit | Corrected campaign source and regression artifacts are preserved on `research/coordination-sample-based-supervision`. This audit reuses only results marked corrected. | Invalidates the affected pre-correction coordination campaign estimates and coefficients. It does not invalidate later corrected +1000 results automatically. Exact per-result provenance remains to be reconciled in the final history report. |

## Correct implementations verified in this audit

- Canonical RIC recovery reproduces the saved P0 world joints to max absolute error `1.67e-6 m` over valid frames.
- Root-plus-relative world-velocity decomposition identity error on the saved generation set is at most `1.43e-6 m/s`.
- Exact HMM enumeration tests pass for log partition, node/edge marginals, FFBS sample frequencies, and paired-batch path scores.
- Synthetic state/support semantics match the historical B6 map: states 0–4 use pad, states 5–6 use toe tip.
- The Eq.51 factor partition in the synthetic support-pivot test matches the production implementation to numerical precision.

## Still under review

- Whether P3's source-fit bug materially changed P3 posterior marginals or downstream generator behavior.
- Complete checkpoint/config provenance for all historical raw/EMA and native/physical comparisons.
- Potential differences between the author manuscript PDF and preserved implementation-alignment records. The exact PDF location has not yet been confirmed in the accessible server paths.
