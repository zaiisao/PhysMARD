# Comprehensive failure audit status

This is an interim branch push. The targeted support-pivot diagnostic is complete and machine-readable. The broader source audit, direct contact-gradient analysis on recorded/generated motions, loss-landscape tests, native/physical reversible update comparisons, propagation localization, oracle feasibility, posterior corruption robustness, and required synthesis reports remain in progress. No persistent training has been launched.

## Additional completed stages

- Fixed-path contact gradients on saved P0 EMA generation, 192 cases, with 32 source IDs, two seeds, and stick/slide/air plans. Includes B6, P3, and Eq. 51 component gradients through RIC recovery, decomposition verification, source-cluster summaries, and exact P3 HMM tests.
- Offline reconciliation of the existing eight-shard 128-motion target-feasibility campaign. Added paired 128-source bootstrap summaries and a compact suppression-landscape plot without rerunning motion generation or model evaluation.

The source provenance of the fitted manuscript posterior has now been traced. Its saved `path_log_prob` snapshot matches the pre-fix cross-batch advanced-indexing implementation, and its 64-update source fit used that score with `omega_weak=10`. The later P3 factorial manifest independently marks the archived weak-NLL comparison invalid and reproduces a much smaller corrected paired-batch value. P3's own 64-update continuation set `omega_weak=0`, but inherited the affected source initialization. This is a plausible posterior-quality contributor, not yet a demonstrated explanation of generator coordination failures. See `POSTERIOR_PROVENANCE_AUDIT.md`.

A 32-source paired P3 posterior-corruption probe is complete on the validation split. It tests root drift, root jitter, heading drift, and a RIC-correct rigid vertical shift on recorded motions and AE reconstructions, using two common-random-number geometry draws. A 30 mm root-only perturbation was rejected during correctness validation because it did not move recovered feet. The accepted implementation also translates all non-root RIC Y coordinates and asserts the recovered ankle shift. Under a 0.15 m/s root drift, inferred sticking-transition probability fell by 0.368 and sliding rose by 0.256, while fixed-reference support speed rose by 0.125 m/s. A 30 mm rigid lift raised the posterior airborne probability by 0.058. Results and source-cluster intervals are under `results/posterior_corruption/`.

The principal remaining work is GT/corruption gradient response, posterior robustness beyond fixed paths, reversible native-versus-physics parameter updates, gradient propagation, oracle feasibility, and completing the required synthesis/report suite. No persistent training has been launched.
