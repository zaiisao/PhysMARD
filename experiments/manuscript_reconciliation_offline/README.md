# Manuscript reconciliation offline diagnostics

See `EXECUTIVE_SUMMARY.md` for the decision and `REPORT.md` for methods, results, and limitations. `manifest.json` records input/output hashes, source refs, tensor shapes, normalization and device provenance. The supplied `physmard_reconciliation_kernels.py` is copied unchanged; repository adapters live in separate scripts and agent subdirectories.

## Reproduction

Set `PROJECT_PYTHON` to the project’s ACMDM/MARDM Python environment. Commands are from the repository root:

```sh
$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/physmard_reconciliation_kernels.py
$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e1_agent/run_e1_probe.py
$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/replay_e2_covariance.py --device cuda:0
$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e3_agent/replay.py
$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e3_agent/test_contact_pool_collision.py
$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e4_agent/run_e4.py
```

E1/E4 scripts use their recorded device settings; GPU is required for those model probes. E2 decodes saved latent completions only. E3 replays saved arrays and uses the documented S2-B model for its contact-token collision test. No command performs an optimizer step or writes model weights.

## Results and archive

Compact case tables and numeric artifacts are under `results/`, including `E1_per_case.csv`, `E2_per_case.csv`, `E2_velocities.npz`, `E3_per_case.csv`, `E3_substitution_world.npz`, `E4_per_case.csv`, `E4_MC_velocities.npz`, and their summaries/manifests. Reconstructed E2 paths are explicitly labeled non-identical to the historical fixed path. The compact archive path is `/tmp/physmard_manuscript_reconciliation_offline.zip`; it is created after report and manifest finalization.

The package is a bounded diagnostic, not complete reproduction of every requested handoff subtest. Known blockers and partial tests are listed in the executive summary, report, and manifest.
