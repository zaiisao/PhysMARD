# Arm E correction transfer study

This directory holds the offline correction-transfer audit. No persistent training is authorized or launched.

## Initial results

- `EXPERIMENTAL_HISTORY_RECONCILIATION.md` distinguishes located raw evidence from historical claims and records the Arm E artifact gap.
- `reanalyze_rd_errors.py` reconstructs the position-error energies and cross terms from committed RD per-motion CSVs.
- `results/rd_error_energy_reanalysis.json` contains all checkpoint/mask/timestep comparisons and source-motion bootstrap intervals.

The historical Arm E correction is not yet exactly reproducible because its implementation and raw outputs were not found. Any newly defined coordinate correction will be called an Arm-E-style reconstruction and will state its exact support geometry, residual, mask, optimizer, and target reduction.

## Environment

Use the MARDM project environment documented in the parent PhysMARD repository, plus the official frozen MARDM AE, MARDM-DDPM-XL, and B6 checkpoints referenced by their provenance manifests. GPU access must be checked before model inference. Large tensors/checkpoints belong on server storage, with compact per-motion CSV/JSON and SHA-256 manifests committed here.
