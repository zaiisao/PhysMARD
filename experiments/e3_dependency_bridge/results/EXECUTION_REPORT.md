# Execution report — E3 dependency bridge

## Completion

The supplied `physmard_e3_dependency_bridge.py` ran unchanged. Four workers each completed generation followed by scoring in the same output directory. The workers were E3 A EMA and E3 B EMA at seeds 2026122001 and 2026122002. No training, optimizer update, or checkpoint modification occurred.

## Code and runtime provenance

- Generation code worktree at commit `eb59855`.
- Score code worktree at commit `4ed789ce248e1376a6aa2494ccbe0a4cc4d8c15c`.
- The exact `panel_selection.json` from `4ed789c` was passed to all generation workers.
- Python environment `/home/sogang/jaehoon/MARDM/acmdm_foundation_workspace/.conda_env_acmdm/bin/python`, PyTorch 2.2.0.
- Four NVIDIA RTX A6000 GPUs, one worker per GPU.
- Each worker generated 32 samples per caption at MAR 1 and 18, CFG 1, over the selected 16-caption panel, then scored intact and block-shuffled ensembles.

The four workers each produced 9,216 per-motion metric rows. The merged paired-contrast table contains 782 rows. The merged report and individual worker logs and manifests are included in this directory.

## Generated arrays

The four generated ensemble archives are retained on server storage at `/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/dependency_bridge_20261220/`. Each is approximately 67 MB. Their SHA-256 values and exact paths are recorded in `execution_manifest.json`. The NPZ files are excluded from Git. No compatibility corrections were required.
