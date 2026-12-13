# Arm E correction transfer study

This directory holds the offline correction-transfer audit. No persistent training is authorized or launched.

## Initial results

- `EXPERIMENTAL_HISTORY_RECONCILIATION.md` distinguishes located raw evidence from historical claims and records the Arm E artifact gap.
- `reanalyze_rd_errors.py` reconstructs the position-error energies and cross terms from committed RD per-motion CSVs.
- `results/rd_error_energy_reanalysis.json` contains all checkpoint/mask/timestep comparisons and source-motion bootstrap intervals.

The historical Arm E correction is not yet exactly reproducible because its implementation and raw outputs were not found. Any newly defined coordinate correction will be called an Arm-E-style reconstruction and will state its exact support geometry, residual, mask, optimizer, and target reduction.

## Environment

Use the MARDM project environment documented in the parent PhysMARD repository, plus the official frozen MARDM AE, MARDM-DDPM-XL, and B6 checkpoints referenced by their provenance manifests. GPU access must be checked before model inference. Large tensors/checkpoints belong on server storage, with compact per-motion CSV/JSON and SHA-256 manifests committed here.

## Reproduction commands

The commands below use the ACMDM isolated environment because it has the compatible PyTorch 2.2/CUDA 12.1 stack. They do not start training.

```bash
PY=/home/sogang/jaehoon/MARDM/acmdm_foundation_workspace/.conda_env_acmdm/bin/python
$PY experiments/arm_e_correction_transfer/prepare_panel.py
$PY experiments/arm_e_correction_transfer/run_coordinate_transfer.py \
  --output /disk4/jaehoon/MARDM/arm_e_correction_transfer/coordinate_transfer \
  --device cuda:2
$PY experiments/arm_e_correction_transfer/summarize_coordinate_transfer.py
bash experiments/arm_e_correction_transfer/run_rd_vector_reconstruction.sh
$PY experiments/arm_e_correction_transfer/summarize_rd_vector_reconstruction.py
$PY experiments/arm_e_correction_transfer/run_latent_feasibility.py \
  --out /disk4/jaehoon/MARDM/arm_e_correction_transfer/latent_feasibility \
  --device cuda:2 --steps 120
$PY experiments/arm_e_correction_transfer/run_decoder_jacobian_products.py \
  --device cuda:0 \
  --output /disk4/jaehoon/MARDM/arm_e_correction_transfer/jacobian_products
$PY experiments/arm_e_correction_transfer/run_reversible_parameter_update.py \
  --device cuda:2 --update-scale 1 --split calibration \
  --output /disk4/jaehoon/MARDM/arm_e_correction_transfer/reversible_update/calibration
$PY experiments/arm_e_correction_transfer/distillation_weighting.py
bash experiments/arm_e_correction_transfer/run_reversible_panel.sh cuda:0 calibration 2 3 5 6
bash experiments/arm_e_correction_transfer/run_reversible_panel.sh cuda:2 heldout 4 12 16 20
$PY experiments/arm_e_correction_transfer/results/sampler_survival/run_sampler_survival.py \
  --device cuda:0 --out /disk4/jaehoon/MARDM/arm_e_correction_transfer/sampler_survival
```

`run_coordinate_transfer.py` is an explicitly defined reconstruction of Arm E, not its exact original implementation. `run_latent_feasibility.py` uses the frozen AE and fixed contact geometry/path, held-out panel entries only, and records a no-gradient case when a sequence has no sticking transitions. The arrays contain padded sequences; read `lengths` before computing any temporal metric. Reconstruction data use physical HumanML3D 67D coordinates in the canonical repository feature order. Joints are in metres; contact-support speed uses metres/second at 20 FPS; the calibrated B6 displacement NLL uses metres/frame and no FPS conversion.

`run_decoder_jacobian_products.py` uses matrix-free latent VJPs and decoder JVPs; it never materializes a dense Jacobian. `run_reversible_parameter_update.py` reloads the same +10k RD raw checkpoint and saved AdamW state before each D arm, seeds the same stochastic path, and verifies restoration. Its per-objective scalar weights are gradient-norm matched and should be treated as diagnostic scaling, not calibrated likelihood weights.

`run_reversible_panel.sh DEVICE SPLIT INDEX...` repeats the scale-1 reversible comparison over selected array indices; the committed 5/5 panel used GPU0 and GPU2. `run_sampler_survival.py` reproduces the single-motion timing probe. CFG=1 uses the intended conditional-only branch because the current `forward_with_CFG` mask duplication is malformed for scale 1; no model code is altered.
