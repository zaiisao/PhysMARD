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

## Output-preserving follow-up

The follow-up report and executive summary supersede the first-pass conclusions where noted. The corrected Jacobian sign uses gradient descent `-J J^T g`; root-detached VJP directions are passed through the unrestricted output JVP. The original coordinate-corrected motion is encoded directly once for the D3 target. The second AE round-trip parameter deltas from the initial pass are superseded.

```bash
$PY experiments/arm_e_correction_transfer/run_output_preserving_transfer.py \
  --device cuda:0 --out experiments/arm_e_correction_transfer/results/output_preserving_transfer
$PY experiments/arm_e_correction_transfer/summarize_output_preserving_transfer.py \
  --input experiments/arm_e_correction_transfer/results/output_preserving_transfer
$PY experiments/arm_e_correction_transfer/run_decoder_jacobian_products.py \
  --device cuda:0 \
  --output experiments/arm_e_correction_transfer/results/jacobian_products_corrected
$PY experiments/arm_e_correction_transfer/export_sampler_final_latents.py \
  --device cuda:0 \
  --out experiments/arm_e_correction_transfer/results/sampler_survival/panel_terminal_latents.npz
$PY experiments/arm_e_correction_transfer/run_generated_teacher_transfer.py \
  --device cuda:0 \
  --sampler-latents experiments/arm_e_correction_transfer/results/sampler_survival/panel_terminal_latents.npz \
  --out experiments/arm_e_correction_transfer/results/generated_teacher_transfer_exact
$PY experiments/arm_e_correction_transfer/evaluate_cross_motion_updates.py \
  --init rd --fit-h5 --target-delta-root /disk4/jaehoon/MARDM/arm_e_correction_transfer/corrected_targets \
  --device cuda:0 --out experiments/arm_e_correction_transfer/results/cross_motion_rd_corrected
```

Repeat the reversible evaluator with `--init vanilla --device cuda:2` for the official vanilla EMA checkpoint's saved optimizer state. In this audit, the vanilla candidate model updates were generated from its checkpoint's raw `mardm` weights and optimizer state; the RD candidate uses the raw RD +10k checkpoint and its optimizer state. These are separate provenance conditions, not matched optimizer histories.

The corrected target-only parameter delta tensors are intentionally kept outside Git under `/disk4/jaehoon/MARDM/arm_e_correction_transfer/corrected_targets/{rd,vanilla}/calibration_{1,2,3,5,6}/target_deltas.pt`. The committed `results/corrected_target_manifests/` records target decode parity, checkpoint, update settings, and exact restoration checks. Final corrected cross-motion outputs and generation runs are under `results/cross_motion_*_corrected/` and `results/cross_generation_*_corrected/`; exact panel masks, noise, reference latents, contact paths, captions, lengths, and normalization are in `results/cross_eval_inputs/`.

Key checkpoint identities: official vanilla MARDM-DDPM-XL SHA-256 `142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526`; frozen AE SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`; frozen B6 SHA-256 `0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f`; RD +10k checkpoint SHA-256 `74904883acb57a66f7d3c1a3ca8882a774ce2c5f85dff1b19df0059c0bfb8ff0`.
