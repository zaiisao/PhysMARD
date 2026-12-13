#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN=/home/sogang/jaehoon/MARDM/acmdm_foundation_workspace/.conda_env_acmdm/bin/python
EXP_CONFIG=experiments/root_detached_physical_supervision/config.json
FIXED_PANEL=/disk4/jaehoon/MARDM/arm_e_correction_transfer/panel32_reference.npz
RD_CHECKPOINT_ROOT=/disk4/jaehoon/MARDM/root_detached_physical_supervision/checkpoints
RESULTS_ROOT=/disk4/jaehoon/MARDM/arm_e_correction_transfer/rd_reconstruction32
for STEP in 000000 000300 001000 003000 010000; do
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" experiments/root_detached_physical_supervision/evaluate_reconstruction.py \
    --config "$EXP_CONFIG" \
    --checkpoint "$RD_CHECKPOINT_ROOT/step${STEP}.tar" \
    --reference "$FIXED_PANEL" \
    --output "$RESULTS_ROOT/step${STEP}" \
    --weight-keys mardm ema_mardm \
    --timesteps 0 24 --mask-modes partial all \
    --seed 83412 --batch-size 8 --device cuda:0
done
