#!/usr/bin/env bash
set -euo pipefail
PY=/home/sogang/jaehoon/MARDM/acmdm_foundation_workspace/.conda_env_acmdm/bin/python
DEVICE="$1"
SPLIT="$2"
shift 2
for ARRAY_INDEX in "$@"; do
  "$PY" experiments/arm_e_correction_transfer/run_reversible_parameter_update.py \
    --device "$DEVICE" --update-scale 1 --split "$SPLIT" --array-index "$ARRAY_INDEX" \
    --output "/disk4/jaehoon/MARDM/arm_e_correction_transfer/reversible_panel/${SPLIT}_${ARRAY_INDEX}"
done
