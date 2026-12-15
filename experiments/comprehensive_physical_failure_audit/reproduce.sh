#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python}
DEVICE=${DEVICE:-cuda:0}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$PYTHON" -u experiments/comprehensive_physical_failure_audit/synthetic_support_pivot_audit.py --device "$DEVICE"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$PYTHON" -u experiments/comprehensive_physical_failure_audit/contact_gradient_field.py --device "$DEVICE"
"$PYTHON" experiments/comprehensive_physical_failure_audit/summarize_contact_gradients.py
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$PYTHON" -u experiments/comprehensive_physical_failure_audit/posterior_corruption_response.py --device "$DEVICE"
"$PYTHON" experiments/comprehensive_physical_failure_audit/summarize_posterior_corruption.py
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$PYTHON" -u experiments/comprehensive_physical_failure_audit/gt_directional_loss_landscape.py --device "$DEVICE"
"$PYTHON" experiments/comprehensive_physical_failure_audit/summarize_gt_directional_landscape.py
"$PYTHON" -m pytest -q experiments/comprehensive_physical_failure_audit/tests/test_contact_chain_enumeration.py
