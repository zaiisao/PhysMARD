#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MARDM_CKPT="${ACMDM_MARDM_CHECKPOINT:-/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar}"
AE_CKPT="${ACMDM_MARDM_AE_CHECKPOINT:-/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar}"
GLOVE_DIR="${ACMDM_GLOVE_DIR:-/home/sogang/jaehoon/MARDM/glove}"
MARDM_BASE_CHECKPOINTS="${ACMDM_MARDM_BASE_CHECKPOINTS:-/disk1/jaehoon/MARDM/checkpoints}"
DATA_ROOT="${HUMANML3D_PARENT:-/disk4/jaehoon}"
OUT_ROOT="${ACMDM_MARDM_EVAL_ROOT:-/tmp/acmdm_mardm_standard/checkpoints}"
GPU="${ACMDM_MARDM_GPU:-2}"

mkdir -p "$OUT_ROOT/t2m/MARDM_DDPM_XL/model" "$OUT_ROOT/t2m/AE/model"
ln -sfn "$MARDM_CKPT" "$OUT_ROOT/t2m/MARDM_DDPM_XL/model/latest.tar"
ln -sfn "$AE_CKPT" "$OUT_ROOT/t2m/AE/model/latest.tar"
ln -sfn "$GLOVE_DIR" "$ROOT/glove"
ln -sfn "$MARDM_BASE_CHECKPOINTS" "$ROOT/checkpoints"

cd "$ROOT"
CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$ROOT/.conda_env_acmdm/bin/python" -u "$ROOT/evaluation_MARDM.py" \
  --name MARDM_DDPM_XL --model MARDM-DDPM-XL --dataset_name t2m \
  --dataset_dir "$DATA_ROOT" --checkpoints_dir "$OUT_ROOT" \
  --seed 712046 --num_workers 2 --time_steps 18 --cfg 4.5 \
  --temperature 1 --cal_mm
