#!/bin/sh
set -eu
ROOT=/home/sogang/jaehoon/MARDM/repro_workspace
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
SCRIPT=$ROOT/experiments/from_scratch/scripts/train_run.py
LOG=$ROOT/experiments/from_scratch/logs
mkdir -p "$LOG"

tmux new-session -d -s mardm_repro_A "cd '$ROOT'; export CUDA_VISIBLE_DEVICES=0; exec '$PY' '$SCRIPT' --arm A_DDPM_EPS --device 0 --out /disk1/jaehoon/MARDM/from_scratch_runs/A_DDPM_EPS > '$LOG/A_DDPM_EPS.log' 2>&1"
tmux new-session -d -s mardm_repro_B "cd '$ROOT'; export CUDA_VISIBLE_DEVICES=0; exec '$PY' '$SCRIPT' --arm B_SIT --device 0 --out '$ROOT/experiments/from_scratch/runs/B_SIT' > '$LOG/B_SIT.log' 2>&1"
tmux new-session -d -s mardm_repro_C "cd '$ROOT'; export CUDA_VISIBLE_DEVICES=2; exec '$PY' '$SCRIPT' --arm C_DDPM_Z0 --device 0 --out '$ROOT/experiments/from_scratch/runs/C_DDPM_Z0' > '$LOG/C_DDPM_Z0.log' 2>&1"

tmux list-sessions
