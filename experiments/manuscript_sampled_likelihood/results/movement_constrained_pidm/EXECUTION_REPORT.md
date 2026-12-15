# Execution report — movement-constrained PIDM diagnostic

## Completion

The attached script ran unchanged on a dedicated worktree based on `research/gated-physical-likelihood` commit `2da2a6ab243425bd6a130d2ec4982c87b8a248bb`. The dedicated branch is `research/movement-constrained-pidm`.

Eight workers completed successfully: P0/B, P0/C, A/B, and A/C, each with seeds 2026121901 and 2026121902. Each worker used the script defaults of two blocks, four calibration and four held-out source motions per block, rank five, 10% budget, K=3, MAR=18, CFG=4.5, and its standard bootstrap settings. There were no runtime compatibility corrections.

## Runtime

- Python environment: `/home/sogang/jaehoon/MARDM/acmdm_foundation_workspace/.conda_env_acmdm/bin/python`, PyTorch 2.2.0.
- Device: four NVIDIA RTX A6000 GPUs. Two workers per GPU, with `CUDA_VISIBLE_DEVICES` mapping physical GPUs 0–3 to each worker's `cuda:0`.
- External worker artifacts: `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/movement_constrained_pidm_20261219/`.
- All eight worker manifests report `complete`. Merged `rows.csv` contains 77,616 records; `frontier.csv` contains 192 points. The merged output includes frontier plots, calibration-matched comparisons, and source-cluster bootstrap intervals.

No training, optimizer persistence, checkpoint edits, or unrelated process termination occurred. All worker outputs and logs are preserved in `workers/` and `logs/`.
