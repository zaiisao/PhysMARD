# Execution report — GT contact likelihood and AE feasibility audit

## Completion

The supplied script ran without modification on branch `research/target-likelihood-feasibility`, based on compatible commit `2da2a6ab243425bd6a130d2ec4982c87b8a248bb`. Eight shards completed and were merged. No training, optimizer steps, posterior refit, or checkpoint changes occurred.

## Runtime configuration

- Script: `experiments/manuscript_sampled_likelihood/physmard_target_feasibility.py` (copied unchanged from the supplied attachment).
- Python: `/home/sogang/jaehoon/MARDM/acmdm_foundation_workspace/.conda_env_acmdm/bin/python`, PyTorch 2.2.0, CUDA available, four devices visible.
- Hardware: four NVIDIA RTX A6000 GPUs. Two workers per GPU, mapped to physical GPUs 0–3 via `CUDA_VISIBLE_DEVICES` and logical `cuda:0`.
- Workers: shards 0–7, deterministic seed 2026121901, 128-motion validation panel, two posterior draws, chunk size 8, 4,000 bootstrap replicates.
- External worker root: `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/target_likelihood_feasibility_20261219/`.

Each worker completed 3,840 rows. The merged `cases.csv` contains 30,720 rows. All worker manifests, per-worker cases, reports, and logs are preserved in `workers/` and `logs/`.

## Validation and compatibility

The script ran unchanged. The merge contains all eight non-overlapping shards and reports complete worker status. The saved velocity identity error was finite for 20,480 intervention rows, with maximum absolute error 1.1325×10⁻⁴ m/s. No compatibility correction was needed.

The machine's `/disk4` filesystem was 97% utilized at launch with approximately 224 GB free. The result bundle is compact and included in Git; no model checkpoints or large generated motion archives were added.
