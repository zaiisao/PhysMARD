# Separated velocity supervision diagnostics

This directory contains an inference-only, reversible-update study of separated root and limb velocity supervision for the original pretrained MARDM-DDPM-XL. **No persistent training was run.** The decoder and denoiser weights were frozen except during explicitly reversible one-step optimizer interventions; all interventions restored model parameters, buffers, optimizer state, and RNG.

## Results and decision

Read [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) for the decision, and [SEPARATED_VELOCITY_SUPERVISION_REPORT.md](SEPARATED_VELOCITY_SUPERVISION_REPORT.md) for methods and findings. `EXPERIMENT_PLAN.md` records the planned gates. The gates were evaluated in order: P1 passed the local decoder geometry criterion, P2 did not show reliable independent held-out reconstruction benefit but did improve a fixed-reference B6 proxy, so a small reversible P3 native-generation screen was run. P3 effects were negligible or unresolved.

## Main files

- `config.json`: resolved conditions and objective definitions.
- `velocity_components.py`: canonical root, world-oriented root-relative, and world velocity decomposition.
- `tests/test_velocity_components.py`: decomposition consistency test.
- `run_p1_decoder_corrections.py`, `eval_p1_fixed_b6.py`: decoder correction and fixed-reference B6 scoring.
- `run_p2_reversible_updates.py`: calibration-only one-step AdamW interventions and held-out evaluation.
- `run_p3_generation_screen.py`: reversible update plus matched native generation.
- `verify_p3_sampler_parity.py`: parity check for the local sampler loop.
- `summarize_*.py`, `plot_*.py`: aggregate tables and figures.
- `results/`: manifests, per-motion rows, bootstrap summaries, plots, and generated joints.

## Data and provenance

The evaluation panel is the existing 64-row validation panel from `research/temporal-diffusion-head`, stored externally at `/disk4/jaehoon/MARDM/temporal_diffusion_head/references/heldout_denoising_inputs.npz` (SHA-256 `35aa568acb2becbdcdd7aeca2e2252544668d56a044d99e22ef9febc6b010673`). Calibration and held-out source clusters were separated by source motion identifier; caption-segment aliases stay in the same cluster. P1 and P2 use all 64 rows for matched inference, with updates fit on calibration sources only and response summaries reporting held-out sources. P3 uses the 33 panel rows belonging to 30 held-out source clusters. The HumanML3D test partition was not used.

Primary denoiser checkpoint: `/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar`, EMA weights, SHA-256 `142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526`. Frozen AE checkpoint: `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`, SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`. The training normalization arrays are identified by hashes in `results/p1/manifest.json`. The B6 evaluator used only as a fixed-reference auxiliary in P1/P2 has SHA-256 `0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f`.

Checkpoint files and the source NPZ are referenced by absolute storage path and hash; they are intentionally not copied into this compact bundle. P1/P2 ran on an NVIDIA RTX A6000, PyTorch 2.2.0, CUDA 12.1. P3 used the same device and checkpoint. The host had other occupied GPUs; they were not interrupted.

## Units and alignment

Canonical HumanML3D RIC recovery yields 22 joints in metres at 20 FPS. Joint 0 is root/pelvis; foot indices are 7, 8, 10, 11. Horizontal components use world x,z. For valid transitions only:

`v_root[t] = 20 * (root[t+1] - root[t])`

`v_rel,j[t] = 20 * ((joint[j]-root)[t+1] - (joint[j]-root)[t])`

`v_world,j[t] = 20 * (joint[j,t+1] - joint[j,t]) = v_root[t] + v_rel,j[t]`.

The relative positions are computed after canonical recovery, so accumulated heading rotation is included. Velocity errors are against matched recorded targets, not zero-velocity penalties. Each component MSE averages over valid transitions, its joints, and x/z axes. The main objectives sum component MSEs with equal coefficient. Calibrated Gaussian variants use disjoint calibration source clusters; F combines observations through their linear covariance/precision structure rather than treating dependent residuals as independent likelihoods.

## Reproduction

Scripts expect the PhysMARD repository and external checkpoint/panel paths above. Run from the repository root with the project-compatible environment. Example commands are recorded in each result manifest; full P1/P2/P3 runs are expensive and are not needed to read the included results. The standalone decomposition test can be run with:

```sh
python -m unittest experiments.separated_velocity_supervision.tests.test_velocity_components
```

The native sampler parity check is recorded at `results/p3/sampler_parity.json`: CFG 4.5 matches `MARDM.generate` exactly (RMSE and max absolute difference zero) at MAR 1 and 18. The repository CFG=1 mask selector has a shape error; at CFG 1 the local path selects the conditional output directly, as mathematically required. No sampler parameters or generation settings were changed.

## Compact transfer archive

The companion ZIP contains the scripts, manifests, summaries, figures, generated world joints, and gzip-compressed per-motion records. Large checkpoints are excluded. The P1 raw CSV is retained as `.csv.gz` to keep the archive manageable; summaries and figures remain directly readable.
