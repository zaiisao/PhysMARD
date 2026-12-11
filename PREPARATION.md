# PhysMARD — Endpoint Physical Reconstruction: Preparation

## 1. Isolated Worktree & Branch
- **Worktree**: `/home/sogang/jaehoon/MARDM/endpoint_recon_workspace`
- **Branch**: `research/endpoint-physical-reconstruction`
- **Base Commit**: `80bfd9d` (`Include scored generations in live run status`, from `research/mardm-from-scratch-reproduction`)
- Existing repositories, checkpoints, and research artifacts were preserved untouched.

## 2. Direct-z0 DDPM Checkpoints (`C_DDPM_Z0`)
Located in `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/`:
- **96k Checkpoint**: `update096000.tar`
  - **SHA-256**: `fe69641b83eec99e2cf1cb0d94d7e599cbb527208e9b3b1daa14370bf42bc954`
  - **Verified Contents** (via `zipfile` + `data.pkl` inspection): contains raw weights (`mardm`), EMA weights (`ema_mardm`, `ema`), optimizer (`opt_mardm`), scheduler (`scheduler`), data-order (`perm`, `cursor`), RNG state (`rng`), and step metadata (`epoch`, `step`, `total_it`).
- **191.5k Final Checkpoint**: `update191500.tar` (hardlinked with `latest.tar`)
  - **SHA-256**: `87b62d513b83410b7562be2526dab6ab9af049d272ca0bf194ba97284419f0ca`
- **Training Config**: `config.json` (`MARDM-DDPM-XL`, `clean_latent` parameterization, seed `3407`, batch size `64`, `lr=0.0002`, `ema_decay=0.9999`, `target_updates=191500`).
- **Run Status**: `status.json` confirms completion at step `191500`, epoch `499`.

## 3. Frozen B6 Contact Teacher
- **Checkpoint**: `/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt`
  - **SHA-256**: `0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f` (exact match)
- **Inference Source**: `/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py`
  - **SHA-256**: `14a788d2eaeae847e3cab6b319866ed444433df6e8f028e77d12f68fd11180ed` (exact match)

## 4. Frozen Autoencoder, Panels, Generations & Physical Evaluation
- **Frozen Autoencoder**: `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar` (symlinked via `/home/sogang/jaehoon/MARDM/checkpoints`)
  - **SHA-256**: `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79` (matches `config.json` `frozen_ae_sha256`)
- **256-item Development Panel**: `/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/manifests/dev_panel_256.json`
- **Saved Generation Arrays** (256-item panel):
  - `C_DDPM_Z0_u096000_ema_native/generated_dev_panel_256.npz`
  - `C_DDPM_Z0_u191500_ema_native/generated_dev_panel_256.npz`
  - Both under `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/generations/`
- **Contact-Conditioned Physical Evaluation**: `/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/score_physical_panel.py`

## 5. Relevant Source Files & Functions
- **Native direct-z0 training**: `experiments/from_scratch/scripts/train_run.py` (`clean_latent` parameterization)
- **DDPM reverse-transition KL & endpoint likelihood**: `models/DiffMLPs.py` (`create_diffusion`), `diffusions/diffusion.py`, `diffusions/gaussian_diffusion.py`
- **Differentiable latent decoding**: `models/AE.py` (`AE.decode`)
- **B6 geometry & contact-path inference**:
  - `private/physmard_source_review/foot_geometry_current.py` (`derive_support_geometry`, `load_support_geometry`)
  - `private/physmard_source_review/unrestricted_support_height_inference.py` (`foot_potentials`, `infer`, `forward_backward`, `augmented_potentials`)
- **Contact-conditioned physical evaluation**: `experiments/from_scratch/scripts/score_physical_panel.py` (`motion_metrics`, `recover`)

## 6. Hardware, Storage & Environment
- **GPUs**: 4x NVIDIA RTX A6000 (49,140 MiB each). GPU 0 (339 MiB used) and GPU 2 (17 MiB used) are available; GPU 1 (14,925 MiB) and GPU 3 (24,726 MiB) are occupied.
- **Storage**: `/dev/sdd2` has **19 GB** free (98% of 879 GB used). Space is tight for large new checkpoint runs.
- **Environment / Blocker**: `python3` (3.8.10) and `python3.10` on `PATH` do not have `torch` installed. `config.json` records `Python 3.10.13` + `torch 2.2.0` + `CUDA 12.1`; the corresponding virtualenv/conda environment must be located or activated before running training/evaluation.

## 7. Verification Commands Executed
- `git worktree add -b research/endpoint-physical-reconstruction /home/sogang/jaehoon/MARDM/endpoint_recon_workspace research/mardm-from-scratch-reproduction` -> exit 0
- `sha256sum` on `update096000.tar`, `update191500.tar`, `humanml3d_best.pt`, `unrestricted_support_height_inference.py`, and `AE/model/latest.tar` -> all verified
- `zipfile` + `data.pkl` key inspection on `update096000.tar` -> verified raw/EMA weights, optimizer, scheduler, `perm`/`cursor`, `rng`, `epoch`/`step`/`total_it`
- `nvidia-smi`, `df -h .` -> verified GPUs and 19 GB free storage
