# PhysMARD — Phase 2: Contact Instability and Representation Diagnostic

## 1. Environment, Evaluator, Panel & Storage Resolution
- **Python Environment**: `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python` (`Python 3.10.13`, `torch 2.2.0`, `CUDA 12.1`, `cuda.is_available() == True`), matching `config.json`.
  - Verified CPU loading & inference for frozen `AE_Model` (`/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`) and `MARDM-DDPM-XL` (`update096000.tar`, `ema_mardm`, `diffmlps_predict_xstart=True`).
- **Revised B6 Evaluator**: Located at `/home/sogang/.codex/worktrees/retrospective-sampler-audit/repro_workspace/.worktrees/contact-aware-physical-evaluation/experiments/contact_aware_evaluation/scripts/summarize_regional_contact_metrics.py` and its caches in `outputs/` (`recorded_validation_teacher_probabilities.npz`, `vanilla_generation_contact_posteriors.npz`, `vanilla_b6_geometry_points_followup.npz`).
  - Note: `vanilla_generation_contact_posteriors.npz` includes `C_DDPM_Z0_u191500_ema_native` and `recorded_reference`, but not `C_DDPM_Z0_u096000_ema_native`. For `96k EMA` and `AE D(E(X))`, we ran the same frozen B6 teacher (`humanml3d_best.pt`) and `unrestricted_support_height_inference.py` (`samples=8` for `96k EMA` posterior, `samples=1` for `mean_points`, `seed=734101+panel_index`).
- **Panel Hash**: `dev_panel_256.json` SHA-256 `0b4c4b012b6f9f606f65a8eb0b976e877fe5b118235e6dfd266fe08903fe12d0` matches `summarize_regional_contact_metrics.py` and `contact_conditioned_underpressure_cache.json`.
- **Storage**: `/disk2` has **1.7 TB** free (`5%` of 1.8 TB), `/disk3` has 68 GB free, `/disk1` has 20 GB free, `/dev/sdd2` has 19 GB free, and `/disk4` has 0 GB free. Full `C_DDPM_Z0` `.tar` checkpoints are **4.69 GB** (~4.37 GiB) each; a run saving 6–8 checkpoints needs ~30–40 GB, so subsequent training checkpoints should be written to `/disk2`.

## 2. Subset & Methodology
- **64-Item Stratified Subset**: Selected deterministically from `dev_panel_256.json` (`walking`: 20, `stationary`: 16, `deliberate_foot_lift`: 8, `running`: 8, `jumping`: 6, `dancing`: 6; unique `motion_id`s; `other` excluded). Manifest: `experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json`.
- **Contact & Instability Metrics** (20 Hz, `dt = 0.05 s`, horizontal `(x, z)` in cm, regional PAD + TOE_TIP):
  - **Temporal Decomposition**: Centered moving average with linear-extrapolated boundary padding (`W = 5` frames / `0.25 s` for `N >= 5`; `W = 3` for `N in {3, 4}`; exact linear fit for `N = 2`, flagged as `is_short_episode = (N < 5)`). This separates slow accumulated drift (`slow_speed_cm_s`, `net_disp_cm`) from rapid positional jitter (`fast_jitter_rms_cm`, `detrended_rms_cm`, `accel_cm_s2`).
  - **Analytical Validation**: Passed before real evaluation:
    - Constant trajectory: all metrics `0.0`.
    - Linear drift (`10.0 cm/s`): `mean_speed_cm_s = 10.0`, `slow_speed_cm_s = 10.0`, `detrended_rms_cm = 6.05e-16`, `fast_jitter_rms_cm = 6.05e-16`, `accel_cm_s2 = 2.52e-13`.
    - 5 Hz oscillation (`1.0 cm` amp): `detrended_rms_cm = 0.706 cm`, `fast_jitter_rms_cm = 0.832 cm`, `accel_cm_s2 = 400.0 cm/s^2`.
- **Evaluation Protocol**:
  - **Recorded vs. AE `D(E(X))`**: Paired comparison over **916 identical clean-reference B6 contact episodes** (`179` short episodes `< 5` frames).
  - **Free Generation (`96k EMA`, `191.5k EMA`)**: Activity-matched distribution comparison using each source's own inferred all-contact B6 posterior (`960` episodes / `223` short for `96k`; `975` episodes / `223` short for `191.5k`).

## 3. Measured Results (64-Item Panel)

| Source | Motions / Episodes | Coverage | Contact Speed (cm/s) | Ep. Duration (s) | Path (cm) | Net Disp (cm) | Max Exc (cm) | RMS Dev (cm) | Detrended RMS (cm) | Slow Speed (cm/s) | Fast Jitter RMS (cm) | Accel (cm/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Recorded** | 64 / 916 | 0.852 | 12.76 | 0.893 | 10.48 | 7.12 | 7.54 | 2.55 | 1.22 | 19.97 | 0.532 | 322.1 |
| **AE `D(E(X))`** | 64 / 916 | 0.852 | 13.27 | 0.893 | 10.84 | 7.20 | 7.62 | 2.58 | 1.23 | 20.19 | 0.545 | 343.3 |
| **Paired Δ (`AE - Rec`)** | 916 paired | — | **+0.51** | 0.000 | **+0.36** | **+0.08** | **+0.08** | **+0.03** | **+0.02** | **+0.23** | **+0.013** | **+21.2** |
| **DDPM z0 96k EMA** | 64 / 960 | 0.756 | 31.56 | 0.767 | 18.74 | 10.59 | 11.45 | 4.09 | 1.72 | 35.41 | 0.714 | 555.0 |
| **DDPM z0 191.5k EMA** | 64 / 975 | 0.739 | 30.18 | 0.743 | 17.19 | 9.75 | 10.51 | 3.75 | 1.60 | 32.19 | 0.710 | 543.2 |

### Stationary Subset (16 Motions) & Walking Subset (20 Motions)
- **Stationary (`16` motions)**:
  - **Recorded** (`82` ep, cov `0.979`, dur `3.20 s`): speed `3.58 cm/s`, net disp `4.73 cm`, fast jitter RMS `0.287 cm`, accel `143.8 cm/s²`.
  - **AE `D(E(X))`** (`82` ep, cov `0.979`, dur `3.20 s`): speed `3.86 cm/s`, net disp `5.18 cm`, fast jitter RMS `0.296 cm`, accel `157.7 cm/s²`.
  - **DDPM z0 96k EMA** (`142` ep, cov `0.933`, dur `1.74 s`): speed `16.90 cm/s`, net disp `12.52 cm`, fast jitter RMS `0.669 cm`, accel `455.1 cm/s²`.
  - **DDPM z0 191.5k EMA** (`139` ep, cov `0.918`, dur `1.74 s`): speed `16.37 cm/s`, net disp `13.01 cm`, fast jitter RMS `0.574 cm`, accel `441.1 cm/s²`.
- **Walking (`20` motions)**:
  - **AE `D(E(X))`** (`345` ep, cov `0.762`, dur `0.628 s`): speed `15.33 cm/s`, net disp `8.14 cm`, fast jitter RMS `0.494 cm`, accel `284.1 cm/s²` (vs. Recorded `345` ep: net disp `8.10 cm`, fast jitter RMS `0.484 cm`, accel `267.4 cm/s²`).
  - **DDPM z0 96k EMA** (`379` ep, cov `0.728`, dur `0.539 s`): speed `30.24 cm/s`, net disp `10.67 cm`, fast jitter RMS `0.563 cm`, accel `426.4 cm/s²`.
  - **DDPM z0 191.5k EMA** (`403` ep, cov `0.725`, dur `0.507 s`): speed `26.53 cm/s`, net disp `8.45 cm`, fast jitter RMS `0.602 cm`, accel `410.8 cm/s²`.

## 4. Explicit Answers
1. **Does the autoencoder introduce substantial contact instability?**
   **No.** Across 916 paired clean-reference episodes, `D(E(X))` adds only `+0.51 cm/s` contact speed (`12.76` -> `13.27 cm/s`), `+0.08 cm` net displacement, `+0.013 cm` fast jitter RMS, and `+21.2 cm/s²` acceleration.
2. **Does diffusion generation introduce additional instability beyond autoencoder reconstruction?**
   **Yes, overwhelmingly.** Both `96k EMA` (`31.56 cm/s`) and `191.5k EMA` (`30.18 cm/s`) more than double overall contact speed vs. `D(E(X))` (`13.27 cm/s`), and increase stationary contact speed by >4x (`16.90` / `16.37 cm/s` vs. `3.86 cm/s`) while fragmenting long stationary episodes (`3.20 s` -> `1.74 s`).
3. **Is the measured excess predominantly accumulated drift, rapid jitter, or both?**
   **Both.** Accumulated drift accounts for the largest positional excursion (stationary net displacement rises from `5.18 cm` in AE to `12.52–13.01 cm`, and slow-component speed rises from `20.19` to `32.19–35.41 cm/s` overall), while rapid jitter also doubles to triples in stationary contact (fast jitter RMS `0.296` -> `0.574–0.669 cm`; framewise acceleration `157.7` -> `441.1–455.1 cm/s²`).
4. **Do these findings motivate velocity supervision, episode-level anchoring, or both?**
   **Both.** Velocity/jitter supervision targets the high-frequency frame-to-frame oscillation (`accel` and `fast_jitter_rms`), while episode-level positional anchoring is needed to prevent slow accumulated drift during sustained stationary contact (`net_disp_cm`).
5. **Are there remaining representation or environment blockers before implementing endpoint physical reconstruction?**
   - **Environment**: Resolved (`/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python`).
   - **Storage**: Resolved if checkpoints are directed to `/disk2` (`1.7 TB` free); `/dev/sdd2` (`19 GB` free) is insufficient for multi-checkpoint runs.
   - **Representation**: The frozen AE is **not** a bottleneck (`+0.51 cm/s` paired delta), so gradient flow through `AE.decode` during endpoint physical reconstruction is well-founded.

## 5. Artifacts & Commands
- **Script**: `experiments/from_scratch/scripts/run_representation_diagnostic.py`
- **Command**: `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python /home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_representation_diagnostic.py` (completed in `10.6 s` on CPU)
- **Outputs** (`experiments/from_scratch/diagnostics/representation_diagnostic/`):
  - `subset_64_manifest.json`
  - `per_motion_results.json`
  - `contact_instability_comparison.png`
  - `activity_stratified_contact_speed.png`
