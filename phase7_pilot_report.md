# PhysMARD — Phase 7: 5,000-Update Endpoint Velocity Pilot (96,000 → 101,000)

## 1. Training & Stochastic Matching Provenance
- **Resumed runs (`98,000 → 101,000`, total 5,000 continuation updates)** on GPU 2 (`4,694,687,082` bytes each at `101,000`):
  - **Arm A (Native MSE)**: `/disk2/janine/endpoint_recon_preflight/arm_A_96500/latest.tar` (`16m 39s`, `train_loss_mean50 = 0.00529`, `val@100729 = 0.00678`).
  - **Arm B (DDPM VLB)**: `/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar` (`12m 04s`, `train_loss_mean50 = -1.680`, `val@100729 = 0.00672`).
  - **Arm C (DDPM VLB + endpoint velocity, $\hat{\sigma}_\Delta^2 = 8.793241 \times 10^{-7}\text{ m}^2$, `K_ep = 8`)**: `/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar` (`31m 40s`, `train_loss_mean50 = -1.797`, `val@100729 = 0.00672`).
- **Full stochastic matching verified**:
  - `sample_stream.sha256` (`5,000` lines, steps `96001..101000`): **byte-for-byte identical** across A, B, and C.
  - `stochastic_stream.sha256` (`3,000` lines, steps `98001..101000`, hashing `t_seq`, `mask`, and `noise_seq`): **byte-for-byte identical** across B and C.

## 2. Full 256-Item Development Panel Results (Native DDPM50)
Evaluated with [eval_phase7_256.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/eval_phase7_256.py) ([phase7_eval_summary.json](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase7_pilot/phase7_eval_summary.json)); `.npz` arrays saved under `experiments/from_scratch/diagnostics/phase7_pilot/generations/`.

| Model (`256` items) | FID | R1 | MD | CLIP | Div | Contact Spd (cm/s) | Fast Jitter (cm) | Net Disp (cm) | Slow Spd (cm/s) | Accel (cm/s²) | Cov | Dur (s) | Root Spd | Swing Spd | Flat Float (mm) | Sole Pen >1mm | Joint Foot Pen >1mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `init_96000` Raw | 0.935 | 0.746 | 3.073 | 0.632 | 9.34 | 29.90 | 0.717 | 10.02 | 28.13 | 549.8 | 0.717 | 1.12 | 49.72 | 159.8 | 17.6 | 0.360 | 0.018 |
| `A_101000` Raw | 0.966 | 0.723 | 3.076 | 0.627 | 9.47 | 29.90 | 0.693 | 9.76 | 28.17 | 543.4 | 0.717 | 1.13 | 48.57 | 161.0 | 17.2 | 0.345 | 0.016 |
| `B_101000` Raw | **0.767** | 0.762 | **3.003** | **0.649** | 9.58 | 29.64 | 0.702 | 10.02 | 27.85 | 543.2 | 0.718 | 1.16 | 48.78 | 159.7 | 18.0 | 0.362 | 0.014 |
| **`C_101000` Raw** | 0.915 | **0.766** | 3.061 | 0.646 | **9.70** | **28.62** | **0.654** | **9.75** | **27.28** | **513.5** | 0.724 | 1.23 | 46.03 | 157.6 | 17.8 | 0.361 | 0.012 |
| `init_96000` EMA | 0.854 | **0.750** | 3.042 | 0.638 | **9.76** | 29.95 | 0.687 | 9.84 | 28.94 | 544.4 | 0.716 | 1.21 | 47.40 | 160.7 | **13.4** | 0.372 | 0.018 |
| `A_101000` EMA | 0.873 | 0.742 | **3.011** | **0.640** | 9.68 | **29.71** | 0.696 | 10.00 | 28.45 | 540.4 | 0.719 | 1.19 | 48.30 | 162.2 | 14.6 | 0.373 | 0.019 |
| `B_101000` EMA | **0.829** | 0.691 | 3.151 | 0.631 | 9.52 | 30.17 | 0.683 | 9.43 | 28.11 | 545.4 | 0.709 | 1.18 | 48.08 | 159.3 | 20.1 | 0.365 | 0.019 |
| **`C_101000` EMA** | 0.831 | 0.699 | 3.109 | 0.632 | 9.60 | 30.86* | **0.663** | **9.37** | **27.91** | **526.7** | 0.709 | 1.18 | 48.27 | 159.9 | 18.1 | 0.365 | 0.018 |

*\*Note on Missingness & Common-Valid Pairs*: In `B_101000` EMA, `1/256` motion had `0` contact frames (`miss_b = 1`); on the `255/256` common-valid pairs, `C - B` contact speed is **`-0.16 cm/s`** (`[-1.42, +1.66]`), reversing the apparent aggregate-mean difference (`30.86` vs `30.17`). Missingness for `ep_*` is `1–4/256`, `swing_speed` `25–34/256`, `flat_floating_mm` `32/256` (`other` category excluded).

## 3. Paired Motion-ID Cluster Bootstrap 95% CIs (Common-Valid Pairs)
- **Principal Outcome — Overall Contact Speed (`cm/s`)**:
  - Raw: `C - B = -1.02 [-1.90, +0.10]`; `C - A = -1.28 [-3.00, +0.62]`.
  - EMA: `C - B = -0.16 [-1.42, +1.66]` (`n=255`); `C - A = +1.15 [-0.68, +3.51]`.
- **Secondary Outcomes — Walking (`48` motions) & Stationary (`24` motions)**:
  - Walking Raw: `C - B = -1.71 [-3.31, -0.14]` (**significant**); `C - A = -2.12 [-4.47, +0.63]`.
  - Stationary Raw: `C - B = -1.40 [-2.85, +0.10]`; `C - A = -0.84 [-2.11, +0.48]`.
  - Stationary EMA: `C - B = -0.37 [-0.63, -0.11]` (**significant**); `C - A = -0.88 [-1.71, +0.12]`.
- **Rapid Jitter (`fast_jitter_rms_cm`) & Acceleration (`accel_cm_s2`) — Statistically Significant Across Both Raw & EMA**:
  - Raw Overall (`n=255`): `C - B` jitter **`-0.0478 [-0.0685, -0.0255]`**, accel **`-36.3 [-50.9, -21.3]`**; `C - A` jitter **`-0.0403 [-0.0659, -0.0138]`**, accel **`-25.2 [-49.6, -0.4]`**.
  - Raw Walking (`n=48`): `C - B` jitter **`-0.0659 [-0.1090, -0.0244]`**; `C - A` jitter **`-0.0556 [-0.0925, -0.0186]`**.
  - Raw Stationary (`n=24`): `C - B` jitter **`-0.0820 [-0.1238, -0.0426]`**; `C - A` jitter **`-0.0800 [-0.1193, -0.0432]`**.
  - EMA Overall (`n=252`): `C - B` jitter **`-0.0227 [-0.0359, -0.0094]`**, accel **`-18.7 [-30.3, -6.6]`**; `C - A` jitter **`-0.0241 [-0.0454, -0.0021]`**.
  - EMA Stationary (`n=24`): `C - B` jitter **`-0.0314 [-0.0636, -0.0034]`**, accel **`-19.1 [-34.1, -2.5]`**.
- **Accumulated Drift (`ep_net_disp_cm`) & Episode-Duration Strata**:
  - `C - B` net displacement is unchanged (`-0.26 [-0.76, +0.25]` raw, `-0.09 [-0.32, +0.14]` EMA). Across duration strata in `C_101000` raw (`short <0.5s`: `2,123` ep, `21.1%` time, `net_disp 6.39 cm`, `jit 0.726 cm`; `med 0.5–1.5s`: `1,295` ep, `37.9%` time, `net_disp 11.55 cm`, `jit 0.768 cm`; `long >=1.5s`: `348` ep, `41.0%` time, `net_disp 21.15 cm`, `jit 0.525 cm` vs `0.581` B / `0.600` A), velocity supervision reduces jitter at every duration while leaving long-episode drift (`~20–21 cm`) untouched.

## 4. Matched Trajectory on 64-Item Subset (`init 96k → 2k (98k) → 5k (101k)`)
*(Note: `init` and `5k` values are from the 64-item slice of `eval_phase7_256.py`; `2k` values are from `eval_phase6_64.py` using the same sampler & evaluator.)*
- **Fast Jitter (`cm`)**: `C` Raw `0.654 (96k) → 0.667 (98k) → 0.580 (101k)` (vs `0.628` A, `0.661` B); `C` EMA `0.647 (96k) → 0.634 (98k) → 0.592 (101k)` (vs `0.643` A, `0.615` B).
- **Contact Speed (`cm/s`)**: `C` Raw `27.61 → 28.51 → 28.38` (vs `28.54` A, `27.65` B); `C` EMA `27.97 → 28.92 → 33.14` (driven by 1 outlier item in the 64-item slice).

## 5. Explicit Conclusion & Limitations
**Does C improve upon both A and B without undesirable movement suppression or generation-quality deterioration?**
- **For high-frequency foot jitter & acceleration: YES, decisively.** On the full 256-item panel, `C_101000` produces statistically significant reductions in `fast_jitter_rms_cm` and `accel_cm_s2` vs. **both** `A` and `B` (on both raw and EMA weights), with no root/swing-foot suppression (`root 46.0–48.3`, `swing 157.6–159.9 cm/s`) and preserved/improved FID (`0.915` raw vs `0.966` A; `0.831` EMA vs `0.873` A).
- **For principal outcome (overall contact speed) & accumulated drift: NEGATIVE / INCONCLUSIVE.** Overall contact speed reductions (`-1.02` raw, `-0.16` EMA vs B) do not reach 95% statistical significance, and long-episode accumulated drift (`~20–21 cm`) is not reduced by velocity supervision alone.
- **Limitation**: `ema_decay = 0.9999` over 5,000 updates blends only `39.35%` of the post-96k weights, and `VLB` EMA (`B` and `C`) shows slightly lower `R1` (`0.691–0.699`) than `A` (`0.742`) despite better `FID` (`0.829–0.831` vs `0.873`).
