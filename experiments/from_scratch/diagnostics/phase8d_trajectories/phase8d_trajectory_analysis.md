# Phase 8D (Corrected): Sticking-Only & Sliding Trajectory Analysis

## 1. Correction Scope & Definitions

The initial Phase 8D script grouped sticking and sliding states together (`PAD: 1–4`, `TOE_TIP: 5–6`). Because training applies physical supervision exclusively to **sticking** episodes (`PAD: 1, 3`; `TOE_TIP: 5`), we re-evaluated the saved Phase 7 256-item development-panel arrays using **coherent B6 joint `(state, level)` trajectories** (`infer_coherent_b6_supervision` logic via `ffbs_sample_chain`, splitting whenever state leaves the target set, landmark changes, or support level changes, with episode length $\ge 2$ frames):

- **Sticking (primary)**: `PAD` states `{1, 3}`, `TOE_TIP` state `{5}`
- **Sliding (separate category)**: `PAD` states `{2, 4}`, `TOE_TIP` state `{6}`
- **All-contact (preserved)**: original marginal `probs >= 0.5` (`PAD: 1–4`, `TOE_TIP: 5–6`) preserved in [`phase8d_summary.json`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/phase8d_summary.json)
- **Paired `Recorded` vs. `AE D(E(X))`**: evaluated using **identical** `Recorded` coherent `(state_path, level_path)` episodes and **identical** `Recorded` sampled geometry `geom` via `support_point_positions_torch`.

### Temporal Decomposition & Event Definitions (20 Hz)

- **Moving-average decomposition (`smooth_linear_extrap`)**: For each sticking/sliding episode of length $N$, low-frequency drift $q_{\text{slow}}$ is extracted using a **centered moving average** with linear boundary extrapolation (`win = 5` frames $= 0.25\text{ s}$ at $20\text{ Hz}$, cutoff $\approx 4\text{ Hz}$ for $N \ge 5$; `win = 3` for $N \in \{3, 4\}$; `win = 1` for $N = 2$). High-frequency jitter `fast_jitter_rms_cm` is the RMS Euclidean norm of the residual $q_{\text{fast}} = p - q_{\text{slow}}$.
- **Speed-threshold sudden events (`SUDDEN_STEP_CM = 1.25`)**: `sudden_event_frac` is the fraction of frame-to-frame horizontal displacements $\|p_t - p_{t-1}\|_2$ within an episode exceeding $1.25\text{ cm/frame}$ ($25\text{ cm/s}$ at $20\text{ Hz}$); `sudden_event_mag_cm` is the mean step magnitude over those threshold-exceeding transitions ($0$ if none).

Script: [`run_phase8d_trajectory_analysis.py`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_phase8d_trajectory_analysis.py)  
Machine-readable summary: [`phase8d_summary.json`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/phase8d_summary.json)

---

## 2. Representative Plots (With Each Model's Own Inferred Contact States)

Four items were selected systematically at the 25th and 75th percentiles of frame length within `walking` and `stationary`. Each figure now includes a bottom contact-state strip showing **each model's own coherent B6 sticking (green), sliding (orange), and airborne (white) intervals**:

- `walking` (25th pct): [`traj_walking_161.png`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/traj_walking_161.png) (`M002998`, 104 frames / 5.20s)
- `walking` (75th pct): [`traj_walking_49.png`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/traj_walking_49.png) (`011641`, 196 frames / 9.80s)
- `stationary` (25th pct): [`traj_stationary_185.png`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/traj_stationary_185.png) (`010016`, 88 frames / 4.40s)
- `stationary` (75th pct): [`traj_stationary_160.png`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/traj_stationary_160.png) (`000489`, 196 frames / 9.80s)

In `traj_stationary_160.png`, `Recorded` and `AE` remain in green sticking for ~98% of the 9.8s clip, whereas `A_101k_ema`, `B_101k_ema`, and `C_101k_ema` fragment into brief sticking islands separated by long orange sliding intervals.

---

## 3. Quantitative Results (256-Item Dev Panel)

### 3.1 Sticking-Only Overall (`PAD: 1,3`, `TOE_TIP: 5`)

| Source | Episodes | Cov (all / $\ge 2$) | Dur (s) | Net Disp (cm) | Path (cm) | Max Exc (cm) | Dir Cons | Step Cos | Fast Jitter (cm) | Sudden Frac | Root Net (cm) | Local Net (cm) | Interaction ($\text{cm}^2$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Recorded` | 3508 | 0.600 / 0.590 | 0.617 | 0.53 | 1.15 | 0.59 | 0.643 | 0.353 | 0.056 | 0.002 | 11.03 | 10.99 | -533.2 |
| `AE_reconstructed` | 3508 | 0.600 / 0.590 | 0.617 | 0.67 | 1.53 | 0.75 | 0.595 | 0.204 | 0.082 | 0.005 | 11.06 | 11.02 | -534.3 |
| `A_101k_raw` | 2283 | 0.153 / 0.126 | 0.203 | 0.36 | 0.59 | 0.39 | 0.796 | 0.119 | 0.043 | 0.002 | 2.48 | 2.52 | -42.2 |
| `A_101k_ema` | 2323 | 0.156 / 0.131 | 0.207 | 0.37 | 0.60 | 0.40 | 0.811 | 0.144 | 0.041 | 0.002 | 2.44 | 2.47 | -39.6 |
| `B_101k_raw` | 2215 | 0.166 / 0.140 | 0.232 | 0.41 | 0.68 | 0.43 | 0.804 | 0.137 | 0.041 | 0.004 | 2.71 | 2.73 | -46.1 |
| `B_101k_ema` | 2257 | 0.153 / 0.126 | 0.206 | 0.36 | 0.60 | 0.39 | 0.807 | 0.121 | 0.041 | 0.002 | 2.41 | 2.44 | -38.0 |
| `C_101k_raw` | 2372 | 0.183 / 0.157 | 0.243 | 0.41 | 0.72 | 0.44 | 0.794 | 0.155 | 0.044 | 0.002 | 2.77 | 2.80 | -50.8 |
| `C_101k_ema` | 2296 | 0.159 / 0.134 | 0.214 | 0.37 | 0.62 | 0.40 | 0.798 | 0.126 | 0.044 | 0.001 | 2.48 | 2.51 | -42.5 |

### 3.2 Sticking-Only by Activity & Duration

| Stratum | Source | Episodes | Dur (s) | Net Disp (cm) | Path (cm) | Max Exc (cm) | Dir Cons | Step Cos | Fast Jitter (cm) | Sudden Frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `walking` | `Recorded` | 677 | 0.585 | 0.60 | 1.17 | 0.67 | 0.619 | 0.479 | 0.057 | 0.002 |
| `walking` | `AE_reconstructed` | 677 | 0.585 | 0.70 | 1.49 | 0.78 | 0.566 | 0.324 | 0.079 | 0.002 |
| `walking` | `A_101k_ema` | 511 | 0.214 | 0.40 | 0.64 | 0.42 | 0.792 | 0.169 | 0.047 | 0.002 |
| `walking` | `B_101k_ema` | 487 | 0.220 | 0.40 | 0.65 | 0.43 | 0.781 | 0.151 | 0.045 | 0.002 |
| `walking` | `C_101k_ema` | 509 | 0.225 | 0.42 | 0.67 | 0.44 | 0.788 | 0.155 | 0.048 | 0.001 |
| `stationary` | `Recorded` | 205 | 1.522 | 0.53 | 1.85 | 0.69 | 0.526 | 0.317 | 0.056 | 0.005 |
| `stationary` | `AE_reconstructed` | 205 | 1.522 | 0.83 | 2.51 | 0.97 | 0.505 | 0.176 | 0.076 | 0.005 |
| `stationary` | `A_101k_ema` | 417 | 0.271 | 0.46 | 0.85 | 0.50 | 0.723 | 0.173 | 0.058 | 0.000 |
| `stationary` | `B_101k_ema` | 442 | 0.283 | 0.50 | 0.90 | 0.54 | 0.736 | 0.196 | 0.057 | 0.002 |
| `stationary` | `C_101k_ema` | 449 | 0.291 | 0.50 | 0.93 | 0.54 | 0.737 | 0.204 | 0.058 | 0.002 |
| `< 0.5s` | `Recorded` | 2272 | 0.214 | 0.39 | 0.57 | 0.41 | 0.760 | 0.253 | 0.050 | 0.003 |
| `< 0.5s` | `AE_reconstructed` | 2272 | 0.214 | 0.48 | 0.78 | 0.52 | 0.708 | 0.121 | 0.076 | 0.007 |
| `< 0.5s` | `A_101k_ema` | 2151 | 0.160 | 0.30 | 0.43 | 0.32 | 0.840 | 0.118 | 0.036 | 0.002 |
| `< 0.5s` | `B_101k_ema` | 2103 | 0.156 | 0.29 | 0.41 | 0.31 | 0.834 | 0.094 | 0.036 | 0.002 |
| `< 0.5s` | `C_101k_ema` | 2131 | 0.161 | 0.30 | 0.42 | 0.31 | 0.825 | 0.100 | 0.039 | 0.001 |
| `0.5 - 1.5s` | `Recorded` | 976 | 0.785 | 0.78 | 1.73 | 0.89 | 0.475 | 0.536 | 0.072 | 0.000 |
| `0.5 - 1.5s` | `AE_reconstructed` | 976 | 0.785 | 0.87 | 2.22 | 1.00 | 0.411 | 0.346 | 0.101 | 0.000 |
| `0.5 - 1.5s` | `A_101k_ema` | 160 | 0.726 | 1.13 | 2.57 | 1.28 | 0.448 | 0.467 | 0.109 | 0.000 |
| `0.5 - 1.5s` | `B_101k_ema` | 138 | 0.763 | 1.21 | 2.71 | 1.35 | 0.453 | 0.469 | 0.108 | 0.000 |
| `0.5 - 1.5s` | `C_101k_ema` | 149 | 0.772 | 1.22 | 2.70 | 1.35 | 0.457 | 0.463 | 0.106 | 0.000 |
| `>= 1.5s` | `Recorded` | 260 | 3.505 | 0.75 | 4.00 | 1.06 | 0.257 | 0.546 | 0.042 | 0.000 |
| `>= 1.5s` | `AE_reconstructed` | 260 | 3.505 | 1.56 | 5.55 | 1.81 | 0.308 | 0.400 | 0.063 | 0.000 |
| `>= 1.5s` | `A_101k_ema` | 12 | 1.825 | 1.95 | 6.35 | 2.35 | 0.308 | 0.516 | 0.107 | 0.000 |
| `>= 1.5s` | `B_101k_ema` | 16 | 1.869 | 2.44 | 6.58 | 2.64 | 0.390 | 0.559 | 0.100 | 0.000 |
| `>= 1.5s` | `C_101k_raw` | 29 | 2.690 | 2.57 | 8.33 | 3.03 | 0.323 | 0.569 | 0.088 | 0.000 |
| `>= 1.5s` | `C_101k_ema` | 16 | 2.059 | 2.44 | 7.35 | 2.70 | 0.341 | 0.563 | 0.100 | 0.000 |

### 3.3 Sliding-Only Overall (`PAD: 2,4`, `TOE_TIP: 6`)

| Source | Episodes | Cov (all) | Dur (s) | Net Disp (cm) | Path (cm) | Fast Jitter (cm) | Sudden Frac |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Recorded` | 3621 | 0.217 | 0.200 | 5.42 | 6.33 | 0.396 | 0.460 |
| `AE_reconstructed` | 3621 | 0.217 | 0.200 | 5.44 | 6.37 | 0.400 | 0.463 |
| `A_101k_raw` | 5770 | 0.580 | 0.360 | 6.67 | 9.97 | 0.544 | 0.466 |
| `A_101k_ema` | 5682 | 0.576 | 0.363 | 6.90 | 10.08 | 0.546 | 0.460 |
| `B_101k_raw` | 5688 | 0.566 | 0.356 | 6.93 | 10.05 | 0.555 | 0.476 |
| `B_101k_ema` | 5800 | 0.574 | 0.354 | 6.58 | 9.80 | 0.553 | 0.462 |
| `C_101k_raw` | 5625 | 0.554 | 0.352 | 6.67 | 9.57 | 0.521 | 0.443 |
| `C_101k_ema` | 5716 | 0.566 | 0.355 | 6.51 | 9.60 | 0.532 | 0.455 |

### 3.4 Paired Motion-Level Bootstrap 95% CIs (Sticking-Only)

| Comparison | Subset ($n$) | $\Delta$ Net Disp (cm) | $\Delta$ Path (cm) | $\Delta$ Max Exc (cm) | $\Delta$ Fast Jitter (cm) | $\Delta$ Sudden Frac |
|---|---|---:|---:|---:|---:|---:|
| `C_ema - A_ema` | Overall (`222`) | `-0.003 [-0.035, +0.025]` | `+0.013 [-0.033, +0.055]` | `-0.002 [-0.034, +0.026]` | `+0.003 [-0.000, +0.006]` | `-0.002 [-0.005, +0.001]` |
| `C_ema - B_ema` | Overall (`224`) | `+0.008 [-0.013, +0.025]` | `+0.023 [-0.004, +0.046]` | `+0.009 [-0.012, +0.025]` | `+0.002 [-0.000, +0.005]` | `-0.001 [-0.004, +0.000]` |
| `C_raw - A_raw` | Overall (`230`) | `+0.015 [-0.031, +0.068]` | `+0.057 [-0.025, +0.163]` | `+0.022 [-0.026, +0.083]` | `+0.002 [-0.001, +0.005]` | `-0.000 [-0.005, +0.004]` |
| `C_raw - B_raw` | Overall (`229`) | `+0.008 [-0.043, +0.062]` | `+0.040 [-0.032, +0.113]` | `+0.015 [-0.036, +0.070]` | `+0.005 [+0.002, +0.008]` | `-0.004 [-0.015, +0.005]` |

---

## 4. Explicit Answers

1. **Does excessive drift persist specifically during sticking?**
   - **Yes, once stratified by episode duration — and the dominant failure is sticking-state fragmentation into sliding.** Unstratified sticking means look small in `A/B/C` (`0.36–0.41 cm` net vs. `0.53 cm` in `Recorded`) only because generated sticking episodes are 3× shorter (`0.20–0.24 s` vs. `0.62 s`) and 3.5× rarer (`15.3–18.3%` coverage vs. `60.0%` in `Recorded`), while `55.4–58.0%` of generated foot-frames are classified by B6 as **sliding** (`21.7%` in `Recorded`). Within duration-matched sticking episodes, `A/B/C` exhibit **~50–60% larger net displacement (`1.13–1.25 cm` vs. `0.78 cm`) in `0.5–1.5 s` episodes**, and **2.6–4.0× larger net displacement (`1.95–3.03 cm` vs. `0.75 cm`) and ~2.2× larger fast jitter (`0.088–0.107 cm` vs. `0.042 cm`) in $\ge 1.5\text{ s}$ episodes**.

2. **Does existing velocity supervision (`C`) reduce sticking-foot jitter or drift?**
   - **Not significantly within sticking-only episodes.** Paired motion-level bootstrap 95% CIs for `C_ema - A_ema` and `C_ema - B_ema` straddle zero across net displacement, path, max excursion, and fast jitter. Instead, `C` shows a modest shift in **contact-state occupancy** (`C_101k_raw` sticking coverage `0.183` vs. `0.153` in `A_raw` and `0.166` in `B_raw`) and slightly lower sliding-state path/jitter (`9.57–9.60 cm` vs. `9.80–10.08 cm`), explaining why aggregate all-contact metrics showed a small improvement that disappears when conditioning strictly on sticking.

3. **Does duration-conditioned velocity remain justified as the next intervention?**
   - **Yes, with an important mechanistic caveat.** Within $\ge 0.5\text{ s}$ (and especially $\ge 1.5\text{ s}$) sticking episodes, generated motions exhibit 2–4× higher drift and ~2.2× higher jitter than `Recorded`, and Phase 8C showed pooled $\sigma^2$ over-tolerates per-step error in these longer clean-reference sticking episodes (`60%` of `Recorded` frames). Conditioning $\sigma^2(n_k)$ on episode duration targets those exact long stance segments so the generator learns to hold stationary contact rather than drifting into B6 sliding states. Because single-step velocity residuals do not directly penalize positive multi-step correlation (`step_cos = 0.52–0.57` in $\ge 1.5\text{ s}$ sticking), the Phase 9 pilot should monitor sticking coverage/duration alongside duration-stratified sticking and sliding metrics.
