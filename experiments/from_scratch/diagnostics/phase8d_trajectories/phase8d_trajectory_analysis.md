# Phase 8D: Actual Foot Trajectory Analysis

## 1. Scope & Setup

Before proceeding to Phase 9, we analyzed the actual world-space horizontal sticking-foot trajectories on the **256-item development panel** across:

- **Recorded** human motion (clean ground truth)
- **AE `D(E(X))`** (frozen autoencoder reconstruction evaluated on the identical Recorded B6 sticking episodes)
- **Arm A** (`A_101k_raw`, `A_101k_ema`): Native direct-$z_0$ MSE (101k updates)
- **Arm B** (`B_101k_raw`, `B_101k_ema`): DDPM VLB only (101k updates)
- **Arm C** (`C_101k_raw`, `C_101k_ema`): DDPM VLB + endpoint velocity likelihood (101k updates)

All generated motions reuse the saved Phase 7 256-item `.npz` arrays without re-training or re-sampling. Support trajectories (`PAD` during flat/forefoot sticking, `TOE_TIP` during toe-tip sticking) are decomposed into:

- **Low-frequency drift** ($\le 4\text{ Hz}$ Gaussian-smoothed trajectory) vs. **high-frequency jitter** ($> 4\text{ Hz}$ residual RMS)
- **Sudden displacement events** (per-frame horizontal step $> 1.25\text{ cm/frame} = 25\text{ cm/s}$)
- **Directional consistency** (`net_disp / path_length`) and **consecutive-step cosine** (`step_cos`)
- **Root vs. local-foot origin**: $\mathbf{p}_{\text{net}} = \mathbf{r}_{\text{net}} + \mathbf{l}_{\text{net}}$, with interaction $2\langle \mathbf{r}_{\text{net}}, \mathbf{l}_{\text{net}}\rangle$

Script: [`run_phase8d_trajectory_analysis.py`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_phase8d_trajectory_analysis.py)  
Machine-readable summary: [`phase8d_summary.json`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/phase8d_summary.json)

---

## 2. Systematic Representative Visualizations

Four items were selected systematically at the **25th and 75th percentiles of frame length** within `walking` and `stationary`:

| Category | Panel Index | Motion ID | Frames (s) | Caption | Plot |
|---|---:|---|---:|---|---|
| `walking` (25th pct) | 161 | `M002998` | 104 (5.20s) | "a person changing their walking path to the left." | [`traj_walking_161.png`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/traj_walking_161.png) |
| `walking` (75th pct) | 49 | `011641` | 196 (9.80s) | "a man walks forward, turns and look towards his right, and then turns around and walks back." | [`traj_walking_49.png`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/traj_walking_49.png) |
| `stationary` (25th pct) | 185 | `010016` | 88 (4.40s) | "a person who is standing with his hands down by his sides raises his left hand and scrubs his stomach." | [`traj_stationary_185.png`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/traj_stationary_185.png) |
| `stationary` (75th pct) | 160 | `000489` | 196 (9.80s) | "a person stands still, then waves, then stands still" | [`traj_stationary_160.png`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8d_trajectories/traj_stationary_160.png) |

In `traj_stationary_160.png` (9.8s stationary waving), `Recorded` and `AE D(E(X))` keep the right PAD within ~2–3 cm throughout (with one ~2.5 cm weight-shift near $t=6.5\text{ s}$), achieving cancellation between ~10–12 cm root and local-foot displacements. By contrast, `A_101k_ema` drifts ~15 cm in X and wanders -9 to +4 cm in Z, while `B_101k_ema` and `C_101k_ema` wander ~8–9 cm in X and Z with persistent low-frequency oscillation (`<= 4 Hz` speed 5–15 cm/s) and elevated high-frequency jitter (`> 4 Hz` norm 0.1–0.5 cm vs. <0.1 cm in Recorded).

---

## 3. Quantitative Characterization (256-Item Dev Panel)

### 3.1 Overall Sticking Episodes

| Source | Episodes | Dur (s) | Net Disp (cm) | Path (cm) | Max Exc (cm) | Dir Cons | Step Cos | Fast Jitter RMS (cm) | Sudden Frac (>1.25 cm/fr) | Sudden Mag (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Recorded` | 3641 | 0.820 | 5.43 | 8.51 | 5.81 | 0.641 | 0.446 | 0.471 | 0.219 | 1.85 |
| `AE_reconstructed` | 3641 | 0.820 | 5.52 | 8.94 | 5.91 | 0.613 | 0.346 | 0.491 | 0.227 | 1.88 |
| `A_101k_raw` | 3761 | 0.711 | 9.45 | 17.62 | 10.32 | 0.640 | 0.517 | 0.743 | 0.509 | 2.32 |
| `A_101k_ema` | 3675 | 0.728 | 9.91 | 18.05 | 10.74 | 0.646 | 0.516 | 0.750 | 0.512 | 2.37 |
| `B_101k_raw` | 3803 | 0.703 | 9.95 | 17.46 | 10.74 | 0.650 | 0.506 | 0.764 | 0.515 | 2.39 |
| `B_101k_ema` | 3809 | 0.696 | 9.29 | 17.16 | 10.12 | 0.646 | 0.497 | 0.746 | 0.515 | 2.34 |
| `C_101k_raw` | 3766 | 0.715 | 9.53 | 16.70 | 10.31 | 0.652 | 0.517 | 0.722 | 0.488 | 2.30 |
| `C_101k_ema` | 3780 | 0.701 | 9.25 | 16.79 | 10.03 | 0.655 | 0.506 | 0.726 | 0.510 | 2.32 |

### 3.2 Activity Stratification (`walking` vs. `stationary`)

| Activity | Source | Episodes | Dur (s) | Net Disp (cm) | Path (cm) | Max Exc (cm) | Dir Cons | Step Cos | Fast Jitter (cm) | Sudden Frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `walking` | `Recorded` | 808 | 0.675 | 6.29 | 8.13 | 6.51 | 0.701 | 0.532 | 0.473 | 0.225 |
| `walking` | `AE_reconstructed` | 808 | 0.675 | 6.33 | 8.41 | 6.57 | 0.668 | 0.436 | 0.481 | 0.227 |
| `walking` | `A_101k_ema` | 866 | 0.578 | 9.32 | 13.50 | 9.87 | 0.691 | 0.583 | 0.633 | 0.400 |
| `walking` | `B_101k_ema` | 899 | 0.536 | 8.04 | 11.68 | 8.55 | 0.689 | 0.560 | 0.609 | 0.389 |
| `walking` | `C_101k_raw` | 838 | 0.599 | 8.27 | 11.74 | 8.73 | 0.695 | 0.609 | 0.560 | 0.333 |
| `walking` | `C_101k_ema` | 895 | 0.544 | 8.02 | 11.63 | 8.51 | 0.697 | 0.571 | 0.604 | 0.379 |
| `stationary` | `Recorded` | 119 | 2.876 | 3.90 | 9.13 | 4.53 | 0.474 | 0.515 | 0.247 | 0.071 |
| `stationary` | `AE_reconstructed` | 119 | 2.876 | 4.36 | 10.17 | 4.94 | 0.467 | 0.377 | 0.260 | 0.072 |
| `stationary` | `A_101k_ema` | 156 | 2.108 | 12.18 | 30.51 | 13.51 | 0.544 | 0.541 | 0.575 | 0.308 |
| `stationary` | `B_101k_ema` | 147 | 2.241 | 11.61 | 30.64 | 13.19 | 0.515 | 0.565 | 0.578 | 0.316 |
| `stationary` | `C_101k_raw` | 176 | 1.852 | 11.94 | 24.51 | 12.84 | 0.604 | 0.584 | 0.583 | 0.330 |
| `stationary` | `C_101k_ema` | 150 | 2.196 | 11.30 | 29.47 | 12.85 | 0.499 | 0.571 | 0.578 | 0.306 |

### 3.3 Episode Duration Stratification

| Duration Bin | Source | Episodes | Dur (s) | Net Disp (cm) | Path (cm) | Max Exc (cm) | Dir Cons | Step Cos | Fast Jitter (cm) | Sudden Frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `< 0.5s` | `Recorded` | 1946 | 0.247 | 3.32 | 4.36 | 3.47 | 0.739 | 0.351 | 0.470 | 0.307 |
| `< 0.5s` | `A_101k_ema` | 2084 | 0.265 | 6.37 | 8.68 | 6.70 | 0.746 | 0.453 | 0.726 | 0.603 |
| `< 0.5s` | `B_101k_ema` | 2216 | 0.259 | 6.22 | 8.49 | 6.52 | 0.750 | 0.433 | 0.722 | 0.608 |
| `< 0.5s` | `C_101k_ema` | 2195 | 0.258 | 6.29 | 8.43 | 6.56 | 0.762 | 0.444 | 0.711 | 0.606 |
| `0.5 - 1.5s` | `Recorded` | 1222 | 0.813 | 6.76 | 10.18 | 7.22 | 0.571 | 0.566 | 0.508 | 0.132 |
| `0.5 - 1.5s` | `A_101k_ema` | 1230 | 0.806 | 12.85 | 23.17 | 13.99 | 0.555 | 0.597 | 0.842 | 0.436 |
| `0.5 - 1.5s` | `B_101k_ema` | 1253 | 0.790 | 11.91 | 22.11 | 13.10 | 0.537 | 0.580 | 0.833 | 0.423 |
| `0.5 - 1.5s` | `C_101k_ema` | 1247 | 0.795 | 11.64 | 21.35 | 12.77 | 0.541 | 0.587 | 0.800 | 0.412 |
| `>= 1.5s` | `Recorded` | 473 | 3.198 | 10.66 | 21.26 | 11.76 | 0.417 | 0.531 | 0.380 | 0.082 |
| `>= 1.5s` | `A_101k_ema` | 361 | 3.136 | 20.29 | 54.66 | 23.02 | 0.376 | 0.612 | 0.576 | 0.248 |
| `>= 1.5s` | `B_101k_ema` | 340 | 3.204 | 19.61 | 55.40 | 22.55 | 0.373 | 0.602 | 0.584 | 0.250 |
| `>= 1.5s` | `C_101k_raw` | 348 | 3.174 | 21.15 | 51.50 | 23.81 | 0.409 | 0.625 | 0.525 | 0.239 |
| `>= 1.5s` | `C_101k_ema` | 338 | 3.232 | 19.72 | 54.33 | 22.47 | 0.380 | 0.614 | 0.554 | 0.245 |

### 3.4 Root vs. Local-Foot Decomposition

| Subset | Source | Root Net (cm) | Local Net (cm) | Root Path (cm) | Local Path (cm) | Interaction $2\langle \mathbf{r}, \mathbf{l}\rangle$ ($\text{cm}^2$) | World Net (cm) |
|---|---|---:|---:|---:|---:|---:|---:|
| Overall | `Recorded` | 18.55 | 17.52 | 23.31 | 25.46 | -1165.1 | 5.43 |
| Overall | `AE_reconstructed` | 18.59 | 17.54 | 23.34 | 25.58 | -1166.8 | 5.52 |
| Overall | `A_101k_ema` | 19.38 | 18.50 | 23.54 | 28.78 | -1091.9 | 9.91 |
| Overall | `B_101k_ema` | 18.94 | 18.28 | 22.76 | 27.89 | -1094.0 | 9.29 |
| Overall | `C_101k_ema` | 19.10 | 18.44 | 22.92 | 27.74 | -1127.5 | 9.25 |
| `stationary` | `Recorded` | 13.71 | 13.65 | 27.75 | 29.39 | -672.9 | 3.90 |
| `stationary` | `A_101k_ema` | 16.71 | 16.20 | 25.46 | 38.40 | -796.2 | 12.18 |
| `stationary` | `B_101k_ema` | 17.67 | 15.45 | 25.29 | 37.99 | -806.1 | 11.61 |
| `stationary` | `C_101k_ema` | 17.41 | 15.71 | 25.50 | 37.60 | -829.0 | 11.30 |
| `>= 1.5s` | `Recorded` | 20.34 | 16.65 | 45.14 | 51.59 | -980.0 | 10.66 |
| `>= 1.5s` | `C_101k_ema` | 24.96 | 18.78 | 47.28 | 67.12 | -990.3 | 19.72 |

---

## 4. Explicit Answers

1. **Is the remaining displacement predominantly gradual sliding, irregular wandering, or intermittent large movements?**
   - It is predominantly **correlated, meandering drift/sliding superimposed with frequent sudden frame-level slips (`>1.25 cm/frame`)**, rather than isolated rare spikes or pure zero-mean jitter.
   - Across all generated models (`A/B/C`), consecutive-step cosine (`step_cos`) is `0.50–0.62` (higher than `Recorded`'s `0.45`), showing that frame-to-frame errors are positively correlated rather than zero-mean oscillation.
   - In **short episodes (`<0.5s`)**, `dir_consistency` is `0.75–0.76` and `sudden_event_frac` is `0.60` (2x `Recorded`'s `0.31`), indicating rapid directional skating during brief stance phases.
   - In **long episodes (`>=1.5s`, ~3.1–3.2s)** and **stationary motions**, `dir_consistency` drops to `0.37–0.41` (`path` 54–55 cm vs. `net_disp` ~20 cm, ~2.7x ratio) while `step_cos` rises to `0.60–0.62`, diagnostic of **correlated random-walk wandering** accompanied by ~25–31% sudden-event frames and ~0.55–0.58 cm high-frequency jitter (vs. 0.25–0.38 cm in `Recorded`).

2. **Has velocity supervision changed the nature of these errors, or merely their magnitude?**
   - **Merely a modest magnitude reduction** (~4–8% reduction in path length, fast jitter, and sudden events relative to `A_101k_ema`, and ~0–2% relative to `B_101k_ema`), **without altering the structural error regime**. `dir_consistency` (`0.640–0.655`), `step_cos` (`0.497–0.517`), `sudden_event_frac` (`0.488–0.515`), and the long-episode path-to-net ratio (~2.7x) are virtually unchanged across `A`, `B`, and `C`.

3. **How much of the displacement originates from root movement vs. local foot movement and their interaction?**
   - World-space foot stability in `Recorded` motion relies on **>95% anti-phase cancellation** between root translation (`18.55 cm`) and local foot translation (`17.52 cm`) via negative interaction (`-1165.1 cm^2`), leaving only `5.43 cm` world net displacement.
   - In generated motions (`A/B/C`), **both components contribute and fail to cancel cleanly**: in `stationary` episodes, `root_net` increases from `13.71 cm` (`Recorded`) to `16.71–17.67 cm`, `local_net` increases from `13.65 cm` to `15.45–16.20 cm`, and `local_path` swells from `29.39 cm` to `37.60–38.40 cm` (+28%), while the negative interaction (`-796` to `-829 cm^2`) fails to offset the larger squared norms (`net_disp` jumps 3x from `3.90` to `11.30–12.18 cm`). In `>=1.5s` episodes, `root_net` rises from `20.34 cm` (`Recorded`) to `24.96 cm` (`C_101k_ema`) with virtually identical interaction (`-990.3` vs `-980.0 cm^2`), leaving `19.72 cm` world displacement.

4. **Does the evidence support duration-conditioned velocity supervision as the next intervention?**
   - **Yes, with an important mechanistic caveat.**
   - *Supporting evidence*: Short episodes (`<0.5s`) already exhibit high per-frame variance (`sudden_event_frac ~0.60`), so pooled velocity calibration (`sigma^2`) over-tolerates per-step motion in long episodes (`>=1.5s`) and stationary segments (`sudden_event_frac` 0.25–0.31, `fast_jitter` 0.55–0.58 cm vs. 0.25–0.38 cm in `Recorded`). Conditioning `sigma^2(n_k)` on episode duration tightens per-step supervision specifically on medium/long episodes where path (`54 cm`) and excursion (`22.5 cm`) diverge most from `Recorded` (`21 cm`, `11.8 cm`).
   - *Caveat*: Because single-step velocity residuals penalize `||p_t - p_{t-1}||^2` without directly penalizing positive multi-step correlation (`step_cos ~ 0.61`) or root–local mis-cancellation, duration-conditioned velocity supervision is expected to reduce local/fast step errors in long episodes but may only partially curb multi-second correlated wandering. Running the controlled Phase 9 duration-conditioned velocity pilot is therefore justified as the next clean step, with `net_disp`, `max_excursion`, and `step_cos` in `>=1.5s` episodes as key diagnostic readouts.
