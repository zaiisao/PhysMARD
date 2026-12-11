# PhysMARD — Phase 9: Sustained Sticking Pilot

## 1. Final Preflight (Disjoint Source-Motion Calibration & Gradients)

### 1.1 Source-Motion Grouping & RMS Aggregation Fixes
- **Canonical source-motion grouping**: `true_source_id(name) = name.split('_')[-1].lstrip('M')`, yielding **11,163** unique source motions across `Text2MotionDataset` (`24,546` records), ensuring zero overlap across mirrored (`M...`) and caption-derived subclips (`<X>_...`) between the 1,024-motion fit subset (`11,082` sticking episodes) and 512-motion held-out evaluation subset (`5,479` episodes, `191,252` DoF).
- **Corrected RMS displacement aggregation**: Predicted RMS net displacement is computed as $\sqrt{\mathbb{E}[2(n_k - 1)\sigma^2(n_k)]}$ rather than $\mathbb{E}[\sqrt{2(n_k - 1)\sigma^2(n_k)}]$.

### 1.2 Variance Model Comparison (Disjoint 512-Motion Held-Out Set)

| Model | Fitted Parameters | Held-Out NLL (nats) | Nats / DoF | Short `<0.5s` RMS (cm) | Med `0.5–1.5s` RMS (cm) | Long `>=1.5s` RMS (cm) |
|---|---|---:|---:|---:|---:|---:|
| **Observed (Recorded)** | — | — | — | `0.676` | `0.886` | `0.945` |
| **Pooled** ($\sigma^2$) | $\sigma^2_{\text{pooled}} = 9.267240 \times 10^{-7}$ | `-1,072,130.9` | `-5.6059` | `0.253` | `0.526` | `1.251` |
| **Inverse-Duration** ($c / (n-1)$) | $c_{\text{inv}} = 2.199388 \times 10^{-5}$ | `-1,128,050.3` | `-5.8982` | `0.663` | `0.663` | `0.663` |
| **Power-Law** ($e^\alpha (n-1)^\beta$) | $\alpha=-11.6593, \beta=-0.76$ | `-1,134,107.0` | `-5.9299` | `0.473` | `0.572` | `0.694` |

- **Selection**: **Inverse-duration** ($\sigma^2(n_k) = c_{\text{inv}} / (n_k - 1)$) captures ~90% of the power-law NLL improvement over pooled (`-0.2924` vs. `-0.3241` nats/DoF) with only a single scale parameter and is selected for **Arm Q**.

### 1.3 Shared-Graph Gradients from 101k Arm C Checkpoint

| Likelihood | Full Gen Grad | Short `<0.5s` | Med `0.5–1.5s` | Long `>=1.5s` | Root `0:4` Grad |
|---|---:|---:|---:|---:|---:|
| `pooled` | `0.851` | `0.637` | `0.343` | `0.418` | `1.058` |
| `inverse_duration` | `2.228` | `0.080` | `0.215` | `2.178` | `2.953` |
| `power_law` | `1.734` | `0.147` | `0.283` | `1.657` | `2.278` |

Preflight script & output: [`run_phase9_preflight.py`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_phase9_preflight.py), [`phase9_preflight.json`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase9_pilot/phase9_preflight.json).  
Unit tests: [`test_endpoint_objective.py`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/tests/test_endpoint_objective.py) (`ALL 14 VERIFICATION CHECKS PASSED`).

---

## 2. Matched Training (101k $\to$ 103k Updates)

Both arms resumed from `/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar` (`step = 101,000`) on GPU 2 (`NVIDIA RTX A6000`), preserving optimizer, scheduler (`lr = 1.999e-5`), EMA, masks, data order, and diffusion randomness (`endpoint_subset_size = 8`, coherent B6 geometry/paths):

- **Arm P (`pooled`)**: `/disk2/janine/phase9_pilot/arm_P_pooled` (`update101500.tar`, `update103000.tar`), $\sigma^2_{\text{vel}} = 9.267240 \times 10^{-7}$.
- **Arm Q (`inverse_duration`)**: `/disk2/janine/phase9_pilot/arm_Q_inv_dur` (`update101500.tar`, `update103000.tar`), $c_{\text{inv}} = 2.199388 \times 10^{-5}$.
- **Bit-for-bit matched stochasticity**:
  - `sample_stream.sha256`: `de40d7dd30b9d1d99180be2f7a7ff20ff6242edfb921cd2d5d88ef2d65161ccf` (identical in P and Q)
  - `stochastic_stream.sha256`: `4e0386605b3886721116b36da81777adb69eb05ee8e0461f986842001e790c45` (identical in P and Q)
  - Epoch 267 validation loss: `0.00661` (P) vs. `0.00663` (Q).

---

## 3. 256-Item Development Panel Evaluation (103k vs. 101k)

Evaluation script & outputs: [`eval_phase9_256.py`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/eval_phase9_256.py), [`phase9_eval_summary.json`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase9_pilot/phase9_eval_summary.json).

### 3.1 Primary Outcomes, Coverage & Generation Quality

| Model | Sticking Cov | Sustained $\ge 1.5\text{ s}$ | Sliding Cov | Airborne Cov | Mean / p90 Stick Dur (s) | FID | R@1 / R@3 | Match Dist | CLIP |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| `C_101000_raw` | `0.1829` | `0.0213` | `0.5543` | `0.2628` | `0.243 / 0.450` | `0.915` | `0.766 / 0.965` | `3.061` | `0.6458` |
| `P_103000_raw` | `0.1744` | `0.0266` | `0.5250` | `0.3006` | `0.244 / 0.450` | `0.947` | `0.742 / 0.969` | `3.057` | `0.6411` |
| `Q_103000_raw` | `0.1686` | `0.0280` | `0.5184` | `0.3129` | `0.263 / 0.500` | `0.997` | `0.723 / 0.965` | `3.107` | `0.6406` |
| `C_101000_ema` | `0.1589` | `0.0090` | `0.5664` | `0.2746` | `0.214 / 0.400` | `0.831` | `0.699 / 0.965` | `3.109` | `0.6320` |
| `P_103000_ema` | `0.1644` | `0.0118` | `0.5589` | `0.2768` | `0.222 / 0.400` | `0.796` | `0.719 / 0.969` | `3.078` | `0.6436` |
| `Q_103000_ema` | `0.1662` | `0.0121` | `0.5571` | `0.2767` | `0.226 / 0.400` | `0.828` | `0.727 / 0.965` | `3.083` | `0.6399` |

- **B6 posterior sampling robustness (3 seeds on EMA)**: `C_101k_ema` sticking `[0.1589, 0.1599]` / sustained `[0.0085, 0.0092]`; `P_103k_ema` `[0.1635, 0.1644]` / `[0.0118, 0.0138]`; `Q_103k_ema` `[0.1656, 0.1662]` / `[0.0121, 0.0134]`.

### 3.2 Paired Source-Motion-Cluster Bootstrap 95% CIs (All 256 Motions, 194 Clusters)

| Comparison | Subset ($n / \text{cl}$) | $\Delta$ Sticking Cov | $\Delta$ Sustained $\ge 1.5\text{ s}$ | $\Delta$ All-Contact Spd (cm/s) | $\Delta$ Geom 1.5s Exc (cm) | $\Delta$ Root Spd (cm/s) |
|---|---|---:|---:|---:|---:|---:|
| `Q_ema - P_ema` | Overall (`256 / 194`) | `+0.0016 [-0.0005, +0.0037]` | `+0.0005 [-0.0012, +0.0022]` | `+1.12 [+0.18, +2.72]` | `-0.52 [-1.49, +0.18]` | `-0.45 [-1.07, +0.03]` |
| `Q_ema - P_ema` | Stationary (`24 / 23`) | `+0.0038 [-0.0012, +0.0086]` | `+0.0084 [+0.0000, +0.0191]` | `+0.11 [-0.08, +0.35]` | `-0.03 [-0.47, +0.37]` | `-0.10 [-0.36, +0.14]` |
| `Q_raw - P_raw` | Overall (`256 / 194`) | `-0.0067 [-0.0142, +0.0013]` | `-0.0003 [-0.0077, +0.0074]` | `+1.24 [+0.44, +2.04]` | `-0.07 [-2.44, +2.13]` | `+0.34 [-0.89, +1.56]` |
| `Q_ema - C101k_ema` | Overall (`256 / 194`) | `+0.0083 [+0.0037, +0.0129]` | `+0.0047 [-0.0011, +0.0139]` | `-0.93 [-3.30, +1.19]` | `+1.45 [-0.08, +3.32]` | `+1.01 [-0.21, +2.53]` |
| `P_ema - C101k_ema` | Overall (`256 / 194`) | `+0.0067 [+0.0021, +0.0115]` | `+0.0042 [-0.0009, +0.0124]` | `-2.05 [-4.44, -0.35]` | `+1.97 [+0.48, +3.82]` | `+1.46 [+0.30, +2.99]` |

### 3.3 Duration-Stratified Sticking & B6-Free Geometric Stability (EMA)

- **Long sticking episodes ($\ge 1.5\text{ s}$)**: `P_103k_ema` (`19` ep, `2.28 s`): `2.58 cm` net / `7.55 cm` path / `0.096 cm` jitter; `Q_103k_ema` (`18` ep, `2.46 s`): `2.94 cm` net / `8.04 cm` path / `0.093 cm` jitter (no reduction in long-horizon sticking drift).
- **Stationary motions (`n=24`)**: `C_101k_ema` $\to$ `P_103k_ema` $\to$ `Q_103k_ema` show sticking coverage `0.3947 -> 0.4106 -> 0.4144` and sustained $\ge 1.5\text{ s}$ `0.0574 -> 0.0917 -> 0.1001`, while B6-free stationary geometric stability (`geom_min_foot_speed`: `8.17 -> 8.03 -> 7.98 cm/s`; `geom_win15_quieter_ankle_exc`: `15.99 -> 16.39 -> 16.35 cm`) is essentially unchanged.

---

## 4. Conclusion

1. **Does duration conditioning (`Q`) produce more sustained stationary contact than pooled velocity (`P`) without suppressing movement?**
   - **No statistically meaningful improvement over pooled velocity.** Both P and Q preserve root/swing motion and generation quality (`FID ~ 0.80–0.83`, `R@1 ~ 0.72–0.73`) and modestly improve EMA sticking coverage over `C_101k_ema`. However, `Q_103k` does not outperform `P_103k` on overall sticking coverage (`+0.0016 [-0.0005, +0.0037]`), sustained $\ge 1.5\text{ s}$ sticking (`+0.0005 [-0.0012, +0.0022]`), or B6-free geometric stability, and increases all-contact speed (`+1.12 [+0.18, +2.72] cm/s`) due to reduced gradient weight on `<0.5s` episodes (`0.637 -> 0.080`).
2. **Implication**: Confirming the Phase 8D mechanistic caveat, reweighting single-step velocity residuals by $1/(n_k - 1)$ alone is insufficient to resolve multi-second correlated wandering (`step_cos ~ 0.56`) or sticking fragmentation.
