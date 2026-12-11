# PhysMARD — Phase 8C: Duration-Conditioned Velocity Likelihood

## 1. Variance Reconciliation & Source-Motion-ID Separation
- **Reconciliation (`calibrate_physical_variances.py` vs Phase 8B)**: Both scripts seeded `random/np/torch` at `3407` before `Text2MotionDataset`, but `calibrate_physical_variances.py` used 1-based B6 seeds (`3407 + step_i`) whereas `run_phase8b_statistical_anchor.py` used 0-based seeds (`3407 + i`) and sampled dataset indices `np.linspace(..., 1024)` after different RNG draws, explaining the minor difference (`7.743e-7` / `11,342` ep vs `8.948e-7` / `11,266` ep).
- **Strict source-motion-ID separation**: In [run_phase8c_duration_velocity.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_phase8c_duration_velocity.py), mirrored `M`-prefixed entries were grouped by base ID (`name.lstrip('M')`), ensuring **zero source-motion overlap** between the `1,024`-motion fit set (`11,097` episodes) and the `512`-motion held-out set (`5,607` episodes, `197,934` DOF).

## 2. Statistical Fit & Held-Out Contrast-Space Comparison
All models were evaluated in identical Helmert contrast coordinates with $-\log n_k$ normalization ([phase8c_results.json](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8c_duration_velocity/phase8c_results.json)):

| Model | Fitted Parameters ($\text{m}^2$) | Held-Out NLL (nats) | Nats / DOF |
|---|---|---:|---:|
| **Pooled Velocity** | $\hat{\sigma}_\Delta^2 = 9.176 \times 10^{-7}$ | `-1,123,586.0` | `-5.6766` |
| **Duration 3-Bin** | short `3.930e-6`, med `1.001e-6`, long `3.208e-7` | **`-1,160,967.7`** | **`-5.8654`** |
| **Duration 3-Bin × Region** | short PAD `5.28e-6` / TIP `1.52e-6`; long PAD `3.15e-7` / TIP `5.12e-7` | `-1,162,266.4` | `-5.8720` |
| **Power-Law $\sigma_\Delta^2(n)$** | $\hat{\alpha} = -11.762,\ \hat{\beta} = -0.725$ ($\exp(\alpha + \beta \log(n-1))$) | **`-1,169,924.9`** | **`-5.9107`** |

- **Predicted vs. Observed RMS Net Displacement (Held-Out)**:
  - `short (<0.5s, 3,051 ep)`: empirical $\hat{\sigma}_\Delta^2 = 2.915\times 10^{-6}$, observed RMS `0.541 cm` vs pooled `0.237 cm` vs 3-bin `0.490 cm`.
  - `medium (0.5–1.5s, 1,777 ep)`: empirical $\hat{\sigma}_\Delta^2 = 9.980\times 10^{-7}$, observed RMS `0.899 cm` vs pooled `0.517 cm` vs 3-bin `0.540 cm`.
  - `long (>=1.5s, 779 ep)`: empirical $\hat{\sigma}_\Delta^2 = 3.026\times 10^{-7}$, observed RMS `0.942 cm` vs pooled `1.147 cm` vs 3-bin `0.678 cm`.
- **Persistence across independent source motions & B6 behavior**: Sampling **1 random episode per unique source motion** preserves the full duration gradient (`short 3.542e-6`, `med 8.860e-7`, `long 2.355e-7`), confirming it is not an artifact of within-motion clustering. Physically, short episodes are transient heel-strike/toe-off contacts with higher edge motion, while long episodes are sustained stationary stance (reinforced by B6's `MIN_RUN` candidate-level formation).

## 3. Shared-Graph Gradient Comparison (96k Batch, `eval()` Mode)
Using identical forward graph, diffusion noise, geometry, and contact paths:

| Bin | Pooled Gen `||g||` | Pooled Root `||g||` | 3-Bin Gen `||g||` | 3-Bin Root `||g||` |
|---|---:|---:|---:|---:|
| `short (<0.5s)` | `0.514` | `0.664` | **`0.120`** | **`0.155`** |
| `medium (0.5–1.5s)` | `0.502` | `0.771` | `0.460` | `0.706` |
| `long (>=1.5s)` | `0.710` | `0.869` | **`2.032`** | **`2.486`** |
| **Full Batch** | `1.014` | `1.351` | **`2.105`** | **`2.604`** |

## 4. Recommendation
**Yes — duration-conditioned velocity is both statistically justified and numerically well-behaved.** It improves held-out likelihood by **`+37,382 nats`** (3-bin) to **`+46,339 nats`** (2-parameter power-law) over pooled velocity, relaxes over-penalization of transient walking contacts (`short` gradient `4.3×` smaller), and focuses supervision on sustained stationary stance (`long` gradient `2.9×` stronger) while keeping total gradient norm bounded (`2.105` vs `1.014` pooled), warranting a controlled training pilot.
