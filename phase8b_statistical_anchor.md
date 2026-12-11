# PhysMARD — Phase 8B: Statistical Anchor Model Verification

## 1. Audit Closure
- **Shared-graph gradient additivity**: In `eval()` mode on a single shared forward graph ([run_phase8b_statistical_anchor.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_phase8b_statistical_anchor.py)), `full_grad_norm = 46.489063`, `short = 0.125882`, `medium = 0.703032`, `long = 46.949821`, and `||g_full - (g_short + g_med + g_long)||_2 = 0.000212` (`vector_sum_grad_norm = 46.489071`). The Phase 8A scalar-sum discrepancy (`54.284` vs `65.943`) came from separate dropout masks in `train()` mode and scalar-norm vs vector addition.
- **Exact geometry-draw equality**: Verified `max |sup['geom'] - geom_foot_potentials| == 0.0`.
- **Recalibrated variances** (1,024 `train.txt` motions, `11,342` episodes; [calibrated_variances.json](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/optimization_preflight/calibrated_variances.json)):
  - $\hat{\sigma}_\Delta^2 = 7.743428 \times 10^{-7}\text{ m}^2$ ($1.76\text{ cm/s}$); $\hat{\sigma}_a^2 = 8.132602 \times 10^{-6}\text{ m}^2$ ($0.285\text{ cm}$).
  - PAD (`7,954` ep): $\hat{\sigma}_\Delta^2 = 7.297 \times 10^{-7}$, $\hat{\sigma}_a^2 = 8.335 \times 10^{-6}$; TOE_TIP (`3,388` ep): $\hat{\sigma}_\Delta^2 = 1.219 \times 10^{-6}$, $\hat{\sigma}_a^2 = 6.120 \times 10^{-6}$.

## 2. Statistical Assumptions & Model Comparison (Contrast Space)
Using `11,266` episodes from the 1,024-motion fit set:
- **Temporal autocorrelation**: Positional deviations have positive autocorrelation (`lag 1 = 0.491`, `lag 2 = 0.274`, `lag 3 = 0.145`); displacements have `lag-1 = 0.260`.
- **Duration dependence**: `short (<0.5s, 6,352 ep)` $\hat{\sigma}_a^2 = 3.94\times 10^{-6}$, $\hat{\sigma}_\Delta^2 = 3.60\times 10^{-6}$, `net_disp = 0.374 cm`; `medium (0.5–1.5s, 3,450 ep)` $\hat{\sigma}_a^2 = 7.24\times 10^{-6}$, $\hat{\sigma}_\Delta^2 = 1.01\times 10^{-6}$, `net_disp = 0.770 cm`; `long (>=1.5s, 1,464 ep)` $\hat{\sigma}_a^2 = 9.52\times 10^{-6}$, $\hat{\sigma}_\Delta^2 = 3.04\times 10^{-7}$, `net_disp = 0.733 cm`.

### Mathematical Derivation in Helmert Contrast Coordinates $Z_k = H_k^\top P_k \in \mathbb{R}^{(n_k - 1) \times 2}$
1. **Independent Anchor**: $\Sigma_k = \sigma_a^2 I_{n_k - 1}$, $\log\det \Sigma_k = (n_k - 1)\log \sigma_a^2$.
2. **Random Walk (Velocity)**: $D_k P_k = B_k Z_k$ where $B_k = D_k H_k$ satisfies $\det(B_k^\top B_k) = n_k$ (Kirchhoff's theorem on the path graph). Thus $\Sigma_k = \sigma_\Delta^2 (B_k^\top B_k)^{-1}$ and $\log\det \Sigma_k = (n_k - 1)\log \sigma_\Delta^2 - \log n_k$.
3. **Stationary AR(1)**: $\Sigma_k(\sigma^2, \rho) = \sigma^2 H_k^\top C_k(\rho) H_k$ with $C_k(\rho)_{s,t} = \rho^{|s-t|}$.
   - $\rho = 0 \implies \Sigma_k = \sigma^2 I_{n_k - 1}$ (exact Independent Anchor; verified `diff = 0.0`).
   - $\rho \to 1^-$ with $2(1-\rho)\sigma^2 = \sigma_\Delta^2 \implies \Sigma_k \to \sigma_\Delta^2 (B_k^\top B_k)^{-1}$ (exact Random Walk; verified `rel_diff = 4.90e-7`).

### Held-Out Predictive NLL (Disjoint 512 Train Motions, `5,827` Episodes, `181,496` DOF)
| Model | Fitted Parameters | Held-Out NLL (nats) | Nats / DOF |
|---|---|---:|---:|
| **Independent Anchor** | $\hat{\sigma}_a^2 = 8.221 \times 10^{-6}$ | `-811,671.3` | `-4.4721` |
| **Random Walk (Velocity)** | $\hat{\sigma}_\Delta^2 = 8.948 \times 10^{-7}$ | **`-1,017,618.2`** | **`-5.6068`** |
| **Stationary AR(1)** | $\hat{\rho} = 0.9995,\ \hat{\sigma}^2 = 8.950 \times 10^{-4}$ ($2(1-\hat{\rho})\hat{\sigma}^2 = 8.950\times 10^{-7}$) | `-1,017,598.5` | `-5.6067` |

## 3. Gradient Amplification & Recommended Likelihood
- **Batch gradient norms (`96k` checkpoint, `eval()` mode)**: Velocity `1.060`, AR(1) `1.077`, Independent Anchor **`51.361`** (`48.5×` larger).
- **Constant-drift `cumsum(root)` gradient ($n = 196$)**: Velocity `1.561e5`, AR(1) `1.637e5`, Independent Anchor **`5.972e7`** (`383×` larger).
- **Recommendation**: **Reject the Independent Anchor model** (worse by `>205,000` nats / `1.135 nats/DOF` on held-out training data, and causes $O(n^{5/2})$ root-integration amplification). Use the **Random Walk (Velocity) likelihood** (the $\rho \to 1^-$ MLE limit of Stationary AR(1), with exact contrast normalization $-\log n_k$), which best fits real sticking trajectories and keeps root-integration gradients bounded.
