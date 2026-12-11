# PhysMARD — Phase 5: Matched-Strength Anchoring & 500-Update Pilot

## 1. Resolution of Numerical Concerns
1. **50-Step Cosine Diffusion Schedule (`posterior_variance[1]`)**:
   - Verified directly from `create_diffusion(timestep_respacing="", noise_schedule="cosine", predict_xstart=True, diffusion_steps=50)`:
     - `betas[:3] = [0.001748, 0.003689, 0.005634]`
     - `posterior_variance[1] = 0.0011872` (`1.1872e-3`, NOT `1.92e-4` which was misstated in Phase 4 prose; code always used `float(diffusion.posterior_variance[1]) = 1.1872e-3`).
     - `w_0 = 1 / (2 * posterior_variance[1]) = 421.16`, `w_kl[1] = 194.04`, `mean(w_kl[1:]) = 5.829` (`T * mean(w_kl) = 291.45`).
2. **VLB vs. Native MSE Gradient-Norm Difference (~1,630×)**:
   - Native MSE (`MARDM.forward_loss`) averages `(pred_x0 - x0)^2` over `(N_masked_tokens, D)` with unit weight `1`.
   - Stratified VLB (`EndpointPhysicalObjective`) sums over $D=512$ channels and weights by $T=50$ (or $(B/K_{\mathrm{ep}}) = 4$ at $t=0$, and $\frac{B}{B-K_{\mathrm{ep}}}(T-1) = 65.33$ at $t \ge 1$), then divides by `norm_scale = 10240.0` ($\approx 20 \times 512$).
   - Because `w_kl[1] = 194.04` (giving effective weight `65.33 * 194.04 = 12,677×` on $t=1$ sequences) and `w_0 = 421.16` (weight `4 * 421.16 = 1,685×` on $t=0$ sequences), the raw VLB gradient norm is dominated by small $t \in \{0, 1, 2\}$, explaining the `15.72 / 0.00964 = 1,631×` ratio. Under AdamW, per-coordinate curvature normalization keeps `dW/W` at `2.41e-3` (2.5× Native MSE).

## 2. Matched-Strength Anchoring (`D-tempered`) Preflight
- **Outlier/Duration Dominance & `lambda_anchor` Estimation** ([run_phase5_d_tempered_preflight.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_phase5_d_tempered_preflight.py), [d_tempered_preflight.json](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase5_pilot/d_tempered_preflight.json)):
  - Across 4 matched batches (`max_ep_frames = 176..196`): `||g_D||` ranged from `332.1` to `3,399.4` (10× variance driven by long episodes), while `||g_C||` ranged from `17.2` to `47.9`.
  - Mean matched ratio: **`lambda_anchor = 0.033151`** (`0.0141..0.0735`).
- **10-Step Virtual-Update Diagnostic (Original 96k AdamW State)**:
  - **B (VLB only)**: `joint_rmse = 0.894 cm`, `contact_speed = 5.696 cm/s`, `vel_res = 4.00e-4`, `anc_res = 2.41e-3`.
  - **C (VLB + velocity)**: `joint_rmse = 1.193 cm`, `contact_speed = 5.707 cm/s`, **`vel_res = 3.40e-4` (-15.1% vs B)**, `anc_res = 2.40e-3`.
  - **D-tempered (`lambda_anchor = 0.033151`)**: **`joint_rmse = 3.302 cm` (3.7× worse)**, `contact_speed = 6.164 cm/s`, **`anc_res = 1.297e-2` (5.4× worse)**.
  - **Eligibility Decision**: **D-tempered failed its revised preflight** and is excluded from the 500-update pilot.

## 3. Initial 500-Update Pilot (96,000 → 96,500)
- **Checkpoints** (complete resumable states on `/disk2`, `4,694,677,866` bytes each):
  - **Arm A (Native MSE, reused)**: `/disk2/janine/endpoint_recon_preflight/arm_A_96500/latest.tar`
  - **Arm B (VLB only)**: `/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar` (`2m 16s`, `4.47 upd/s`, `10.2 GB` VRAM, `train_loss_mean50 -1.766 -> -1.922`, `val 0.006590`)
  - **Arm C (VLB + velocity, $\hat{\sigma}_\Delta^2 = 8.793241 \times 10^{-7}\text{ m}^2$)**: `/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar` (`5m 25s`, `1.66 upd/s`, `10.3 GB` VRAM, `train_loss_mean50 -1.770 -> -2.036`, `val 0.006586`)

## 4. Free-Generation Evaluation on 64-Item Dev Subset (Native DDPM50)
Evaluated with [eval_phase5_pilot_64.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/eval_phase5_pilot_64.py) ([pilot_64_eval.json](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase5_pilot/pilot_64_eval.json)):

| Model (`96,500`) | Cov | Contact Speed (cm/s) | Ep Dur (s) | Net Disp (cm) | Fast Jitter RMS (cm) | Accel (cm/s²) | Root Speed (cm/s) | Swing Speed (cm/s) | Pen >1mm / Mean (mm) | Float (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A Raw** | 0.737 | 29.39 | 0.739 | 10.01 | 0.715 | 543.0 | 41.38 | 147.55 | 0.358 / 4.39 | 38.17 |
| **B Raw** | 0.745 | 30.94 | 0.751 | 11.18 | 0.754 | 554.5 | 43.13 | 152.40 | 0.425 / 5.62 | 29.85 |
| **C Raw** | 0.749 | **29.62** | 0.739 | **10.90** | **0.734** | 562.1 | 43.07 | 156.26 | 0.421 / 5.58 | 29.31 |
| **A EMA** | 0.753 | 29.44 | 0.749 | 10.49 | 0.725 | 548.3 | 43.10 | 159.84 | 0.379 / 4.82 | 28.09 |
| **B EMA** | 0.750 | 29.94 | 0.744 | 10.38 | 0.714 | 540.0 | 43.19 | 159.37 | 0.380 / 4.83 | 27.99 |
| **C EMA** | 0.749 | **29.83** | 0.743 | **10.33** | **0.711** | **537.8** | 43.06 | 158.60 | 0.379 / 4.82 | 28.19 |

- **Reconstruction vs. Free Generation**: At reconstruction level (10-step virtual update), Config C reduces `vel_res` by `8%–15%` immediately. In 500-step free generation (DDPM50), Config C consistently improves over Config B on both raw (`29.62` vs `30.94 cm/s`, jitter `0.734` vs `0.754 cm`) and EMA (`29.83` vs `29.94 cm/s`, jitter `0.711` vs `0.714 cm`) without suppressing root (`43.07 cm/s`) or swing-foot (`156.26–158.60 cm/s`) motion, though 500 updates at `lr = 2e-5` (`ema_decay = 0.9999`) is too brief to expect large EMA shifts over Arm A.

## 5. Tests & Verification
- `tests/test_endpoint_objective.py`: **`ALL 12 VERIFICATION CHECKS PASSED.`**
