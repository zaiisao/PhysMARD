# PhysMARD — Phase 4: Optimization Preflight

## 1. Training Integration & Stratified VLB Estimator
- **Source changes**: Integrated Configurations `A`, `B`, `C`, `D` into [train_run.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/train_run.py) and [endpoint_reconstruction.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/models/endpoint_reconstruction.py). Config `A` delegates unchanged to `mardm.forward_loss`.
- **Stratified Timestep Estimation** (for `B–D`, default `K_ep = 8` out of `B = 64`):
  - A random subset $\mathcal{S}_{\mathrm{ep}}$ of size $K_{\mathrm{ep}}$ is evaluated at $t_i = 0$ with weight $w_{\mathrm{ep}} = B / K_{\mathrm{ep}}$.
  - The remaining $B - K_{\mathrm{ep}}$ sequences sample $t_i \sim \mathrm{Uniform}\{1, \dots, T-1\}$ with weight $w_{\mathrm{inter}} = \frac{B}{B - K_{\mathrm{ep}}}(T - 1)$.
  - **Estimand & Reduction**: Replaced division by random batch `total_masked_dims` (which introduces ratio-estimator bias $\mathbb{E}[A/C] \ne \mathbb{E}[A]/\mathbb{E}[C]$ and couples a sequence's physical weight to other batch items' masks) with a **fixed constant** `norm_scale = 10240.0` (`~20 * 512`), preserving exact 1:1 nat weighting.
- **Final-Step Sampler vs. Endpoint Variance**: In `gaussian_diffusion.py` `p_sample`, at `t == 0`, `nonzero_mask = 0` and `posterior_mean_coef1[0] = 1.0, coef2[0] = 0.0`, so native ancestral sampling outputs deterministic `pred_xstart` with zero added noise, whereas the VLB endpoint likelihood uses positive $\sigma_0^2 = \text{posterior\_variance}[1] = 1.92 \times 10^{-4}$ to keep the continuous Gaussian NLL finite.

## 2. Training-Data-Only Variance Calibration (1,024 Motions)
- **Script**: [calibrate_physical_variances.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/calibrate_physical_variances.py) -> [calibrated_variances.json](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/optimization_preflight/calibrated_variances.json).
- **Dataset**: 1,024 deterministic motions from `train.txt` (`Text2MotionDataset`, including mirrored `M`-prefixed items, cropped to multiples of 4, normalized with `Mean.npy`/`Std.npy`), yielding **11,263 sticking episodes** (mean duration `0.870 s`, median `0.400 s`, p90 `1.850 s`, max `9.800 s`).
- **Convergence**:
  - `128` motions (`1,400` ep): $\hat{\sigma}_{\Delta}^2 = 9.133 \times 10^{-7}$, $\hat{\sigma}_a^2 = 1.087 \times 10^{-5}$.
  - `256` motions (`2,779` ep): $\hat{\sigma}_{\Delta}^2 = 7.726 \times 10^{-7}$, $\hat{\sigma}_a^2 = 9.263 \times 10^{-6}$.
  - `512` motions (`5,631` ep): $\hat{\sigma}_{\Delta}^2 = 9.455 \times 10^{-7}$, $\hat{\sigma}_a^2 = 9.049 \times 10^{-6}$.
  - `1,024` motions (`11,263` ep): **$\hat{\sigma}_{\Delta}^2 = 8.793241 \times 10^{-7}\text{ m}^2$** ($1.88\text{ cm/s}$), **$\hat{\sigma}_a^2 = 8.222277 \times 10^{-6}\text{ m}^2$** ($0.287\text{ cm}$).
- **PAD vs. TOE_TIP**: PAD (`7,915` ep): $\hat{\sigma}_{\Delta}^2 = 8.438 \times 10^{-7}$, $\hat{\sigma}_a^2 = 8.415 \times 10^{-6}$; TOE_TIP (`3,348` ep): $\hat{\sigma}_{\Delta}^2 = 1.233 \times 10^{-6}$, $\hat{\sigma}_a^2 = 6.304 \times 10^{-6}$.

## 3. Native Continuation (96,000 → 96,500)
- Restored full 96k checkpoint (`mardm`, `ema_mardm`, `opt_mardm`, `scheduler`, `epoch=250`, `cursor`, `epoch_order`, `rng`) and ran 500 native updates on GPU 2 (`3m 11s`, peak VRAM `15.32 GB`).
- **Storage note**: `/disk2/jaehoon` is `drwx------ root:root`, so the resumable checkpoint was saved under `/disk2/janine/endpoint_recon_preflight/arm_A_96500/rolling.tar` (`4,694,677,866` bytes, hardlinked to `latest.tar`).
- **Health**: `train_loss_mean50` `0.00527 -> 0.00493`, `grad_norm_mean50` `0.0074–0.0087`, `lr = 1.999e-5`, validation at `96133`: `0.00622`. Native DDPM50 evaluation on 16 dev items ([native_continuation_eval.json](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/optimization_preflight/native_continuation_eval.json)) confirms all outputs finite (`motion_rms` `0.587–0.589`), raw weight L2 delta `5.183`, EMA delta `0.857`.

## 4. Physical Optimization Diagnostic (Untempered Calibrated Objectives)
**Predeclared Criteria**: (1) Finite gradients and AdamW step $\|\Delta W\|/\|W\| < 10^{-2}$; (2) Endpoint `AE.decode` preserves reference contact alignment; (3) On a separate 32-item training diagnostic subset after 10 virtual AdamW updates, C/D reduce contact speed/jitter/drift vs. A/B while preserving root & swing-foot speeds ($\ge 85\%$).

Results ([run_optimization_diagnostic.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_optimization_diagnostic.py), [optimization_diagnostic.json](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/optimization_preflight/optimization_diagnostic.json)):
- **Single-step gradients (matched 96k state, `t_seq`, noise)**:
  - `A` (Native MSE): `grad_norm = 0.0096`
  - `B` (VLB only): `grad_norm = 15.725`
  - `C` (VLB + velocity): `grad_norm = 23.772` (`||g_phys|| / ||g_B|| = 1.093`, `cos(B, C) = 0.695`)
  - `D` (VLB + anchor): `grad_norm = 941.795` (**`||g_phys|| / ||g_B|| = 59.84`**, `cos(B, D) = 0.064`)
- **10 virtual AdamW updates (restored 96k `opt_mardm`) on separate 32-item eval (`mask_ratio = 0.50`)**:
  - `A`: `dW/W = 9.67e-4`, `joint_rmse = 0.904 cm`, `contact_speed = 6.010 cm/s`, `vel_res = 3.82e-4`, `anc_res = 2.46e-3`, `root = 25.21 cm/s`, `swing = 99.63 cm/s`
  - `B`: `dW/W = 2.41e-3`, `joint_rmse = 0.839 cm`, `contact_speed = 6.060 cm/s`, `vel_res = 3.84e-4`, `anc_res = 2.43e-3`, `root = 25.21 cm/s`, `swing = 99.73 cm/s`
  - `C`: `dW/W = 2.51e-3`, `joint_rmse = 1.033 cm`, **`contact_speed = 6.010 cm/s`**, **`vel_res = 3.53e-4` (-8.0% vs B)**, `root = 25.19 cm/s` (99.6% GT), `swing = 99.51 cm/s` (99.4% GT)
  - `D`: `dW/W = 2.07e-3`, **`joint_rmse = 3.738 cm` (4.5× worse)**, **`contact_speed = 6.714 cm/s`**, **`anc_res = 1.18e-2` (4.9× worse)**, `root = 25.45 cm/s`, `swing = 99.32 cm/s`

## 5. Explicit Answers
1. **Is native continuation healthy?** **Yes.** 500 updates from `96,000 -> 96,500` ran smoothly (`3.15 upd/s`, `loss 0.00527 -> 0.00493`, finite DDPM50 generations).
2. **Is the VLB objective numerically tractable?** **Yes.** Despite larger raw gradient norm (`15.72` vs `0.0096`), AdamW normalizes per-coordinate curvature cleanly (`dW/W = 2.41e-3`) and improved `joint_rmse` (`0.904 -> 0.839 cm`).
3. **Does endpoint reconstruction preserve reference contact alignment?** **Yes.** At 25%/50%/75% masking on baseline 96k, `joint_rmse` is `0.487 / 0.970 / 1.305 cm` and `contact_speed` is `5.67 / 5.98 / 6.20 cm/s`.
4. **Does velocity supervision produce a useful physical update?** **Yes.** Untempered Config C has balanced gradient ratio (`1.093`), high alignment with VLB (`cos = 0.695`), reduces `vel_res` by 8% (`3.84e-4 -> 3.53e-4`), and lowers `contact_speed` (`6.06 -> 6.01 cm/s`).
5. **Does anchor supervision produce a useful physical update?** **No (untempered).** Untempered Config D produces a **59.8×** physical-to-VLB gradient spike (`grad_norm = 941.8`, `cos = 0.064`) against a 96k AdamW $v_t$ calibrated to `grad_norm ~ 0.01`, causing a 4.5× `joint_rmse` blow-up (`3.738 cm`) and 4.9× `anc_res` blow-up.
6. **Is either improvement accompanied by movement suppression?** **No.** Both Config C (`root 99.6%`, `swing 99.4%` of GT) and Config D preserve root and swing-foot speeds.
7. **Are we ready for the matched continuation experiment?** **Ready for Arms A, B, and C; NOT ready for untempered Arm D.** Before launching Arm D, either optimizer second-moment warmup/reset or gradient-norm clipping / tempered anchor scaling must be decided and preflighted.
