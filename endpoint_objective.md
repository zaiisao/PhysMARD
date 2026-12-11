# PhysMARD — Phase 3: Endpoint Physical Reconstruction Objective

## 1. DDPM Variational Decomposition
For MARDM's direct-$z_0$ DDPM (`diffusion_steps = 50`, cosine schedule, `ModelMeanType.START_X`, `ModelVarType.FIXED_SMALL`), code timesteps $t \in \{0, \dots, T-1\}$ correspond to 1-based $\tau = t + 1 \in \{1, \dots, T\}$.

Per masked latent token $x_0 \in \mathbb{R}^D$ ($D = 512$), the negative variational bound in nats is:
$$\mathcal{L}_{\mathrm{VLB}}^{\mathrm{tok}} = \mathcal{L}_T + \sum_{t=1}^{T-1} \mathcal{L}_t^{\mathrm{KL}} + \mathcal{L}_0.$$

1. **Prior term $\mathcal{L}_T$** ($t = T - 1$, constant w.r.t. $\theta$):
   $$\mathcal{L}_T = D_{\mathrm{KL}}\big(q(x_{T-1} \mid x_0) \,\|\, \mathcal{N}(0, I_D)\big) = \frac{1}{2} \sum_{d=1}^D \Big(\mu_{T-1,d}^2 + \sigma_{T-1}^2 - 1 - \log \sigma_{T-1}^2\Big).$$
2. **Intermediate reverse-transition KL $\mathcal{L}_t^{\mathrm{KL}}$** ($t \in \{1, \dots, T-1\}$):
   Since `ModelVarType.FIXED_SMALL` uses identical variance $\sigma_t^2 = \text{posterior\_variance}[t] > 0$ for both $q(x_{t-1}|x_t,x_0)$ and $p_\theta(x_{t-1}|x_t)$:
   $$\mathcal{L}_t^{\mathrm{KL}} = \frac{\|\tilde{\mu}_t(x_0, x_t) - \tilde{\mu}_t(\hat{x}_0, x_t)\|_2^2}{2\sigma_t^2} = \frac{c_1(t)^2}{2\sigma_t^2} \|\hat{x}_0 - x_0\|_2^2,$$
   where $c_1(t) = \text{posterior\_mean\_coef1}[t]$.
3. **Endpoint reconstruction NLL $\mathcal{L}_0$** ($t = 0$, $\tau = 1$):
   Because `posterior_variance[0] = 0`, we use a normalized continuous Gaussian likelihood $p_\theta(x_0 \mid x_1, c) = \mathcal{N}(x_0; \hat{x}_0(x_1, 0, c), \sigma_0^2 I_D)$ with positive variance $\sigma_0^2 = \text{posterior\_variance}[1]$ (matching `FIXED_SMALL`'s `posterior_log_variance_clipped[0]` convention):
   $$\mathcal{L}_0 = \frac{\|\hat{x}_0 - x_0\|_2^2}{2\sigma_0^2} + \frac{D}{2} \log(2\pi \sigma_0^2).$$

## 2. Coherent Endpoint Reconstruction & Frozen B6 Supervision
- **Sequence-level timestep sampling**: For Configs B, C, D, each sequence $i$ samples one timestep $t_i \in \{0, \dots, T-1\}$ shared across all $M_i$ masked tokens (`mask & non_pad_mask`), with Monte Carlo weight $w(t_i) = 1 / p(t_i)$ ($= T$ under uniform sampling).
- **Coherent latent assembly**: Exclusively when $t_i = 0$, predicted $\hat{z}_0$ fills masked tokens (`mask`), clean observed latents fill `non_pad_mask & ~mask`, and padding (`~non_pad_mask`) is zeroed. Decoding jointly through frozen `AE.decode` (`[B_ep, 512, L] -> [B_ep, T_motion, 67]`) and `recover_from_ric_torch` yields differentiable 3D joints `[B_ep, T_motion, 22, 3]`.
- **Coherent B6 supervision**: `infer_coherent_b6_supervision` runs under `torch.no_grad()` on clean recorded joints, sampling a coherent support-level hypothesis $H$, geometry vector `geom` (`[2, 6]`), and joint `(state, level)` trajectory via exact FFBS (`ffbs_sample_chain`). Sticking episodes anchor `PAD` (states `1, 3`) or `TOE_TIP` (state `5`), releasing on sliding (`2, 4, 6`), airborne (`0`), landmark changes, or support-level changes.

## 3. Physical Likelihoods, Calibration & Combined Objective
For each sticking episode $k$ of length $n_k$ ($n_k \le 1$ contributes $0$):
- **Velocity residual** (Config C): $R_{\Delta, k} = \sum_{t > t_k} \|\mathbf{p}_t^\parallel - \mathbf{p}_{t-1}^\parallel\|_2^2$.
- **Anchor residual** (Config D): $R_{a, k} = \sum_{t \in I_k} \|\mathbf{p}_t^\parallel - \bar{\mathbf{p}}_k^\parallel\|_2^2$, equivalent to $n_k - 1$ independent orthonormal positional contrasts per horizontal dimension.
- **Normalized Gaussian NLL**: $\mathcal{L}_k = \frac{R_k}{2\sigma^2} + (n_k - 1)\log(2\pi\sigma^2)$.
- **Training-data-only MLE calibration** (128 `train.txt` motions, 1,381 episodes; no val/test data):
  - $\hat{\sigma}_{\Delta}^2 = 9.860921 \times 10^{-7}\text{ m}^2$ ($\hat{\sigma}_{\Delta} = 0.099\text{ cm/frame} = 1.99\text{ cm/s}$).
  - $\hat{\sigma}_a^2 = 8.725857 \times 10^{-6}\text{ m}^2$ ($\hat{\sigma}_a = 0.295\text{ cm}$).
- **Combined objective & reduction**: Both $\widehat{\mathcal{L}}_{\mathrm{VLB}}^{\mathrm{seq}}(i)$ and $\widehat{\mathcal{L}}_{\mathrm{phys}}(i, t_i) = w(t_i)\mathbf{1}[t_i=0]\sum_k \mathcal{L}_k$ are in **nats** per sequence, preserving exact 1:1 statistical weighting. Dividing the batch sum by `total_masked_dims = sum_i M_i * D` applies a common scalar scaling for $O(1)$ optimization stability. Config A delegates unchanged to `mardm.forward_loss`. This auxiliary endpoint likelihood is not claimed to be a complete joint PhysMARD ELBO.

## 4. Phase 2 Geometry Sampling Parity Verification
In `unrestricted_support_height_inference.py` (`foot_potentials`), `mean_points` is computed using `torch.zeros_like(noise[:1])` (exact zero-noise posterior mean geometry), making `mean_points` deterministic and invariant to `samples=1` vs `samples=8` or `seed`. Meanwhile, `C_DDPM_Z0_u096000_ema_native` state posteriors used `samples=8`, matching `vanilla_generation_contact_posteriors.npz`. Thus Phase 2 geometry and posterior conventions were comparable across all four motion sources.

## 5. Verification Results & Source Changes
- **Implementation**: `models/endpoint_reconstruction.py` (`EndpointPhysicalObjective`, `compute_ddpm_vlb_terms`, `infer_coherent_b6_supervision`, `velocity_residual`, `anchor_residual`, `gaussian_episode_nll`, `calibrate_sigma2`).
- **Tests**: `tests/test_endpoint_objective.py` — **all 11 mandatory verification checks passed** (`ALL 11 VERIFICATION CHECKS PASSED.`).
- **Unresolved / Deferred**: Training loop integration into `train_run.py` and actual optimization runs are deferred to the next phase; full-`train.txt` variance calibration can be run once before training launch if desired (128-motion calibration took `6.6 s` on CPU).
