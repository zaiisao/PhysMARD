# Probabilistic trajectory endpoint formulation

## Declared augmented objective

For direct clean-latent prediction `z0_hat = f_theta(z_t,t,c)`, retain the existing DDPM VLB and add observation likelihoods at `t=0` only:

`L = L_VLB + 1[t=0] (L_motion + L_phys)`.

The B6 term is an auxiliary observation `Y=0` for horizontal support-point displacement conditional on a frozen coherent contact path and geometry. The motion term is one normalized Gaussian observation of the original recorded world-space joint trajectory. This is gradient-equivalent to a negative ELBO for an explicitly augmented model only under a fixed proper contact/geometry prior with finite KL, fixed variances, and the frozen teacher variational posterior. It is not an ELBO for the original motion-only MARDM, and native MAR sampling is not sampling from the augmented model conditioned on `Y=0`.

## Motion residual and precision

For a valid sequence of `T` frames and `J=22` joints, with root joint zero, define `e = X - X_hat` in metres. Let `P` map the world-space errors to root-relative errors of the 21 non-root joints, and `D2` apply the valid second finite difference `x[t+2] - 2*x[t+1] + x[t]` with no FPS scaling. The observation precision is

`Q = alpha I + beta P^T (D2^T D2) P`.

The normalized NLL is

`L_motion = .5 alpha ||e||^2 + .5 beta ||D2 P e||^2 - .5 log|Q| + (3JT/2) log(2 pi)`.

All valid positions, including the root, contribute to the first quadratic; only root-relative non-root joints contribute to the second. Padding is excluded, and only stencils wholly within valid frames are included. The decoded sequence uses predicted clean latents at masked valid tokens and exact clean latent context at unmasked valid tokens. Stencils are computed on the resulting complete valid trajectory, including across masked/unmasked boundaries. The target is the original recorded motion after inverse HumanML3D normalization and differentiable world-space recovery, not an AE reconstruction.

For each axis the spatial matrix `P^T P` has eigenvalues `0` (once), `1` (20 times), and `22` (once). If `lambda_k` are the eigenvalues of the valid-frame temporal matrix `D2^T D2`, then

`log|Q| = 3 [ T log(alpha) + 20 sum_k log(alpha + beta lambda_k) + sum_k log(alpha + 22 beta lambda_k) ]`.

The implementation obtains the temporal spectrum with a small symmetric eigensolve and caches it by length/device/dtype; it never materializes the dense full joint precision matrix. During denoiser gradients, the log determinant is constant because alpha and beta are frozen. Precision fitting and reported normalized likelihoods include it.

## Precision fitting

Fit positive alpha and beta by maximum likelihood on a fixed calibration split of actual Arm C EMA denoiser endpoint outputs. The objective includes the full log determinant. A separate source-motion held-out split compares pooled and context-specific fits; the selected parameters are frozen before training. The provisional values (partial context `524.414, 98887.905`; all-mask `57.0, 72862`) remain comparison controls, not assumed universal values.

## Existing B6 observation

The existing endpoint FFBS and Gaussian implementation is reused unchanged: one coherent state/level path, geometry posterior draw, stick episodes only, separate slide states, PAD/TOE_TIP landmarks, split on support-landmark/level changes, horizontal world-space displacement, and pooled per-coordinate variance `8.793241e-7 m^2`. No framewise posterior weighting is used in the training modes.

## Timestep estimator

For the established `B=64`, `K=8` dedicated endpoint batch design, `p(t=0)=K/B=1/8`, and each of the 49 intermediate timesteps has probability `(B-K)/(B*49)=1/56`. The inverse-probability weights are therefore 8 for endpoint terms and 56 for each intermediate KL. Since endpoint observations occur only at `t=0`, they receive weight 8. In a batch mean, `(8/B) sum_{i in endpoint} L_obs_i = (1/K) sum_i L_obs_i`, which is the endpoint observation expectation. Existing intermediate DDPM KL terms are unchanged.

Arm E subtracts only the weighted latent `L0` term at endpoint samples, retaining `L_T` and every intermediate KL, then adds the trajectory and physical observation terms with endpoint weight 8.
