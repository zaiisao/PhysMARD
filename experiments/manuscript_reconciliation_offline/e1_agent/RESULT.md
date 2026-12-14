# E1 bounded native-epsilon probe

**Status: partial evidence; not a complete E1 reproduction.** We used the official MARDM-DDPM-XL EMA checkpoint (`142d99be…`), frozen AE (`a2a11568…`), and frozen B6 checkpoint (`0a6b22e6…`). A deterministic motion-unique 16-item validation subset was stratified across stationary, walking, running, jumping, and dancing, then shuffled with the recorded seed before assigning eight calibration and eight held-out motions. GPU 2 (RTX A6000) was used. No model parameters or optimizer states were updated.

The model predicted native epsilon at indices 0, 9, and 24 from the same fixed noised input under deterministic 50% partial and all-mask MAR contexts. Clean estimates used the native epsilon conversion. One coherent B6 support path was sampled per reference motion and reused. Gradients were taken with respect to selected clean-latent coordinates. Nonlinear decoded B6 NLL, support speed, local feature error, and world-joint position error were measured after 0.5% and 2.5% latent trust-radius steps. One coefficient was calibrated on t=0 partial examples to a 5% target (`lambda=1.03537e-5`; mean ratio-of-norms was 6.2%).

At the calibration condition, mean native/B6 cosine was 0.076. With that same coefficient, the weighted gradient ratio rose to 3.06 at t=9 partial, 25.85 at t=24 partial, and 70.13 at t=24 all-mask. Held-out values were 3.56, 28.60, and 99.31. This confirms a severe timestep-dependent scale mismatch under a single endpoint-calibrated coefficient, not evidence that a high-noise physical term is safe. Cosines remained weakly positive (0.04–0.09).

Per-example latent descent at t=0 all-mask reduced fixed-path support speed by a mean 0.0195 m/s on eight held-out motions (motion-cluster bootstrap 95% CI [−0.0254, −0.0147]) at the 0.5% trust radius. This is a per-example correction, not model generalization: each evaluated motion supplies its own gradient. The CSV contains 576 motion/timestep/context/objective/radius records.

## Limits and unfinished checks

- The probe uses native epsilon MSE and its analytically equivalent clean-latent derivative, but did not independently compare the reduction constants against the repository `training_losses()` MAR masking path.
- Local/world-position errors use the decoded clean encoding as the primary reference. Separate raw-recording AE-floor comparison and root/heading/relative-foot velocity decomposition are not included.
- Decoder-mediated gradients and nonlinear decoded responses were tested in latent space. The optional denoiser-parameter VJP/JVP screen was not run; no parameter updates were run.
- Synthetic root-only/relative-only perturbations, matched-physical-reduction interpolation, and population-scale bootstrap inference were not performed. Eight held-out motions are descriptive only.
- E1 therefore remains **incomplete** for the full handoff scope. This probe neither establishes nor rejects a training solution.
