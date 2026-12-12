# Stage 5 decision gate

**Decision: pass for Stage 6's initial 300-update pilot; no authorization beyond the first pilot checkpoint.**

The actual-checkpoint tests show exact preservation of the existing direct-z0 VLB-only and VLB+physics objective when trajectory supervision is disabled. The new precision fit uses true denoiser outputs, a fixed 16/16 source split, positive parameters, and the normalized Gaussian log determinant. Actual endpoint gradients are finite; the exact training estimator weights are 8 for endpoint observations and 56 for each intermediate DDPM KL. The motion gradient improves source reconstruction and retains a comparable endpoint parameter scale. The combined D direction retains a smaller but measurable B6 correction.

The main caution is generalization: the five-motion local held-out all-mask changes are small and confidence intervals cross zero for reconstruction, while fixed-contact physics NLL worsens slightly under D on average. High-noise likelihood gradients are enormous if hypothetically applied to single-step clean estimates. Neither fact supports all-timestep observation losses. Both likelihoods remain endpoint-only.

Stage 6 therefore uses the same C-directory 101k EMA/raw/optimizer checkpoint as the common starting state for each arm, sets the B6 variance explicitly to `8.793241e-7`, freezes pooled `(alpha,beta)=(129.7604058,92720.43484)`, and compares A/B/C/D at +300 updates. If the pilot is unstable or does not improve paired endpoint/generation results, stop. Arm E is not trained.
