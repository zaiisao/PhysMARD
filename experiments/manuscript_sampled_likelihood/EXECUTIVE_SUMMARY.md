# Executive summary

The original manuscript Eq. 51 implementation passed the bounded preflight on an NVIDIA RTX A6000. The sampler matched its full no-gradient forward path exactly, the K=3 estimator retained gradients for exactly three reverse transitions, and all reversible model, optimizer, EMA, and RNG state was restored. The sampled path covered all valid tokens.

A 10% per-update auxiliary-gradient cap is active. On the one calibration batch, raw physical/native gradient ratios were very large before weighting, so fixed coefficients would have been unsafe. The capped weighted ratio was 0.10 for both B and C. Actual incremental AdamW displacements were nonzero and similar in scale for this diagnostic batch. Height, pitch, and velocity terms had distinct gradient magnitudes, with velocity dominant. These are preflight diagnostics only and do not establish a generation benefit.

The existing matched native A checkpoints are reusable, so A will not be rerun. Corrected B and C are authorized to proceed from the P0 checkpoint. Training and generation outcomes are pending.
