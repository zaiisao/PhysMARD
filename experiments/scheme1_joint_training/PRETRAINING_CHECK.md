# Bounded implementation check

Completed in the isolated Scheme 1 worktree using the MARDM environment and
CUDA-visible RTX A6000 hardware. A one-minibatch check completed for each
objective branch. A final J3 check after the RNG and optimizer-policy changes
confirmed finite loss and gradients.

The J3 smoke batch showed the intended graph ownership. In its saved example,
the native A gradient norm on the trainable generator was 1.07e-2. The B
gradient was 6.29e-5 on the generator and 2.55e-9 on the geometry encoder.
C gradients reached the geometry encoder (149.3), contact prior (146.7), and
physical tolerances (124.9). D gradients reached the geometry encoder
(119.0) and geometry population (676.1). The decoder remained frozen while
the B gradient passed through its input. FFBS paths are detached by
construction, and C uses `chain_log_partition_forward` with gradient enabled.

For that one batch, A=1.61e-3, B=5.79e-6, C's negative log partition=-532.25,
and the charged D term=4.02 nats. This is a numerical routing check, not a
calibration or evidence of training efficacy. In particular, C's gradient
scale is large relative to A and motivates the smaller posterior learning
rate; it does not enter the generator directly. Generator and posterior
parameters therefore use separate optimizer parameter groups. No global
gradient clipping is applied, matching the prior P0 continuation policy.

The initial implementation smoke exposed the latent tensor layout expected
by the all-mask probe. It was corrected to pass `[batch, tokens, channels]`
to `full_mask_probe` while retaining the repository's `[batch, channels,
tokens]` layout for native `MARDM.forward_loss`. No objective or model weights
were changed by this correction.

Status: finite one-step objective and gradients; ready for the authorized
1,000-update matched runs. Full held-out and generation evaluation remains
outstanding.
