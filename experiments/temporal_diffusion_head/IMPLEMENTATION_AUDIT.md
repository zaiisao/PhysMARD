# Implementation audit

## Placement and data flow

The pretrained `SimpleMLPAdaLN` receives one flattened row per selected MAR query and DDPM replica. Its 16 residual MLP blocks operate token-wise. The adapters are inserted after those blocks and before the frozen `FinalLayer`, so T1 mixes evolving hidden states derived from the current noisy token, timestep and per-token MAR context on every DDPM reverse call.

`MARDM.forward_loss` preserves explicit `(replica, motion, original_time)` coordinates while selecting masked targets. The adapter scatters only selected query states into a zero-filled original-time grid, with a valid-query mask. Visible tokens, padding and masked targets are absent from the adapter input. Therefore a visible token cannot become a false neighbor after compaction. The four `diffmlps_batch_mul` copies and different examples have independent group IDs.

The sampling path independently reconstructs the `(motion, original_time)` grid from the current MAR query mask. CFG conditional and null branches occupy separate groups. The convolution is applied over the original temporal axis, never over flattened token rows. The adapter residual is returned only at current query positions.

## Controlled architectures

Both arms share LayerNorm, input projection, SiLU, residual output projection and zero initialization. T0 uses bottleneck width 33 with a 1-wide convolution; T1 uses width 32 with a 5-wide convolution. For the pretrained width 1,792, their trainable counts are 124,803 and 125,248 respectively (0.36% difference). T1's direct receptive field is exactly positions `i-2` through `i+2`.

## Frozen components and objective

The vanilla checkpoint's raw `mardm` parameters initialize the shared MAR and DDPM modules. Both are frozen. The pretrained AE and CLIP encoder are frozen. Only the selected adapter is active and trainable on each pass. The training call remains the repository's vanilla epsilon-prediction DDPM MSE with original cosine schedule, mask generation, 4-way noisy-token replication, conditioning dropout and data pipeline. No physical/contact loss or corrected target is present.

The paired loop creates each batch once, then restores the same Python, NumPy, CPU Torch and CUDA RNG states before T0 and T1. It verifies that each paired forward consumed the same RNG stream, advances once, and logs the invariant. The two arms use separate AdamW state, initialized identically, with the same LR and EMA decay.

## Narrow compatibility change

The requested CFG=1 sampling path exposed an existing shape assumption in `MARDM.forward_with_CFG`: the final in-place masked scatter always used half the batch, although CFG=1 does not duplicate conditional/null batches. The scatter now uses the actual batch size for CFG=1 and half the doubled batch otherwise. The preflight confirms exact zero-adapter generation parity for both CFG values and MAR iteration counts requested.

## Known scope boundary

The adapter sees only current DDPM query states and their positions. It does not read clean targets at masked positions, and it does not mix static visible-token hidden states through the convolution. This isolates communication among the evolving noisy queries. Any improvement shared equally by T0 and T1 is attributable to adapter capacity/optimization rather than temporal exchange.
