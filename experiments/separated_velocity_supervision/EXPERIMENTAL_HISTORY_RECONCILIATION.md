# Experimental history reconciliation

This preflight reuses the existing temporal-diffusion-head held-out denoising panel and infrastructure from the Arm E correction-transfer and root-detached supervision work. It does not duplicate their training or historical evaluation campaigns.

The motivation carried forward is that HumanML3D's 67D RIC features encode root angular velocity, horizontal root displacement, root height, and local joint positions, but no explicit limb velocity features. World-space foot movement is the sum of root translation and heading-rotated relative limb movement. Consequently, optimizing only world-foot error admits compensating root/relative solutions. The user-provided matched-budget linear surrogate suggested hybrid root-plus-relative supervision could improve this decomposition; raw surrogate artifacts were not available in this checkout, so that result is treated as prior reported evidence rather than independently reproduced here.

This branch directly checks progressively more realistic stages:

1. **Frozen decoder:** P1 confirms that equal-budget F (root + relative foot + world foot) improves root and relative-foot velocity errors relative to B, while retaining about 97.6% of B's world-foot benefit. Fixed-reference B6 prefers B, exposing a metric trade-off.
2. **Shared denoiser parameters:** P2 does not reproduce robust component reconstruction improvements on held-out motions. It improves held-out fixed-reference B6 NLL modestly but worsens native epsilon MSE. This is not the same intervention or ancestry as prior persistent RD/E3 arms; no causal comparison to their training trajectories is claimed.
3. **Native sampling:** P3 finds the P2 response is mostly attenuated during generation. This supports the hypothesis that decoder correction geometry alone is insufficient to establish train-time or sampling-time benefit.

Historical experiments establish useful context but are not matched controls: Arm E is a coordinate-level correction, RD is a trained root-detached B6 objective, E3 uses contact-independent velocity/acceleration reconstruction objectives, and the original MARDM baseline retains epsilon prediction. They differ in checkpoint ancestry, objective, optimizer state, and duration. The current study therefore answers a narrow feasibility question: whether the separated velocity correction geometry can survive a reversible one-step denoiser update and native sampling from official pretrained EMA. It does not claim causal attribution over those historical branches or evidence for a persistent training effect.

Checkpoint and panel hashes, evaluation conditions, device, calibration splits, and remaining artifacts are documented in the P1/P2/P3 manifests and `README.md`.
