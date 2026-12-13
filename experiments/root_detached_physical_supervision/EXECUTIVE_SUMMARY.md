# Executive summary — root-detached physical supervision

## Decision

The root-detached B6 arm completed 10,000 updates, but the final evaluation does **not** establish improved root–limb coordination in native MARDM generation. Keep vanilla pretrained MARDM as the reference; do not treat this RD checkpoint as a validated physical-supervision baseline.

## Evidence

- Structural preflight passed: physical gradients into decoded RIC root translation, heading, and height are zero; local-foot gradients and decoder-to-denoiser gradients remain available. The forward B6 likelihood and original epsilon-prediction DDPM loss are unchanged.
- Final paired generation: the 256-motion/two-seed EMA comparison showed no resolved changes in the ankle/toe B6 speed proxy, high-frequency jitter, root–foot cancellation, root travel, near-ground speed, or sticking probability. Independent foot penetration fraction increased by `0.00069` [95% CI `0.00022–0.00118`]. Raw results also showed increased penetration and no coherent physical benefit.
- Movement was preserved: root travel and root-relative pose amplitude did not decrease. Therefore the result is not explained by obvious movement suppression, but it also does not meet the physical success criteria.
- Held-out reconstruction improved for several metrics under partial masks and t=24 partial context; clean endpoint root-relative foot position error worsened at t=0 and all-mask t=24. The effects are mixed rather than consistent local coordination gains.
- Small-panel semantic measures remained broadly stable; FID varied by seed and is not reliable evidence of a generation-quality change.

Full methods, confidence intervals, limitations, and artifact paths are in [`ROOT_DETACHED_SUPERVISION_REPORT.md`](ROOT_DETACHED_SUPERVISION_REPORT.md). Compact paired results are in [`results/final_10000/paired_summary.json`](results/final_10000/paired_summary.json). Large checkpoints and generation arrays remain on server storage.
