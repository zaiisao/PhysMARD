# Executive summary

## Current answer

The earliest documented loss is not yet uniquely localized. The frozen AE retains only about 54% of the Arm-E-style 25% support-speed reduction on held-out motions, so the AE already attenuates it. An AE-projected corrected target still yields an average 10% decrease relative to the ordinary AE baseline. Thus the decoder can preserve a useful fraction, but not the full direct-coordinate effect.

Short latent optimization of the fixed B6 likelihood reaches the target-scale speed improvement, but it does not reproduce the same coordinate correction and causes decoded collateral movement and bone changes. Root detachment reduces collateral root/non-contact displacement in this small screen but does not improve the correction alignment enough to establish transfer. Target fitting and the current output-preserving objective reach low foot-position residuals while worsening the support-speed metric. This shows that endpoint coordinate fit alone does not guarantee velocity correction.

No conclusion about parameter-update response or survival through native MAR/DDPM sampling is available yet. Those remain essential before proposing correction distillation or any training experiment.

## Evidence snapshot

| Stage | Result | Scope |
|---|---|---|
| RD position decomposition | Supplied energies/cross terms reproduce exactly. At partial t=0, root-relative foot error rises while world-foot error falls and cancellation strengthens. | 256 per-motion summary, no matched vanilla training arm |
| RD velocity decomposition | At EMA +10k vs init, partial t=0 fixed B6 NLL improves by 153.9 nats (95% paired motion bootstrap CI −198.4 to −114.5); world-foot velocity error energy changes −6.42e−4 m²/s² (CI −8.65e−4 to −4.01e−4). Root-relative foot position RMSE worsens by 0.60 mm; its velocity RMSE improves by 2.56 mm/s. At all-mask t=0, local/world-foot velocity energy changes are not resolved. | 32-motion held-out/calibration screen, raw and EMA, five milestones |
| Direct coordinate proxy | 25% support-speed target reached on all eligible motions. Frozen-AE retention is 56.9% calibration and 54.3% held-out. | 24/8 split; one motion had no valid sticking transitions |
| Latent B6 optimization | C1/C2 achieve ~28–29% mean fixed-path speed reduction on seven eligible held-out motions; root-detached has lower root/non-contact displacement than unrestricted. | Exploratory 8-motion screen, 120 Adam steps |
| Arm-E target fitting | AE projection of target gives ~10% mean speed decrease from AE baseline; short C3/C4 optimization does not preserve the corrected speed residual. | Same 8 motions; no uncertainty claim |

## Decision

Do not launch training. Continue only with reversible parameter-update and mathematically valid sampler-intervention checks. If no candidate preserves the AE-projected local correction through a one-step native parameter update, correction distillation is not yet justified. If it survives an update but is erased by the sampler, a sampler-aware hypothesis may be tested offline before any persistent training.

The original Arm E artifacts were not located; the coordinate correction here is a reconstruction and cannot establish exact replication.
