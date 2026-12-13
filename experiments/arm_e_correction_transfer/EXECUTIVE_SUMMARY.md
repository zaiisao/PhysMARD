# Executive summary

## Current answer

The earliest measured attenuation is at the frozen AE: it retains about 54% of the Arm-E-style 25% support-speed reduction on held-out motions. An AE-projected corrected target still yields an average 10% decrease relative to the ordinary AE baseline, so the decoder preserves a useful fraction but not the full direct-coordinate effect. The largest subsequent loss appears in latent search: ordinary B6 optimization and short target fitting do not align with the AE-reachable correction direction.

Short latent optimization of the fixed B6 likelihood reaches the target-scale speed improvement, but it does not reproduce the same coordinate correction and causes decoded collateral movement and bone changes. Root detachment reduces collateral root/non-contact displacement in this small screen but does not improve the correction alignment enough to establish transfer. Target fitting and the current output-preserving objective reach low foot-position residuals while worsening the support-speed metric. This shows that endpoint coordinate fit alone does not guarantee velocity correction.

Actual parameter-update responses now cover five calibration and five held-out motions. The projected-target AdamW update reduces target-foot RMSE by about 0.15 mm and 0.24 mm, respectively, while its root response is about 0.41 mm and 0.36 mm. Fixed-path B6 NLL falls by about 7.6/5.1 nats. These are sub-millimetre, root-coupled single updates, not evidence of a root-preserving correction. A four-motion/two-seed native MAR replay found timing dependence: late-stage correction reduced terminal fixed-path speed on all four motion-level averages (mean −0.0118 m/s), middle-stage effects were mixed, and the early mean was dominated by one large movement-suppression case (median −0.00084 m/s). This small panel does not support a sampling-window recommendation.

Matrix-free decoder products show that root detachment zeros direct root-feature response but does not isolate the feet from other decoded joints. The physical-gradient response has negative cosine with the desired correction on this panel. The AE-projected finite target is representable, but its linear tangent response is only moderately aligned.

## Evidence snapshot

| Stage | Result | Scope |
|---|---|---|
| RD position decomposition | Supplied energies/cross terms reproduce exactly. At partial t=0, root-relative foot error rises while world-foot error falls and cancellation strengthens. | 256 per-motion summary, no matched vanilla training arm |
| RD velocity decomposition | At EMA +10k vs init, partial t=0 fixed B6 NLL improves by 153.9 nats (95% paired motion bootstrap CI −198.4 to −114.5); world-foot velocity error energy changes −6.42e−4 m²/s² (CI −8.65e−4 to −4.01e−4). Root-relative foot position RMSE worsens by 0.60 mm; its velocity RMSE improves by 2.56 mm/s. At all-mask t=0, local/world-foot velocity energy changes are not resolved. | 32-motion held-out/calibration screen, raw and EMA, five milestones |
| Direct coordinate proxy | 25% support-speed target reached on all eligible motions. Frozen-AE retention is 56.9% calibration and 54.3% held-out. | 24/8 split; one motion had no valid sticking transitions |
| Latent B6 optimization | C1/C2 achieve ~28–29% mean fixed-path speed reduction on seven eligible held-out motions; root-detached has lower root/non-contact displacement than unrestricted. | Exploratory 8-motion screen, 120 Adam steps |
| Arm-E target fitting | AE projection of target gives ~10% mean speed decrease from AE baseline; short C3/C4 optimization does not preserve the corrected speed residual. | Same 8 motions; no uncertainty claim |
| Sampler survival | Four-motion/two-seed paired screen: late-stage correction lowers fixed-path speed on all four motion means (−0.0118 m/s average); middle is mixed; early mean is an outlier suppression case and its median is −0.00084 m/s. | Four prompts, two seeds, CFG=1, 18 MAR steps; exploratory |

## Decision

Do not launch training. The sampler screen narrows the failure mode: late injections can survive the remaining MAR steps on a small panel, but the evidence is too limited and includes major early-stage suppression and root/foot deviations. Root-coupled reversible parameter responses still do not justify correction distillation or another training run.

The original Arm E artifacts were not located; the coordinate correction here is a reconstruction and cannot establish exact replication.
