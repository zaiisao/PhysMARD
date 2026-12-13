# Root-detached physical supervision — progress report

## Executive finding so far

The implementation preflight passed on the official pretrained vanilla
MARDM-DDPM-XL EMA checkpoint. The physical branch has an unchanged forward
likelihood and zero direct gradient into the four decoded RIC root features
(yaw increment, horizontal translation increments, and root height), while
finite nonzero gradients reach local foot features and the denoiser through
the frozen autoencoder. The native epsilon-prediction diffusion loss remains
the repository implementation. Training is the next stage; no claim about
learned or generated-motion improvement is supported yet.

The preflight found that the unweighted endpoint likelihood has a very large
parameter-gradient norm relative to the native diffusion loss. A single
conservative weight, `9.866765622197239e-7`, was selected from two
representative batches so the median weighted restricted physical gradient
norm is 5% of the diffusion gradient norm. This is a calibration decision,
not an optimized weight.

## Implemented intervention

`objective.py` calls the original `MARDM.forward_loss` unchanged. It takes the
native Transformer sequence/mask, predicts epsilon for selected latent tokens
at native DDPM index 0, converts epsilon to clean latent using
`alphas_cumprod[0]`, and decodes with frozen AE weights. The physical branch
uses the established B6 posterior geometry and coherent bilateral contact
path sampled from each clean reference. Paths and geometry are fixed while
computing the NLL. Sticking support-point horizontal displacement is measured
in metres per frame; the pooled Gaussian variance and normalization term are
retained. The endpoint likelihood is included on every training batch, with
sampling probability and Monte Carlo weight both one.

At the RIC-to-world boundary only the physical branch detaches features 0–3.
Thus its direct gradient is stopped through integrated root translation,
accumulated heading, and root height. Local relative joint coordinates remain
differentiable. The base diffusion loss is not detached or modified. This
feature-level restriction does not prevent shared parameter updates from
changing future root predictions; training and evaluation must measure that.

## Preflight observations

See [`results/preflight.json`](results/preflight.json) and
[`results/endpoint_formula_check.json`](results/endpoint_formula_check.json)
for full values.

| Quantity | Batch 0 | Batch 1 |
|---|---:|---:|
| Native diffusion gradient L2 | 0.1814 | 0.1315 |
| Unrestricted physical gradient L2 | 6,784 | 9,244 |
| Root-detached physical gradient L2 | 6,278 | 8,780 |
| Restricted/data gradient cosine | 0.156 | 0.0096 |
| Restricted root-feature gradient | 0 | 0 |
| Restricted local-foot feature gradient | 37,591 | 52,582 |
| Contact episodes / transitions | 7 / 297 | 16 / 494 |

The similarity of restricted and unrestricted parameter-gradient magnitudes
shows why zero direct feature gradient is not equivalent to freezing shared
network outputs. A reversible actual AdamW update with the selected weight
reduced the measured fixed-path NLL by about 7.44 nats in the two-motion
sanity batch. Relative parameter RMS displacement was `5.54e-5`; root path
length changed by approximately `5e-6 m`, and whole-body reconstruction RMSE
changed from about `0.007788 m` to `0.007735 m`. Model parameters, buffers,
optimizer state, and RNG were restored exactly. This is only an implementation
sanity check, not evidence of statistical benefit.

The endpoint formula check used the native cosine schedule with 50 training
timesteps and `alpha_bar[0]=0.9982524864661346`; the implementation formula
matched repository `pred_xstart` within `1.21e-6` maximum absolute error.

## Provenance and historical evidence

Checkpoint identities, SHA-256 values, model/data configuration and runtime
are in [`manifests/provenance.json`](manifests/provenance.json). The selected
base is repository `main` at `eb7980a`, with contact conditioning disabled.
The original official checkpoint contains raw and EMA weights; the EMA is
copied identically into the trainable model and new EMA shadow at update zero.
The fine-tuning optimizer is intentionally fresh because no compatible
original optimizer state is part of the initialization protocol.

[`EXPERIMENTAL_HISTORY_REVIEW.md`](EXPERIMENTAL_HISTORY_REVIEW.md) records
which previous results were found in artifacts and which are historical
claims without located raw outputs. Prior direct-z0 and Stage 6/E3 runs are
not treated as matched controls: they differ in parameterization, ancestry,
optimizer and/or training budget. The raw Arm E coordinate-level artifacts
mentioned in the motivation were not located in the reviewed branches, so
their reported result is attributed to the supplied research history rather
than independently reproduced here.

## Status and decision gate

The experiment is configured for updates 0, 300, 1,000, 3,000 and 10,000.
The +300 and +1,000 checkpoints are saved. A fixed-panel +1,000 generation
screen and a two-seed raw/EMA +3,000 generation screen are complete; see
[`VALIDATION_1000_SCREENING.md`](VALIDATION_1000_SCREENING.md) and
[`VALIDATION_3000_SCREENING.md`](VALIDATION_3000_SCREENING.md). The initial
trainer process stopped after update 1,716 without a later checkpoint. Its
full log was preserved, and exact continuation restarted from +1,000; the
uncheckpointed 1,001–1,716 updates were replayed. The current process is
continuing toward +10,000.

Early EMA native-generation differences at +3,000 are small and unresolved;
the raw screen is mixed and includes higher distal-foot penetration. No
semantic metrics or matched held-out denoising reconstruction evaluation has
been run yet. The scientific question—whether root-detached supervision
improves native root–limb coordination without suppressing movement—remains
open, and these screens do not support a recommendation.
