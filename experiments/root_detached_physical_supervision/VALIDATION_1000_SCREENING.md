# +1,000 native validation screen

## Setup

The shared step-zero initializer and Arm RD EMA checkpoint at +1,000 were
generated on the same fixed first 64 motions from
`dev_panel_256.json`, using seed 712046, MAR=18, CFG=4.5, and temperature 1.
The decoded HumanML3D arrays are retained on server storage; compact per-motion
records and summaries are under `results/validation_1000/`.

The evaluator reports B6 state probabilities, but its support-trajectory
velocity proxy uses ankle joints for pad/forefoot states and toe joints for
toe-tip states. It does not recover posterior mesh support geometry. Other
reported trajectory quantities are B6-independent. This is one seed and a
64-motion screen; semantic metrics were not run, so no generation-quality
conclusion is available.

## Paired results

The contrasts below are baseline minus +1,000, clustered bootstrap confidence
intervals over the 64 panel motion IDs. Thus a negative value means the +1,000
checkpoint is larger.

| Metric | Step 0 mean | +1,000 mean | Step 0 minus +1,000, 95% CI |
|---|---:|---:|---:|
| Root travel (m) | 3.510 | 3.587 | [-0.154, -0.014] |
| Root speed (m/s) | 0.503 | 0.514 | [-0.0218, -0.0018] |
| High-frequency foot jitter RMS (m) | 0.04699 | 0.04727 | [-0.00083, 0.00026] |
| B6 sticking probability | 0.08463 | 0.08316 | [-0.00331, 0.00660] |
| B6-weighted ankle/toe proxy speed (m/s) | 0.12746 | 0.12988 | [-0.01252, 0.00594] |
| B6-weighted root–foot cancellation efficiency | 0.7061 | 0.7086 | [-0.0167, 0.0111] |
| Near-floor foot speed (m/s) | 0.4134 | 0.4359 | [-0.0521, -0.0039] |
| Distal-foot joint penetration below 5 mm | 0.00395 | 0.00383 | [-0.00114, 0.00127] |
| Root-relative pose amplitude RMS (m) | 0.30740 | 0.30750 | [-0.00034, 0.00017] |

The confidence intervals for sticking speed, cancellation, jitter, contact
probability, penetration and pose amplitude include zero change. Root travel
and mean root speed increased modestly at +1,000; near-floor ankle/toe proxy
speed also increased. These early results do not show improved contact
coordination, nor do they indicate movement suppression. They are too early
and too small-panel to decide the intervention.

## Training interruption and continuation

The first detached trainer process ended after logging update 1,716 without a
corresponding checkpoint or captured exception. Its full log was preserved on
server storage. The authoritative log was retained through the complete
+1,000 checkpoint, and training was restarted from that checkpoint, including
optimizer, sampler, and RNG state. Updates after +1,000 are therefore being
replayed; the uncheckpointed parameters from the first process were not used.
See `results/training_interruption.json` for the run record.
