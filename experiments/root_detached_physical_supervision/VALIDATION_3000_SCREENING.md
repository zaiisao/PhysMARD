# +3,000 simultaneous native-generation screen

## Evaluation setup

The fixed 64-motion development panel was generated with both raw and EMA
weights at +3,000, using paired seeds 712046 and 712047. Sampling used native
MAR=18, CFG=4.5 and temperature 1. Inference ran on GPU 3 while the Arm RD
trainer continued on GPU 1. Shared step-zero EMA generations were produced
with the same seeds. Generated tensors remain under
`/disk4/jaehoon/MARDM/root_detached_physical_supervision/generations/`;
hashes and paths are in `results/validation_3000/manifest.json`.

The physical scorer reports B6 posterior states, but its support-trajectory
speed uses ankle joints for pad/forefoot states and toe joints for toe-tip
states. It is an ankle/toe proxy, not the full posterior mesh support-point
geometry. Other trajectory measures are B6-independent. This screen does not
include FID, R-Precision, CLIP or human motion review.

## Paired EMA results

Contrasts are +3,000 EMA minus the shared initializer. Both seeds are retained
within each source-motion cluster for the bootstrap. A negative sticking
speed, jitter, penetration or near-floor-speed change is directionally lower;
confidence intervals spanning zero do not establish a difference.

| Metric | Change | 95% source-motion-cluster CI |
|---|---:|---:|
| B6-weighted ankle/toe proxy speed (m/s) | -0.0083 | [-0.0402, 0.0157] |
| B6 sticking probability | -0.00234 | [-0.00630, 0.00180] |
| B6-weighted root–foot cancellation efficiency | +0.0085 | [-0.0132, 0.0335] |
| High-frequency foot jitter RMS (m) | -0.00131 | [-0.00520, 0.00101] |
| Root travel (m) | +0.0322 | [-0.0704, 0.1346] |
| Root speed (m/s) | +0.00955 | [-0.00606, 0.0255] |
| Near-floor ankle/toe proxy speed (m/s) | -0.0125 | [-0.0492, 0.0155] |
| Distal-foot joint penetration below 5 mm | -0.00017 | [-0.00093, 0.00048] |
| Root-relative pose amplitude RMS (m) | +0.00043 | [-0.00018, 0.00121] |

All listed EMA intervals include zero. There is no resolved early physical
benefit or evidence of movement suppression in this screen.

Raw weights showed larger between-seed variability. Averaged over the two
paired seeds, raw generations had lower B6 ankle/toe proxy speed by about
0.047 m/s (95% CI [-0.110, 0.001]), but also higher distal-foot joint
penetration below 5 mm by 0.00179 (95% CI [0.00077, 0.00286]) and slightly
higher root-relative pose amplitude by 0.00122 m (95% CI [0.00032, 0.00212]).
This mixed raw-only screening pattern is not a success signal and requires
larger, multi-seed EMA evaluation.

## Interpretation and training status

At +3,000, the primary EMA comparison does not yet show improved B6 proxy
sticking speed, jitter, or root–foot cancellation. The raw checkpoint has a
mixed signal with more distal-foot penetration. These are screening metrics,
not a decision gate: 64 motions and two seeds are limited, and no semantic
quality metrics were included. Arm RD training continues through +10,000
unless the original severe-instability criteria are met.

Full per-motion metrics, all one-seed paired contrast tables, and the
two-seed motion-cluster bootstrap summary are under
`results/validation_3000/`.
