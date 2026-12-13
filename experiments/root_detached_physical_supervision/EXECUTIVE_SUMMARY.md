# Executive summary — root-detached physical supervision

**Status:** preflight passed; training continues after resuming from the saved +1,000 checkpoint.

The single new arm starts from the official pretrained vanilla MARDM-DDPM-XL
EMA checkpoint, retains the original epsilon-prediction objective and frozen
AE, and adds only the existing B6 sticking-contact displacement NLL at native
diffusion endpoint index 0. The physical branch stops gradients through the
four decoded RIC root features while retaining local-foot gradients.

On two representative batches, the restricted physical feature gradient was
zero for root features and nonzero for local foot features. The unweighted
physical-to-diffusion parameter-gradient ratios were about 34,605 and 66,745;
the fixed weight `9.866765622197239e-7` targets a 5% median ratio. A reversible
two-motion AdamW sanity step produced small parameter and root-path changes,
and exact restoration checks passed. This does not establish training or
generation benefit.

Native endpoint reconstruction matched the repository epsilon-to-clean
formula (50-step cosine schedule, `alpha_bar[0]=0.9982524865`) within
`1.21e-6` maximum absolute error. Earlier PhysMARD findings are documented
with their lineage limitations; they are not matched controls for this arm.

A two-seed, 64-motion native-generation screen at +3,000 found no resolved
EMA changes in the B6 ankle/toe sticking-speed proxy, high-frequency jitter,
root–foot cancellation, penetration or root travel. The raw screen was mixed
and had higher distal-foot penetration. The screen uses an ankle/toe proxy
instead of posterior mesh support geometry and has no semantic evaluation.
See [`VALIDATION_3000_SCREENING.md`](VALIDATION_3000_SCREENING.md).

**Decision:** no foundation or supervision decision yet. Await training
milestones and matched held-out plus native-generation evaluation. See
[`ROOT_DETACHED_SUPERVISION_REPORT.md`](ROOT_DETACHED_SUPERVISION_REPORT.md).
