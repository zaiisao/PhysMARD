# Seen-source fixed-context replay

The replay completed on GPU 0, NVIDIA RTX A6000, with the existing MARDM
environment (`torch 2.2.0`). It scored raw/EMA checkpoints at 0, 100, 300,
and 1,000 updates for arms A, B, and C on 16 optimizer-history source IDs and
16 canonical-source-disjoint validation IDs. No model parameters were changed,
no training or generation was run, and the test partition was not accessed.

The first run exposed an avoidable script inefficiency: a multi-gigabyte
checkpoint SHA-256 was recomputed for every per-motion result row. That run
was interrupted before producing scored rows. The script was minimally
corrected to compute the digest once per checkpoint and reuse it. The fixed
contexts were reused. No scientific definitions, models, panel, or checkpoint
weights changed.

`manifest.json` records seeds, exact selected IDs, source-key mapping,
checkpoint hashes, normalization/checkpoint provenance, and the limitation
that original per-update crops and stochastic contexts were not saved.
`fixed_curve_per_motion.csv` contains the scored observations and
`paired_contrasts.csv` contains 10,000-replicate source-ID bootstrap intervals.
