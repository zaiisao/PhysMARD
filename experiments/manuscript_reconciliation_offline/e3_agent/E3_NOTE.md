# E3 saved contact intervention replay

Replayed the four saved validation cases in `evaluation_teacher_conditioned_dev256_v3`; no new generations were run. Inputs are the denormalized 67D physical motions from `contact_interventions.npz`, with existing P3 geometry and FFBS paths retained. The canonical 22-joint RIC recovery was used. Direct contrasts use the intersection of the saved `flat_stick`/`flat_slide` spans and remove one frame at each edge. The left foot's pad support point (point index 1) and identical per-transition weights are used for all plans/outputs. `E3_per_case.csv` includes the complete 3-model × 4-item × 5-output × 5-scoring-plan matrix; `E3_substitution_world.npz` contains aligned world joints, support points, lengths, geometry and paths.

The S2-B flat-slide minus flat-stick mean left-pad speed difference was 0.000218 m/s (4-motion bootstrap 95% interval 0.000142–0.000314); the height difference was 0.0000228 m (0.00000755–0.00003796). S2-A's speed contrast was −0.000023 m/s (interval crossed zero). Airborne minus natural left-pad height averaged −0.00771 m (−0.02316 to 0.000026); one case lowered by 0.0309 m. These small, mixed effects do not establish reliable contact-plan adherence. The four prompts are selected diagnostic examples, not a generalization sample.

The actual S2-B EMA `ContactConditioning` weights (checkpoint SHA-256 `20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57`) were loaded without modification. The adapter mean-pools four frame-state embeddings per side and latent token. Within-token frame permutations preserving each state's histogram changed contact tokens by at most `9.31e-10`. With the same M006109 caption, geometry, masked latent context and noisy latent, predicted-clean differences were at most `4.17e-7` at t=9 and `1.79e-7` at t=24; decoded-feature differences were at most `6.26e-4` and `3.10e-4`. A histogram-changing input altered a contact token by 0.00276 but had a small denoiser response on this probe. This confirms information loss in the pooling representation, not a causal explanation of native slipping or evidence that an order-preserving replacement would improve physical behavior.

Run commands from the repository root:

```sh
PYTHONPATH=. $PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e3_agent/replay.py
PYTHONPATH=. $PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e3_agent/summarize.py
PYTHONPATH=. $PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e3_agent/test_contact_pool_collision.py
```

The frozen model probe used GPU 2 (RTX A6000). The source contact arrays and P3 conditions are on `/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3/`.
