# PhysMARD historical development evaluation

**Status (2026-12-03):** The fixed 256-item HumanML3D validation evaluation is complete. The justified 1,024-item extension and the four-shard Fatcat migration are still running; their final metrics and all-951-file checksum verification are therefore pending. No training was launched. This report does not treat historical test-set results as development evidence.

## Executive summary

The 256-item development panel shows a clear quality–physics trade-off. Stronger physics supervision reduced B6-inferred joint-center penetration, while progressively reducing airborne motion and foot height, most noticeably for walking, running, jumping, and dancing. D (r1.0) has the lowest average penetration rate, but also the lowest airborne posterior and substantially lower foot-height percentiles than the recorded validation motions. Its worst single penetration is the largest of the five models. Lower airborne fraction is not evidence of better physical behavior by itself.

The current development result is diagnostic. The expanded 1,024-item panel was launched because of the substantial pattern at 256 items; no legacy multimodality calculation is included. No result from the historical test-set run was used to choose physics coefficients or change the method.

## Recovery, migration, and preservation

### Fatcat migration

The source manifest contains 951 files totaling 197,594,010,005 bytes. Four original disjoint rsync shards were resumed, with no duplicate workers and no deletion option. Throughput fluctuates with the file mix; recent worker progress is recorded in `/disk3/jaehoon/physmard_recovery_closeout_20261203/manifests/rsync_transfer_worker{0..3}.log`. At the latest check the workers were still transferring. `/disk3` had approximately 460 GiB free, leaving headroom for generated arrays and later experiments. The earlier 35,207,274,880-byte, 84-file partial import on `/disk4` was retained; a verified copy was made before resuming on `/disk3` because `/disk4` had insufficient useful headroom.

**Final status is pending:** source/destination file counts, byte totals, and SHA-256 comparisons for all 951 files must be recorded after rsync completes. Until that check finishes, the migration is not declared complete or checksum-verified. Live status and worker logs are in the experiment registry and the artifact directory.

### Checkpoint, source, and teacher preservation

The original dirty checkout, four November 12k arms and their intermediate checkpoints, original 48k EMA initializer, raw and packaged B6 teachers, and original S3 motion data remain preserved in their registered locations. The packaged B6 inference teacher and original S3 motion data were used for the development physical evaluation. No checkpoint was replaced, no canonical source was changed for this evaluation, and no training was run. Evaluation scripts and their isolated compatibility fixes are under `private/experiments/recovery_closeout_20261203/`.

## Evaluation-set provenance and historical exposure

The recovery task’s four legacy A–D evaluators loaded `HumanML3D/test.txt` and began evaluation. They had exited before the revised instruction to stop them, so none were killed at that point. Their logs are preserved and marked as historical test-set exposure; no completed generated test arrays were found. The test partition has therefore been accessed and is not described as untouched. No test-set evaluation has been run for this development evaluation, and none is authorized during this development phase.

The recovered legacy evaluator hardcodes `test.txt`. Earlier November A/C/D physical metrics and 48k quality metrics lack split manifests and are treated as potentially test-exposed historical descriptions, not development evidence. Staircase sequences 005285 and 009035 are train IDs. The staircase replay is retained as a separate teacher-recovery artifact.

## Fixed validation panels and generation protocol

### Initial panel (256 items)

The immutable manifest is [`dev_panel_256.json`](private/experiments/recovery_closeout_20261203/dev_panel_256.json), SHA-256 `0b4c4b012b6f9f606f65a8eb0b976e877fe5b118235e6dfd266fe08903fe12d0`. It was built solely from `HumanML3D/val.txt` (split SHA-256 `effa9e866f7c2bd3e5bb518600f95a5fd780a2dcf72c3cdb1e0caf5c93051e17`; 1,460 source IDs and 1,530 eligible caption/full-or-tagged entries). There are 256 caption/motion entries and 247 distinct motion IDs because some source motions have multiple caption-tagged crops. Strata are walking 48, running 40, jumping 40, dancing 40, deliberate foot lift 32, stationary 24, and other 32. Captions, lengths, crop starts, IDs, and paired seeds were fixed before generation; no generated output was selected by reference similarity or quality.

### Generation and reuse

Five models were evaluated: original 48k EMA initializer; A control 12k EMA; B r0.1 12k EMA; C r0.3 12k EMA; D r1.0 12k EMA. All used direct-xstart sampling, 18 DDIM steps, CFG 4.5, temperature 1, and batch size 8. Multimodality was disabled. RNG was reset per paired batch, using the same ordered IDs, captions, lengths, and batch seed across arms, so initial noise and later draws are paired wherever the sampler call sequence permits.

Each model’s complete 256 generated motions were saved once and reused for quality metrics, physical metrics, and visual review. Recorded validation references were also saved. Generated arrays and metadata live under `/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/`. Arrays have shape 256×196×67 in evaluator-normalized motion space, with lengths, captions, IDs, categories, and panel indices. Quality and physical results are in `dev_quality_summary.json` and `dev_physical_results.json` in the same evaluation-assets directory.

### Expanded panel (1,024 items)

Expansion was justified by the large observed contact/airtime difference. [`dev_panel_1024.json`](private/experiments/recovery_closeout_20261203/dev_panel_1024.json) is a fixed HumanML3D validation-only manifest, SHA-256 `149ad3530eb742ec8644ec722c86e45c66e0788b47fae1dcdbc0768a092496ac`. Its first 256 entries exactly match the initial manifest; the first 256 recorded reference values are reused. Full-panel strata are walking 286, running 53, jumping 76, dancing 40, deliberate foot lift 43, stationary 105, and other 421. Counts reflect eligible validation entries and deterministic remaining-item sampling rather than artificial balancing.

At the latest report update the 48k, A, B, and C extension jobs remained active, at approximately 41/96, 49/96, 39/96, and 42/96 batches respectively (each batch has eight items; job log denominators include all 128 batches in the full panel). D and subsequent metric reuse are pending. No 1,024-item result is claimed here. The expansion worker logs and saved partial state must be checked before merging; the original 256 arrays remain intact.

## Runtime profile and harness optimization

The first legacy multimodality-heavy batches were not used to extrapolate runtime. Multimodality is disabled for this diagnostic. The observed 256-item profile (seconds; initial jobs ran concurrently, so per-model generation times include differing GPU contention) was:

| Model | Generation total | Generation/batch | AE decode total | Evaluator embedding total |
|---|---:|---:|---:|---:|
| 48k EMA | 453.1 | 14.16 | 0.118 | 0.823 |
| A control | 572.1 | 17.88 | 0.156 | 0.990 |
| B r0.1 | 612.6 | 19.14 | 0.163 | 1.064 |
| C r0.3 | 439.7 | 13.74 | 0.118 | 0.806 |
| D r1.0 | 441.6 | 13.80 | 0.118 | 0.808 |

The generation timer covers `model.generate`, including attached text-contact sampling. AE decode and evaluator embedding are timed separately. Physical evaluation is timed separately in the saved profile: B6 inference took approximately 1.6–1.94 seconds per model; physical metric computation approximately 1.9–2.0 seconds per model. Peak generation torch allocation was about 2.1 GiB (reserved about 2.64 GiB); B6 physical inference peaked around 84.5 MiB. Four host RTX A6000 GPUs (48 GiB each), driver 550.90.07, and MARDM Python/PyTorch 2.2.0 with CUDA available were verified before GPU work. GPU use was near 95–100% during concurrent generation; observed memory was roughly 2.9–5.3 GiB per card. Per-process disk I/O counters and GPU utilization samples are retained with the run artifacts; exact aggregate disk read/write rates are not yet summarized.

Safe efficiency measures used were paired batch generation, batching the evaluator calls, and reusing the saved generated motions for all metrics. The legacy packed text encoder requires captions sorted by token length within each batch; this ordering and the per-batch RNG reset are applied consistently across models. No sampling algorithm or metric definition was changed. Further batching or caching should be adopted only after checking that draw order and numerical outputs remain equivalent.

## Generation quality (256-item development diagnostic)

FID is a small-panel development diagnostic and is not a standard full-dataset benchmark score. Metrics below use saved generated arrays. R-precision is top-1/top-2/top-3.

| Model | Diagnostic FID ↓ | R-precision ↑ | Matching distance ↓ | Diversity | CLIP alignment ↑ |
|---|---:|---:|---:|---:|---:|
| 48k EMA | 0.8101 | 0.7695 / 0.9531 / 0.9805 | 3.0541 | 9.3264 | 0.6560 |
| A control | 1.2049 | 0.7734 / 0.9258 / 0.9570 | 3.1417 | 9.0770 | 0.6632 |
| B r0.1 | 1.1955 | 0.7578 / 0.9219 / 0.9570 | 3.2287 | 9.3654 | 0.6601 |
| C r0.3 | 1.5011 | 0.7539 / 0.8867 / 0.9492 | 3.2524 | 9.4735 | 0.6576 |
| D r1.0 | 2.1674 | 0.7539 / 0.9023 / 0.9609 | 3.3328 | 9.4892 | 0.6540 |

This panel suggests degradation in FID and matching distance with the stronger arms, while R-precision and CLIP do not move monotonically. Motion-level paired uncertainty is reported in `paired_motion_cluster_bootstrap.json` (5,000 motion-ID cluster resamples, 247 clusters). For D versus the initializer, matching distance rose by 0.264 (95% percentile interval 0.079–0.451); many R-precision and CLIP paired intervals overlap zero. These intervals describe panel motion sampling, not independent training seeds or generation-seed replication.

## Physical quality (256-item panel)

Penetration is computed for four ankle/toe joint centers relative to Y=0, not mesh collision. “Rate” is the fraction of evaluated joint-frames deeper than 1 mm. B6 air/contact quantities are teacher-derived proxies, not ground-truth labels. See `dev_physical_results.json` for full distributions, per-motion records, thresholds, velocity metrics, and profiles.

| Model | Joint penetration rate >1 mm | Mean depth (mm) | Max depth (mm) | Rate >5 mm | Rate >10 mm | Rate >20 mm | B6 air posterior |
|---|---:|---:|---:|---:|---:|---:|---:|
| 48k EMA | 0.01643 | 0.1094 | 77.44 | 0.00697 | 0.00271 | 0.00082 | 0.2758 |
| A control | 0.01563 | 0.0921 | 65.25 | 0.00556 | 0.00219 | 0.00061 | 0.2130 |
| B r0.1 | 0.00377 | 0.0306 | 66.73 | 0.00196 | 0.00093 | 0.00025 | 0.1661 |
| C r0.3 | 0.00329 | 0.0290 | 60.25 | 0.00183 | 0.00097 | 0.00033 | 0.1437 |
| D r1.0 | 0.00218 | 0.0180 | **94.87** | 0.00112 | 0.00052 | 0.00018 | 0.1107 |

The decreasing average rate and depth coexist with rare large outliers: D has the largest maximum depth. Recorded validation references had zero joint-center penetration under this floor convention; this is a geometric baseline, not a claim that all reference motion is physically perfect. Under the MAP B6 active-support proxy, plantar penetration was zero for every arm, while inactive-proxy penetration was about 32–39%; this proxy behavior should not be read as a mesh-based contact result.

The physical summary also saves plantar proxy penetration, contact-height adherence, pitch adherence, persistent sticking velocity, foot skating, airborne fraction, near-floor fraction, foot clearance, motion amplitude, and root/joint velocity distributions. These mixed geometric and teacher-derived measures should be interpreted with the definitions and per-motion records in the JSON, not collapsed into one “physical quality” score.

Motion-ID cluster bootstrap for D versus 48k estimated a penetration-rate difference of −0.01497 (95% interval −0.01789 to −0.01207), mean penetration depth difference −0.0999 mm (−0.126 to −0.0758), teacher-air difference −0.1737 (−0.1913 to −0.1559), both-feet-air difference −0.0877 (−0.1059 to −0.0708), and foot-height p95 difference −0.0938 m (−0.1119 to −0.0772). These quantify variation across sampled motion IDs only; they do not replicate training or generation seeds.

## Caption-stratified airborne and contact analysis

The table gives, per caption stratum: B6 airborne posterior / fraction of frames with both feet airborne / raw ankle-toe foot-height 95th percentile (m) / root vertical range (m) / joint-center mean penetration (mm). These are panel summaries; the accompanying per-motion JSON supports inspection of intervals and distributions.

| Stratum | Model | Air posterior | Both feet airborne | Foot-height p95 (m) | Root vertical range (m) | Mean penetration (mm) |
|---|---|---:|---:|---:|---:|---:|
| Walking | 48k | .301 | .078 | .229 | .161 | .0363 |
| Walking | A / B / C / D | .237 / .185 / .142 / .090 | .071 / .054 / .033 / .017 | .175 / .161 / .146 / .122 | .112 / .105 / .100 / .083 | .0351 / .0043 / .0056 / .0029 |
| Walking | Reference | .327 | .137 | .254 | .168 | 0 |
| Running | 48k | .460 | .230 | .320 | .229 | .0951 |
| Running | A / B / C / D | .322 / .249 / .237 / .204 | .115 / .061 / .060 / .060 | .263 / .239 / .226 / .213 | .213 / .206 / .201 / .200 | .0671 / .0362 / .0486 / .0327 |
| Running | Reference | .318 | .122 | .328 | .231 | 0 |
| Jumping | 48k | .397 | .278 | .375 | .543 | .2009 |
| Jumping | A / B / C / D | .300 / .244 / .209 / .160 | .190 / .155 / .136 / .103 | .314 / .299 / .281 / .245 | .474 / .477 / .456 / .442 | .1704 / .0881 / .0609 / .0564 |
| Jumping | Reference | .246 | .158 | .371 | .497 | 0 |
| Dancing | 48k | .241 | .063 | .193 | .181 | .1955 |
| Dancing | A / B / C / D | .203 / .153 / .127 / .089 | .048 / .026 / .020 / .012 | .175 / .164 / .152 / .129 | .165 / .158 / .152 / .142 | .181 / .0675 / .0560 / .0291 |
| Dancing | Reference | .176 | .039 | .219 | .172 | 0 |
| Deliberate foot lift | 48k | .305 | .123 | .517 | .330 | .1079 |
| Deliberate foot lift | A / B / C / D | .276 / .224 / .207 / .182 | .094 / .076 / .076 / .066 | .509 / .493 / .469 / .439 | .310 / .303 / .300 / .293 | .0902 / .0412 / .0562 / .0203 |
| Deliberate foot lift | Reference | .269 | .078 | .529 | .265 | 0 |
| Stationary | 48k | .138 | .080 | .202 | .237 | .1177 |
| Stationary | A / B / C / D | .081 / .074 / .074 / .070 | .051 / .049 / .053 / .052 | .183 / .180 / .172 / .161 | .224 / .213 / .213 / .203 | .1131 / .0089 / .0044 / .0038 |
| Stationary | Reference | .030 | .002 | .101 | .150 | 0 |

The pattern supports the concern that stronger contact enforcement can suppress legitimate airtime. D’s walking air posterior is 0.090 versus 0.327 for the reference, and its foot-height p95 is 0.122 m versus 0.254 m. For jumping the corresponding values are 0.160 versus 0.246 and 0.245 m versus 0.371 m. Deliberate foot-lift height remains higher than the other strata but still declines across the physics-trained arms. Stationary reference motions are naturally close to the floor, so low airborne fraction there is not comparable to jumping. Reduced airborne fraction is not automatically beneficial.

## Intermediate checkpoints and raw/EMA comparison

The existing 3k, 6k, 9k, and 12k checkpoints are preserved. The requested first pass compares all four 12k EMA endpoints to the original initializer. This 256-item panel already shows marked airtime suppression by later/stronger supervision, but it cannot determine when the effect emerges, whether text alignment declines monotonically, or whether raw and EMA weights trade off differently. The targeted intermediate-checkpoint comparison is therefore still outstanding, not inferred from endpoints. After the 1,024-item results, prioritize the smallest informative set: D at 3k/6k/9k to locate the onset; one lower-supervision arm at an earlier milestone only if it changes the interpretation; and raw-versus-EMA at a checkpoint only if saved raw weights and logs support an apples-to-apples comparison. No checkpoint is to be recreated by training.

## Visual review and staircase teacher replay

The synchronized 20 fps fixed-camera validation clips are packaged at `/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/visual_review_development_panel.zip`. Four pre-registered examples cover walking, jumping, deliberate foot lift, and stationary motion. Each clip synchronizes all five generated models with its recorded validation motion using a common camera, world floor Y=0, and no smoothing or foot snapping. Example selection was fixed by the panel order, not output ranking. The clip manifest records captions and motion IDs.

The existing eight-draw original-teacher staircase replay is available at `/disk4/jaehoon/physmard_recovery_closeout_20261203/original_teacher_staircase_replay_20261203/original_teacher_staircase_replays.zip`. Its saved paired ankle/toe displacement values are **left-foot and right-foot mean per-frame displacement**, not mean/max. That axis interpretation follows the replay’s saved computation: average across time separately for each foot. The ZIP passed archive validation. No further teacher reconstruction, retraining, or extensive annotation was performed.

## Limitations and remaining closeout work

- The 256 panel is a development diagnostic; FID is not a standard full-dataset benchmark. The 1,024-item run is underway and its results are absent here.
- The 256 panel has 247 unique motion IDs because of caption-tagged crops. Cluster uncertainty uses source motion IDs, not training seeds.
- The B6 air/contact outputs are learned teacher proxies; floor-joint penetration uses joint centers and is not mesh collision. Proxy contact can be miscalibrated.
- Paired random noise is maintained where sampler execution permits; model-specific execution paths may consume subsequent stochastic draws differently.
- Runtime differs under concurrent GPU load. Disk I/O counters and utilization traces are retained, but aggregate bandwidth and precise GPU utilization summaries remain to be finalized.
- All-file migration verification for 951 paths is outstanding while the four rsync workers run. No completion or SHA-256 success is claimed yet.
- Intermediate checkpoint and raw/EMA analyses are outstanding.
- Test-set exposure occurred in the historical recovery evaluators; do not describe that partition as untouched.

## Recommended next controlled training experiment

Do not begin another run until the 1,024-item matched evaluation and targeted milestone analysis identify a useful operating point. If the current trade-off persists, the next experiment should be a single controlled continuation from the best balanced existing checkpoint, changing only the contact/physics supervision strength or schedule while holding data, sampler, optimizer, and seed fixed. Pre-register validation metrics that reward penetration reduction while constraining caption alignment, motion amplitude, and category-specific airborne/foot-lift behavior. Compare against the existing frozen checkpoints on the same development panel; use a separate untouched evaluation partition only after model and method selection is complete and explicitly authorized. This is a recommendation only; no training was launched.

## Artifact index

- Report: `PHYSMARD_HISTORICAL_DEV_EVALUATION.md`.
- Experiment registry: [`experiment_registry.json`](private/experiments/recovery_closeout_20261203/experiment_registry.json).
- Historical exposure audit: [`test_set_exposure_audit.md`](private/experiments/recovery_closeout_20261203/test_set_exposure_audit.md).
- 256/1,024 panel manifests: [`dev_panel_256.json`](private/experiments/recovery_closeout_20261203/dev_panel_256.json), [`dev_panel_1024.json`](private/experiments/recovery_closeout_20261203/dev_panel_1024.json).
- Quality, physical, bootstrap, GPU, I/O, transfer, and generated arrays: `/disk3/jaehoon/physmard_recovery_closeout_20261203/`.
- Staircase replay ZIP: `/disk4/jaehoon/physmard_recovery_closeout_20261203/original_teacher_staircase_replay_20261203/original_teacher_staircase_replays.zip`.
