# PhysMARD manuscript baseline and preflight

**Historical snapshot; superseded by [`PHYSMARD_SCHEME2_GENERATOR_PILOT.md`](PHYSMARD_SCHEME2_GENERATOR_PILOT.md).** This file records an earlier preparation-only state and is not a current execution/status report. Its manuscript comparison was based on the superseded 27-page draft and contained incorrect claims about representation and residual equations. The authoritative 82-page manuscript specifies native 67D HumanML3D RIC, Y-up coordinates, and the four-coordinate Eq. (51) residual in Eqs. (51)–(56); 67D RIC is not an approximation to an older 69D FK representation. The live integration, gradient preflight, and authorized generator pilot are reported in the linked current report. Historical test-set exposure remains documented below; this task did not access the test partition.

## Executive findings

The complete 256-item HumanML3D validation panel shows improved average joint-center penetration with stronger November physics supervision, accompanied by lower B6-inferred airborne occupancy and lower foot-height percentiles. The trade-off is clear enough to motivate controlled study but does not show that the strongest model is better overall. Model D has the lowest average joint-center penetration rate and the largest single-motion penetration depth. These 256-item findings are development diagnostics only.

The requested human review packages are ready:

- [Blinded orthographic representative review package](private/experiments/recovery_closeout_20261203/validation_artifacts/PHYSMARD_BLINDED_MOTION_REVIEW_ORTHOGRAPHIC.zip): supersedes the original oblique-camera archive with 48 synchronized videos (six focused examples × 4 fixed orthographic views × 2 speeds), with one synchronized panel per model to prevent overlap, scoring sheet, captions, README, and the unchanged separate answer key.
- [Metrics-selected penetration failure review](private/experiments/recovery_closeout_20261203/validation_artifacts/PHYSMARD_FAILURE_CASES.zip): five synchronized clips selected by saved 256-panel penetration statistics. This is intentionally failure-enriched and separate from the representative package.

Both archives passed ZIP integrity checks. The representative identities remain in its separate answer-key file. No generated output was changed for either review.

## Evaluation provenance and test-set exposure

All new panel work uses `HumanML3D/val.txt`. The immutable 256 manifest SHA-256 is `0b4c4b012b6f9f606f65a8eb0b976e877fe5b118235e6dfd266fe08903fe12d0`; the 1,024 manifest SHA-256 is `149ad3530eb742ec8644ec722c86e45c66e0788b47fae1dcdbc0768a092496ac`. The larger panel retains the exact first 256 entries. The five merged 1,024 arrays are in `private/experiments/recovery_closeout_20261203/*_generated_dev_panel_1024.npz`; each was assembled from its original 256 array plus the saved 768-item extension. No generation was repeated during merge.

The recovery's four legacy A–D evaluator processes accessed `HumanML3D/test.txt`, loaded the dataset, and began evaluation before they had exited. Logs are preserved and labeled as historical exposure. No resulting test metrics or arrays were used to select coefficients or change the method. The test partition is not untouched, and no further test evaluation is authorized during this development phase. Earlier November physical reports and 48k quality results lack split manifests and remain potentially test-exposed historical descriptions, not development evidence.

## Completed 256-item five-model comparison

Models are original 48k EMA and November A/B/C/D 12k EMA. Generations used direct xstart, 18 DDIM steps, CFG 4.5, temperature 1, batch size 8, and no legacy multimodality. Each saved generated array was reused for quality, physics and visualization. Paired seeds match noise where the sampler call sequences permit it. The FID values below are small-panel development diagnostics, not standard full-dataset benchmark scores.

| Model | Diagnostic FID ↓ | R-precision top1 / top2 / top3 ↑ | Matching distance ↓ | Diversity | CLIP alignment ↑ |
|---|---:|---:|---:|---:|---:|
| Original 48k EMA | 0.8101 | 0.7695 / 0.9531 / 0.9805 | 3.0541 | 9.3264 | 0.6560 |
| A control | 1.2049 | 0.7734 / 0.9258 / 0.9570 | 3.1417 | 9.0770 | 0.6632 |
| B r0.1 | 1.1955 | 0.7578 / 0.9219 / 0.9570 | 3.2287 | 9.3654 | 0.6601 |
| C r0.3 | 1.5011 | 0.7539 / 0.8867 / 0.9492 | 3.2524 | 9.4735 | 0.6576 |
| D r1.0 | 2.1674 | 0.7539 / 0.9023 / 0.9609 | 3.3328 | 9.4892 | 0.6540 |

### Physical comparison

Joint penetration uses four ankle/toe joint centers relative to Y=0; it is not mesh collision. Contact/air quantities from B6 are learned teacher proxies. The full per-motion and distribution artifact is `validation_artifacts/dev_physical_results.json`.

| Model | Joint penetration >1 mm | Mean depth (mm) | Max depth (mm) | >5 mm | >10 mm | >20 mm | B6 airborne posterior |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 48k EMA | 0.01643 | 0.1094 | 77.44 | 0.00697 | 0.00271 | 0.00082 | 0.2758 |
| A control | 0.01563 | 0.0921 | 65.25 | 0.00556 | 0.00219 | 0.00061 | 0.2130 |
| B r0.1 | 0.00377 | 0.0306 | 66.73 | 0.00196 | 0.00093 | 0.00025 | 0.1661 |
| C r0.3 | 0.00329 | 0.0290 | 60.25 | 0.00183 | 0.00097 | 0.00033 | 0.1437 |
| D r1.0 | 0.00218 | 0.0180 | **94.87** | 0.00112 | 0.00052 | 0.00018 | 0.1107 |

Reference joint-center penetration is zero under this floor convention. MAP B6 active-support proxy penetration is zero by construction for every arm; inactive-proxy penetration is 32–39%, so this is not a surface-collision result. Historical physical metrics are retained in the JSON and kept distinct from new and teacher-derived quantities.

Motion-ID cluster bootstrap (5,000 resamples, 247 source-motion clusters) found D minus 48k penetration-rate difference −0.01497 (95% percentile interval −0.01789 to −0.01207), mean-depth difference −0.0999 mm (−0.126 to −0.0758), and B6 airborne difference −0.1737 (−0.1913 to −0.1559). These intervals describe motion sampling; they are not training-seed replication. Per-caption strata include walking, running, jumping, dancing, deliberate foot lift, stationary and other; detailed records are in the JSON.

| Stratum | Airborne: 48k | A | B | C | D | Reference |
|---|---:|---:|---:|---:|---:|---:|
| Walking | 0.301 | 0.237 | 0.185 | 0.142 | 0.090 | 0.327 |
| Running | 0.460 | 0.322 | 0.249 | 0.237 | 0.204 | 0.318 |
| Jumping | 0.397 | 0.300 | 0.244 | 0.209 | 0.160 | 0.246 |
| Dancing | 0.241 | 0.203 | 0.153 | 0.127 | 0.089 | 0.176 |
| Deliberate foot lift | 0.305 | 0.276 | 0.224 | 0.207 | 0.182 | 0.269 |
| Stationary | 0.138 | 0.081 | 0.074 | 0.074 | 0.070 | 0.030 |

Lower airborne occupancy is not automatically an improvement. In walking, D's mean foot-height p95 is 0.122 m versus 0.254 m for reference; in jumping it is 0.245 m versus 0.371 m. This supports concern about suppressed legitimate lift. The failure package supplies separate severe-penetration examples.

### 1,024-item status

All five saved extensions (indices 256–1023) completed; the 1,024 arrays are merged in this workspace and include the untouched original 256 prefixes. Final quality metrics (including FID, R-precision, matching, diversity and CLIP), 1,024 physical metrics and paired uncertainty are **not computed**. The attempt to merge back into the permanent disk3 artifact root failed with `OSError: [Errno 30] Read-only file system`. I do not report extension-only quality values as full-panel results.

The permanent panel contains walking 286, running 53, jumping 76, dancing 40, deliberate lift 43, stationary 105, other 421. The initial 256 remains a useful focused diagnostic; the 1,024 five-model comparison is the immediate unfinished analysis.

## Runtime and evaluation harness

Legacy multimodality was disabled. The earlier 256 profiles separate generation, AE decoding, evaluator embedding, B6 inference and physical metric calculation. Generation under concurrent GPU load varied roughly 440–613 seconds per model at 256; AE decode and evaluator embedding each took about 0.1–1.1 seconds. At 1,024, the completed D extension reports 1,312.8 seconds generation for 768 items (1.709 seconds/item), 0.329 seconds AE decode and 2.334 seconds evaluator embedding. That is a per-arm profile, not a total-project runtime extrapolation. Peak allocated GPU memory was 2.11 GB and reserved 2.64 GB on an RTX A6000; GPU and per-process disk-I/O traces are preserved. The generation timer includes model generation and contact sampling. No new sampling or metric definition was substituted.

Efficient reuse used fixed ordered batches and paired RNG resets, batched evaluator calls, and saved motion arrays. No legacy multimodality run was added. The current analysis container could not rerun final 1,024 metrics: `nvidia-smi` returned “couldn't communicate with the NVIDIA driver”; the project MARDM Python environment reported PyTorch 2.2.0, `torch.cuda.is_available() == False`, and zero visible CUDA devices. `/disk3` and `/disk4` were mounted read-only. No CPU fallback was attempted for GPU-required metrics.

## Contact-prior conditioning diagnostic

A bounded 16-caption validation paired inference diagnostic was attempted with A 12k EMA, original B6 geometry, identical geometry and sampler seed, and teacher-path versus text-prior-path contact conditions. It failed before producing outputs because the decoder returned `[B,T,67]` while the denormalization code expected `[B,67,T]` (`RuntimeError: tensor size 196 must match 67`). No results are available and no contact-path conclusion can be drawn. This implementation uses a text-only prior (`log_probs(text_embedding)`), not the manuscript's geometry-conditioned `p(s|m,g)`; the proposed comparison would have diagnosed this existing implementation, not validated manuscript Eq. (48). No prior retraining occurred.

## Corrected authoritative manuscript scope

The authoritative local PDF is the 82-page `Phys_Informed_Variatioal_MDM.pdf`. The earlier 27-page draft's 69D FK representation and Eq. (9) residual are superseded and do not describe the manuscript baseline. The current project uses the manuscript's native 67D HumanML3D RIC/Y-up representation and canonical four-coordinate Eq. (51) residual; the executable training path calls that residual. The physical objective uses the specified Eq. (110)/(111) variance convention and staged weighting. Direct-z0 remains a deliberate compatibility adaptation.

Current implementation details, verified all-50-step preflight results, remaining adaptations (including P3's zero weak-label likelihood with weak-state Markov initialization), and current pilot results are maintained only in [`PHYSMARD_SCHEME2_GENERATOR_PILOT.md`](PHYSMARD_SCHEME2_GENERATOR_PILOT.md). Do not use the preparation-state statements that follow in this archived snapshot to describe current code, training authorization, or GPU availability.

## Checkpoints and experiment status at this snapshot

The existing 3k/6k/9k/12k November checkpoints were preserved. At the time this snapshot was written, the 256 endpoint comparison did not include earlier milestones or raw-versus-EMA analysis. The former proposed pilot plan below has since been superseded by the authorized, matched S2-A/S2-B experiment documented in the linked current report.

## Fatcat migration and remaining blockers

The source manifest contains 951 files totaling 197,594,010,005 bytes. Four original disjoint rsync transfers were left running; no duplicate workers were launched or killed. `/disk3` previously had ample reported free space, and generated arrays remain on that destination. However, in this execution container `/disk3` is mounted `ro`; the active worker state could not be freshly verified from this shell. No final source/destination count, per-file SHA-256 comparison or permanent registry closeout is available. The transfer remains unverified and incomplete from the perspective of this report. Do not treat all 951 files as migrated until the original transfer host resumes visibility, all workers exit cleanly, and source/destination path/count/byte/SHA-256 comparisons match.

Other remaining blockers:

- Compute final five-model 1,024 quality, physical and paired-motion uncertainty results using merged saved arrays (no regeneration).
- Correct and rerun the 16-item contact diagnostic on GPU; retain the finding that its current prior lacks geometry input.
- Run the all-50 gradient/mask/frozen-gradient preflight before naming a numerical coefficient.
- Verify completed 951-file migration and update the permanent registry on the writable transfer host.
- Evaluate only a justified subset of existing 3k/6k/9k and raw/EMA checkpoints after the endpoint 1,024 evidence is available.
- Ask for human scoring of the blinded representative package before committing to training.

The no-training statement in this archived snapshot applied only at its original date. A later user instruction authorized the bounded S2-A/S2-B generator pilot. The current continuation has not accessed the test partition; historical exposure remains as stated above.

## Artifact index

- Report: `PHYSMARD_MANUSCRIPT_BASELINE_PREFLIGHT.md`.
- Representative blinded review: `private/experiments/recovery_closeout_20261203/validation_artifacts/PHYSMARD_BLINDED_MOTION_REVIEW.zip`.
- Severe penetration review: `private/experiments/recovery_closeout_20261203/validation_artifacts/PHYSMARD_FAILURE_CASES.zip`.
- Five merged 1,024 arrays: `private/experiments/recovery_closeout_20261203/*_generated_dev_panel_1024.npz`.
- 256 metrics and source assets: `private/experiments/recovery_closeout_20261203/validation_artifacts/`.
- Registry: `private/experiments/recovery_closeout_20261203/experiment_registry.json`.
- Panel manifests: `private/experiments/recovery_closeout_20261203/dev_panel_256.json` and `dev_panel_1024.json`.
