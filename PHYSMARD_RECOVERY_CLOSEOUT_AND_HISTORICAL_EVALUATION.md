# PhysMARD recovery closeout and historical evaluation

Date: 2026-12-03 (Asia/Seoul)

## Executive status

The original dirty checkout, November 12k runs, designated teacher and prior artifacts, 48k EMA initializer, and a staircase replay have been preserved under `/disk4/jaehoon/physmard_recovery_closeout_20261203/`. The isolated regression suite passed (26 tests). No model training was run and no canonical source files were modified during this recovery.

The Fatcat migration was started from a curated 951-file manifest (197,594,010,005 bytes; 91 checkpoint files). It remains incomplete: the last observed destination size was 32,689,643,904 bytes. Four independent resumable transfers were still running at report preparation. Do not treat this import as verified until every source and destination SHA256 agrees.

The new matched full-test evaluation of A/B/C/D and the 48k baseline did not complete in the available execution window. Four GPU evaluations were still in repeat zero, computing legacy multimodality batches. No new quality or physical-metric comparisons are claimed here. The evaluation design and current logs are preserved so it can be resumed; prior saved physical logs and the historical 48k quality result are reported separately below.

## Durable recovery inventory

Permanent root: `/disk4/jaehoon/physmard_recovery_closeout_20261203/`.

- `state_archive_20261203/` contains the Git bundle, staged and working-tree patches, source status, asset manifests, provenance, and tests. Its SHA256 manifest was checked successfully. Base commit: `eb7980ac7fd480612be330bd5b68bbb7d84c4639`; bundle SHA256: `43f18c63144ca12d5a6be693e200ef3c9d57e1413f3d679e3864fe73d3314b27`.
- `original_s3_runs/` contains the 64 files (94,242,333,916 file bytes) from the four November arms, including 3k/6k/9k/12k milestones, latest checkpoints and available logs/results. The four 12k EMA endpoint hashes were compared to source and matched.
- `teacher_provenance/` distinguishes the raw fixed-floor teacher (SHA256 `0665bd3b…4b2ebb`) from the packaged zero-floor multilevel B6 inference teacher (SHA256 `0a6b22e6…ced16f`), and preserves raw B6 source, reconstructed experiment evidence, and text contact prior. The packaged teacher was used for inference/replay.
- The 48k EMA initializer already resides durably at `/disk4/jaehoon/MARDM/analysis/xstart_pilot/runs/xstart_ext2/init_z0_48k_ema.tar` (SHA256 `494895cc…a9f44f`).
- `original_teacher_staircase_replay_20261203/` contains a ZIP-validated replay package with one-draw and eight-draw clips, metrics, and instructions. No smoothing, snapping, or floor adjustment was used.
- `validation/` contains the selected regression tests, evaluation harness, result record, and registry snapshot.

The November experiment arms all share a 48k EMA initialization and a single training seed. Their coefficients were A=0, B=`2.960429727238864e-7`, C=`8.881289181716591e-7`, D=`2.960429727238864e-6`. The original objective used direct-x0 MSE, uniform contact penalty, partial mask, shared sequence diffusion timestep, and original teacher supervision; no retraining was done for this report.

## Teacher replay findings

Eight-draw replay covered sequence IDs 005285 and 009035. Region switching occurred 17 and 22 times, respectively; support-level switches were zero in both. Inferred support floors were stable across draws. Raw ankle/toe motion and switching among contact regions explain visible jitter more than geometry-sampling variation. This replay is qualitative and is not a generated-motion benchmark.

For 005285, contact/air proportions were 0.832636/0.167364; ankle displacement was 19.64/21.51 mm per frame and toe displacement 16.73/17.76 mm per frame. These paired values are left-foot/right-foot means over frames, not mean/max. Stick speed mean/p95 was 0.02694/0.09788 m/s. For 009035, contact/air was 0.840346/0.159654; ankle displacement 16.98/18.63 mm and toe displacement 16.17/17.43 mm, again left/right means; stick speed mean/p95 0.03103/0.09351 m/s. Geometry point-coordinate standard deviation averaged about 1.3 mm, with maxima about 3.2 mm.

## Regression validation

The isolated-source command ran six focused test modules: xstart prediction, physics DDIM x0 sampling, physics weighting, teacher-forward partition, contact CVAE, and physics metrics. Result: **26 passed in 19.80 seconds; 17 warnings**. The isolated copy used a read-only HumanML3D data symlink; the canonical checkout remained untouched. The exact command and notes are in `private/experiments/recovery_closeout_20261203/historical_regression_tests.txt` and were copied to the permanent validation directory.

## Historical evaluation evidence (not a new matched comparison)

The recovered A/C/D physical logs for `physical_text_only` report:

| Arm | Penetration | Skating speed | Airborne ratio |
|---|---:|---:|---:|
| A | 0.007329 | 0.23786 m/s | 0.08775 |
| C | 0.001061 | 0.24304 m/s | 0.04995 |
| D | 0.000801 | 0.22875 m/s | 0.03276 |
| Recorded ground-truth reference | 0 | 0.10261 m/s | 0.07980 |

These are historical stored results, not a controlled paired rerun. B has no corresponding physical result in the recovered log. The 48k baseline has a historical one-repeat quality result: FID 0.484689, diversity 10.225099, retrieval top-1/2/3 0.473707/0.663362/0.764871, matching 3.388191, CLIP 0.629239. It must not be compared numerically to newly planned repeated estimates unless the same protocol and arrays are used.

## Incomplete matched evaluation protocol and current state

The isolated harness evaluates the full expanded HumanML3D test dataset: 4,640 items per repeat (145 batches × 32, `drop_last=True`), reset seed 3407 for paired item selection and lengths. Planned arms are 48k baseline and A/B/C/D EMA endpoints. Sampling: direct xstart, 18 DDIM steps, CFG 4.5, temperature 1, `ema_mardm`; multimodality uses 30 generated samples over the first three batches per repeat. The evaluator's historical default is 20 repeats. The closeout harness reduces this to three repeats to constrain cost, an explicit deviation; it is not a training-seed replication.

The legacy multimodality calculation dominates runtime. At the last check on 2026-12-03, A–D were still within repeat zero; GPU logs showed approximately 1–2 of 145 full-test batches completed per arm after roughly 20–35 minutes, with multimodality batches still in progress. No 48k run had started. This pace implies the planned five-arm evaluation will take multiple days. The four current isolated runs use GPUs 0–3; checkpoints and code are read-only source dependencies, with generated outputs directed to the recovery root. Earlier setup attempts stopped before metrics due to harness compatibility issues (NumPy capture requiring `.detach()` and the evaluator requiring the explicit model name). These were fixed only in the isolated harness; no metric from those attempts is used.

The physical-metric script is prepared but has not been run on new generated arrays. It compares identical captions and lengths across arms; checks joint-center floor penetration at 1/5/10/20 mm thresholds; measures teacher-inferred B6 support, height, pitch, clearance, and sliding; and reports motion speeds/amplitudes and caption strata. Mesh-level collision and generated-motion ground-truth stance agreement are unavailable: the proxy uses B6 heel/pad/tip support points and teacher-inferred stance. A synchronized 5×5 visual comparison has not been produced because no matched arrays exist yet.

## Fatcat research context and migration

The curated source list is at `private/experiments/recovery_closeout_20261203/fatcat_sources.tsv` and `.nul`; transfer worker lists and logs are adjacent. The 951 files span research reports, source snapshots, configs, results, diagnostics, selected experiments/checkpoints and evidence; they exclude broad datasets, credentials, and unrelated content. Checkpoints account for 197,181,056,080 bytes. Four disjoint, resumable rsync jobs use `--partial --append-verify`, no symlink traversal, and no deletion. The source is preserved unchanged. A final import claim requires all jobs to exit successfully, source/destination file counts and byte totals to match, and SHA256 manifests to agree. Current import is partial and unverified.

Fatcat experiments are methodologically relevant because they compare direct-z0 sequence-summed VLB and gradient scaling, uniform versus inverse-variance weighting, partial versus all-mask supervision, coupled versus independent noise draws, floor-reference choices, and optional Eq. 31. VLB was already explored on S3 in October; Fatcat applied it to direct-z0. November's MSE setup was stable with very small calibrated coefficients, so the recovered evidence does not establish that VLB is necessary. N2b all-mask results are diagnostic rather than validated outcomes.

## Decision and remaining work

Current evidence is not sufficient to claim a reliable physical-quality winner among A–D. The historical logs suggest lower penetration and airborne ratio at larger coefficients, while skating remains well above the stored ground-truth reference; this is descriptive and confounded by the old evaluation protocol. Raw-versus-EMA endpoints and 3k/6k/9k comparative quality were not evaluated in this recovery.

The smallest informative next experiment is paired A versus D with two training seeds (at least two), sharing initialization, data order, noise coupling, teacher and mask, with a short 3k/6k budget and full quality plus physical evaluation. Add C only if compute allows. This is a recommendation; no experiment has been launched.

To finish this recovery, resume the four logged rsync jobs to completion, hash-verify every imported file, update the registry and this report with final counts, then resume/complete the matched sampler study in a deliberate compute window, run the prepared physical analysis, and render synchronized clips from the matched arrays. Until those steps finish, treat the Fatcat import as partial and the new multi-arm evaluation as pending.
