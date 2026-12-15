# Execution report — gated Eq. 51 diagnostics

## Status

Completed and merged eight successful workers on `research/gated-physical-likelihood`. The script, worker-level numerical outputs, merged per-case results, paired summaries, reports, manifests, and execution logs are included in this directory. No training occurred, and no checkpoint was modified.

## Execution configuration

- Checkpoints: P0 and Arm A, resolved by the script from the existing checkpoint manifest.
- Estimators: one-step B and truncated sampled C.
- Parameters: raw and EMA.
- Seeds: 2026121801 and 2026121802.
- Panel: 12 matrix-analysis source motions; the script's configured calibration/holdout sets and two draws; MAR=18, CFG=4.5; sampled estimator K=3.
- Hardware: all four CUDA GPUs were used. The successful first-seed run used two workers per GPU. The seed-2 retry used one worker per GPU. GPU processes unrelated to this task were left running.

## Execution corrections

1. The supplied CLI accepts checkpoint labels (`P0`, `A`) through `--models`, not raw checkpoint file paths. Workers were run with those labels and the existing manifest resolved the checkpoint files.
2. A launcher typo (`-K`) was corrected to the supported `--K` option before successful execution. Neither issue changed the diagnostic design.
3. Four seed-2 workers encountered the script's actual `No valid masked tokens selected` error. For short sequences, the native mask sampler can select only padded tokens. The supplied script was minimally amended to retry that exact empty-mask case with deterministic mask resampling, bounded at 32 attempts. The source-motion selection and requested panel/draw counts were retained. Retry counts are recorded in each applicable row as `native_mask_retry`. Seed-2 successful workers have 200 matrix rows with one retry, and all other applicable rows report zero. Initial failed logs/manifests are retained under `logs/initial_failed_attempts/`; they were excluded from the merge.
4. The first attempts that failed on CLI syntax or labels did not perform diagnostic computation. Successful outputs came only from the final valid worker invocations.

No panel reduction, checkpoint substitution, or change to the analysis/statistical definitions was made. The retry affects only the otherwise-invalid native mask draw, and is disclosed for reproducibility.

## Output inventory

- `paired_contrasts.csv` and `paired_contrasts_summary.csv`: merged per-case and paired bootstrap results.
- `workers/`: full outputs and manifests for all eight successful worker runs.
- `logs/successful_workers/`, `logs/retried_workers/`, and `logs/initial_failed_attempts/`: worker stdout/stderr and manifests for provenance.
- `REPORT.md`, `merged_manifest.json`, and `EXECUTIVE_SUMMARY.md`.

The exact external worker artifacts remain at `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/gated_likelihood_diagnostics_20261215/`.
