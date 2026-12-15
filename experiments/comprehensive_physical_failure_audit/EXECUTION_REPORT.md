# Execution report — interim

## Scope completed

The branch contains three completed evidence stages so far: synthetic support-pivot semantics, fixed-path gradients on saved P0 EMA generation, and offline reconciliation of the completed 128-motion target-feasibility workers. This update adds a paired P3 posterior-corruption response study and provenance analysis. No training or optimizer step was performed.

## Runtime and devices

- Python environment: `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python`, PyTorch 2.2.0.
- Restricted-shell `nvidia-smi` initially failed and `/dev/nvidia*` was not visible. The escalated host check found four NVIDIA RTX A6000 GPUs. CUDA was available in the MARDM environment with four visible devices when run through the authorized host path.
- The posterior-corruption run used GPU 0. At the device check, GPU 0 showed 339 MiB allocated, GPU 1 14,925 MiB, and GPU 3 24,726 MiB. No unrelated process was interrupted.

## Posterior corruption run

Command:

```bash
CUDA_VISIBLE_DEVICES=0 /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u \
  experiments/comprehensive_physical_failure_audit/posterior_corruption_response.py \
  --device cuda:0 --motions 32 \
  --output experiments/comprehensive_physical_failure_audit/results/posterior_corruption
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  experiments/comprehensive_physical_failure_audit/summarize_posterior_corruption.py
```

- Split: HumanML3D validation only. 32 unique underlying source IDs, with exact dataset keys and captions preserved in the manifest.
- Conditions: unmodified, rigid root translation drift at 0.06 and 0.15 m/s, 5 mm 3 Hz rigid root jitter, 0.20 rad accumulated heading drift, and 30 mm rigid vertical translation.
- Routes: recorded motion and frozen AE reconstruction.
- Posterior: P3 update-64 checkpoint `25d8a73120d5f2ddde2803337bc1755ac56d3a2d0418b63b2b8e550288cd81b7`; two common-random-number geometry samples per source/condition.
- Outputs: 1,536 posterior rows, 768 physical geometry rows, 230 paired/absolute summary records, report, manifest, and figure.

## GT/corruption directional landscape

Command:

```bash
CUDA_VISIBLE_DEVICES=0 /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u \
  experiments/comprehensive_physical_failure_audit/gt_directional_loss_landscape.py \
  --device cuda:0 --motions 32 \
  --output experiments/comprehensive_physical_failure_audit/results/gt_directional_landscape
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  experiments/comprehensive_physical_failure_audit/summarize_gt_directional_landscape.py
```

- The same 32 validation source IDs, caption keys, and lengths were reused. GT and AE-reconstruction routes were evaluated under the same six conditions.
- Baseline P3 q-mean geometry, soft P3 state marginals, and one baseline FFBS path were held fixed across each corruption pair. B6 and P3 measurement NLLs were evaluated under the same P3-derived geometry and marginals. Eq.51 was evaluated under the fixed sampled path.
- 3,840 per-motion/objective records and 1,272 source-bootstrap metric summaries were produced, with 10,000 resamples. The run used GPU 0. No weights or optimizer states were changed.
- A paired geometry check across the five rigid corruption conditions found maximum knee–ankle length change `5.96e-8 m` for both GT and AE routes. Mean root-travel increases under the two drift conditions were `0.137 m` and `0.492 m`.
- A one-motion smoke run completed before the full panel. It caught no further execution errors.

## Corrections during execution

The first output-aggregation attempts exposed indexing and output-axis mistakes and did not complete. Those were corrected before any results were accepted. A further direct coordinate check found that changing only RIC root-height channel 3 moves the root joint but not the non-root joint heights under `recover_from_ric`. The accepted vertical condition changes root height and every non-root RIC joint-Y channel, and asserts the recovered ankle rises by exactly 30 mm. The initial incomplete/correctness-invalid outputs were overwritten by the accepted run.

## Important limitation

P3's source posterior fit descends from a run that used a confirmed cross-batch `path_log_prob` indexing defect with weak-path weight 10 for 64 updates. The P3 continuation itself used weak-path weight zero. The accepted robustness results describe the saved P3 checkpoint, with that ancestry disclosed, and do not establish a causal effect on generator behavior.

## Still in progress

The final synthesis and required reports remain incomplete. Pending high-priority work includes matched GT-versus-corrupted direct gradient/loss response, reversible native-versus-physics parameter updates, and correction propagation localization. No complete causal attribution should be inferred from the interim summary.
