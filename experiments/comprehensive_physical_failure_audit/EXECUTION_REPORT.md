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

## Completed evidence and remaining gaps

The campaign includes accepted source-gradient landscapes, a reversible P0 AdamW response, P3 corruption/reassignment and corrected-indexing fit comparisons, support-pivot semantics, fixed-intent coordinate/AE oracle correction, and a full saved-panel latent trust-region evaluation with paired semantic and physical metrics. Companion synthesis files now cover gradient interaction, propagation localization, oracle feasibility, posterior robustness, the hypothesis matrix, history reconciliation, and next steps.

A CPU-only post-hoc policy replay was run with:

```bash
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  experiments/comprehensive_physical_failure_audit/guarded_latent_correction.py \
  --input experiments/comprehensive_physical_failure_audit/results/oracle_support_ik/latent_trust_region_panel320 \
  --output /tmp/guarded_latent_correction
```

It reuses all 320 saved per-motion metrics and performs no model inference. Acceptance required a nonzero selected correction, recorded feasibility, and at least 5% fixed-path support-speed reduction. It retained 216/320 cases and fell back on 104. The bootstrap resampled source IDs 10,000 times, preserving paired seeds and plans. Outputs are `guarded_per_motion.csv`, `guarded_source_bootstrap.csv`, and `guarded_summary.json` under the panel320 results. Since support speed determines acceptance, its reduction is an operational selection measure, not independent validation. The threshold is a replay of the already reported 5% practical marker, not an independently tuned optimum.

The focused P3 HMM correctness regression was rerun without writing into the read-only worktree:

```bash
PYTHONDONTWRITEBYTECODE=1 /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -m pytest \
  -q -p no:cacheprovider --basetemp=/tmp/physmard-audit-pytest \
  experiments/comprehensive_physical_failure_audit/tests/test_contact_chain_enumeration.py
```

Result: **2 passed** in 1.61 seconds.

### Explicitly incomplete

- No second independent generation panel was available for external validation of the guarded policy.
- The initial campaign had no native sampler correction-survival intervention. This gap is now partly closed by the complete-MAR-boundary injection in `SAMPLER_CORRECTION_SURVIVAL_REPORT.md`; incomplete-token states were deliberately not decoded as complete motions. The screen uses a fixed-path metric for both candidate selection and evaluation and is not independent validation.
- The corrected posterior fit is only 64 updates, has compressed uncertainty, and does not establish a production replacement or downstream generator effect.
- The reversible parameter studies are one-step and small-panel. They do not establish that a multi-update learning rule is impossible.
- No persistent training was launched because the actual-AdamW teacher gate failed.
- Posterior-geometry draw reliability is now measured on 32 validation source motions × GT/AE routes × eight geometry draws. The results and float64 gradient-identity regression are in `results/p3_geometry_gradient_reliability/`. This does not cover gradients through posterior geometry inference or denoiser parameters.
- The GT perturbation suite covers root drift/jitter, heading, vertical alignment, selected local corruption, and pivot semantics, but not every proposed phase, geometry, or anatomically constrained limb perturbation.
- A complete module-by-module denoiser parameter-gradient decomposition was not completed. Thus the exact point among gradient aggregation, AdamW preconditioning, and shared parameterization is not fully isolated. The separate MAR-boundary intervention shows late correction can influence final sampled outputs, but does not establish sampler gradients or learned correction.

## P3 geometry-gradient reliability diagnostic (2026-12-16)

- GPU/environment check: host `nvidia-smi` listed four RTX A6000 devices. GPU 0 had 339 MiB used and 0% utilization; GPUs 1 and 3 remained occupied and were not disturbed. MARDM environment PyTorch 2.2.0 reported CUDA available with four devices. The diagnostic used GPU 0 only.
- Command: `CUDA_VISIBLE_DEVICES=0 /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u experiments/comprehensive_physical_failure_audit/p3_geometry_gradient_reliability.py --device cuda:0 --motions 32 --draws 8 --bootstrap 5000`.
- Result: complete, 32 validation sources, 8 q(g|x) geometry draws, GT and frozen-AE feature routes, 5,000 source-bootstrap replicates. No training, optimizer step, or test-partition access.
- GT fixed-posterior-marginal gradients had mean pairwise cosine 0.99277 (95% CI [0.98942, 0.99537]), split-half cosine 0.99836 ([0.99765, 0.99892]), and norm CV 0.01110. AE results were 0.98957 ([0.97902, 0.99629]), 0.99794 ([0.99600, 0.99910]), and 0.01535. Exact state-marginal scores gave effectively identical draw reliability.
- At each geometry draw's posterior base point, fixed-marginal and exact state-marginal feature gradients had mean cosine above 0.9999999. Float32 relative L2 discrepancy averaged 0.000345 for GT and 0.000306 for AE, with maxima 0.00219 and 0.00191. This is recorded as a finite-precision diagnostic, not a mathematical mismatch. A new float64 long-chain identity regression passed at 1e-10.
- Focused regression command covering independent Eq.51 physical-coordinate parity and HMM enumeration/gradient identity: `PYTHONDONTWRITEBYTECODE=1 .../python -m pytest -q -p no:cacheprovider .../test_eq51_manuscript_parity.py .../test_contact_chain_enumeration.py`; result: 4 passed.
- Interpretation: posterior geometry draw noise is unlikely to be the main source of local gradient-direction instability on this panel. Calibration, intent, decoder/network transfer, and generalization remain distinct open issues.

## Native sampler correction-survival follow-up (2026-12-16)

- Executed on GPU 0 with the MARDM Python environment. Other GPU processes were left untouched.
- A five-motion/one-seed smoke screen achieved exact native-vs-instrumented parity and accepted 7/15 boundary interventions. The expanded panel selected 16 validation motions spanning five categories and ran two seeds at MAR boundaries 4, 9, and 14, producing 96 paired branches with exact forward parity (`max abs = 0`).
- The guarded intervention accepted 29/96 branches. Across all attempted branches, terminal fixed-path support-speed change averaged `−0.0113 m/s`, source-cluster 95% CI `[−0.0169, −0.0064]`; the stage-14 mean was `−0.0261 m/s`, CI `[−0.0374, −0.0157]`. The same metric is used for acceptance and evaluation. Root-travel change was small/unresolved; swing speed decreased `0.00628 m/s` on average with source-bootstrap CI `[−0.00973, −0.00336]`. Treat this as a transfer mechanism screen with a movement-preservation caution, not independent physical validation.
- Numerical results, generated paired motions, manifest, analysis code, and interpretation are under `results/sampler_correction_survival/` and `SAMPLER_CORRECTION_SURVIVAL_REPORT.md`.
- A disjoint-source follow-up used 20 unique canonical source IDs, two additional seeds, and the same three MAR boundaries. It again had exact native parity. A duplicate `M`-prefixed motion ID was detected in the first panel selection and replaced by a distinct dancing source before aggregation. The state-independent near-ground speed delta was `−0.00274 m/s` (95% source-cluster CI `[−0.00515,−0.00060]`) overall and `−0.00487 m/s` (`[−0.00759,−0.00237]`) on the requested left interval; the opposite-foot interval CI crossed zero. Swing speed changed by `−0.00258 m/s` (`[−0.00461,−0.00090]`, about 0.28% of baseline), while root travel and pose amplitude were unresolved. See `results/sampler_correction_survival_disjoint/` and the follow-up section in `SAMPLER_CORRECTION_SURVIVAL_REPORT.md`.
- Oracle conditions cover known-state synthetic cases and inferred/conditioned paths on GT and generated motions, but no independent verified human contact annotations were available to establish state accuracy on the generated panel.

No result here supports a claim that the learned generator has solved physical coordination. The best current remedy is an inference-time candidate whose generalization remains to be verified.
