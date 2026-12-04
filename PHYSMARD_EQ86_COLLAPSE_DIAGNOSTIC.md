# PhysMARD Eq. (86) posterior collapse diagnosis and Scheme 2 status

**Status:** This file records the corrected posterior-factorial diagnosis. Its P0–P3 findings remain historical results, not the completed generator-stage report. Subsequent P3-linked integration and the all-50 preflight are complete; S2-A is currently training on the development training split. See `PHYSMARD_SCHEME2_GENERATOR_PILOT.md` for the consolidated current results when complete. P3 remains a provisional label-free posterior adaptation, not an exact Eq. (86) fit; weak states initialized its Markov prior. No test partition has been accessed.

## Execution and preservation

Work continued on `research/manuscript-baseline`. The prior failed checkpoint, original B6 teacher, source data, and all experiment outputs were read-only. The old checkpoint SHA-256 is `e6e379b6193cac89855473d17ec1e480eaf70cfad938cdd946151d5c15769473`. The recovered B6 checkpoint remains unchanged (SHA-256 `0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f`). No test files or test partition were accessed.

The host has four RTX A6000 GPUs. Elevated execution confirmed NVIDIA driver 550.90.07; the project environment `/disk3/anaconda3/envs/yoon_sd/bin/python` reports PyTorch 2.1.2+cu121, CUDA 12.1, and working CUDA. GPU 0 was used for this work. GPUs 2 and 3 had unrelated active jobs and were left untouched; GPU 1 was not needed. The `/disk3` volume had approximately 317 GB free at the start. The sandbox-only probe did not expose device nodes, but authorized host execution did; the earlier “GPU unavailable” report was incorrect.

Artifacts are under `/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/`. The original fit and all failed attempts remain preserved. No checkpoint or dataset was overwritten.

## Root cause and old-result validity

The old posterior endpoint must not be resumed or interpreted as an Eq. (86) result.

1. `ManuscriptContactPosterior.path_log_prob` used advanced indexing with a batch slice and paired state-index vectors. PyTorch produced a `[B,B]` score matrix, so each weak contact path was scored against every chain's potentials. The intended operation pairs path `b` only with potentials `b`. It now uses explicit batch indices. A regression test covers the pairing.
2. `fit_manuscript_posterior.evaluate` averaged each batch's values and then divided again by total sequence count. This underreported per-sequence validation terms by the batch size (16 in the old run). It now sums row values and divides once by the total row count.

Consequently, old weak-path NLL, `-log Z`, KL, combined objective, and the old checkpoint's causal interpretation are invalid for the stated objective. The old train loss of 126,374 is also based on the cross-example weak-path objective. This corrects the earlier report's inference that the original run had established weak-path domination: the reported scalar values did not correctly represent the intended batched objective.

Other audited mechanics: frame and transition terms are summed across each valid sequence, padded positions are masked, Gaussian normalizers are included, and four reparameterized geometry draws are used. Weak labels are rebuilt each batch from the fixed anatomical mean buffer, not from the drifting posterior. Positive Cholesky initialization is valid. The validation scan covered 37,468 foot-frames; ankle-to-toe lengths were 0.14338–0.14942 m, with no zero-length frames. One frame had a very small perpendicular direction norm (minimum 0.00508); a rare large-derivative risk remains because there is no denominator epsilon, but it is not established as the collapse cause. Anatomical initialization has nonzero flat-pitch denominators; no branch-crossing mechanism was established for the corrected run.

## Corrected matched P0–P3 diagnostic

The factorial reused the same 512 training and 128 validation IDs, source initialization, cached text embeddings, data order, four geometry draws, optimizer (AdamW, learning rate `2e-4`, weight decay `1e-4`), gradient clip 5, and 64-update budget. It evaluated updates 1, 8, 16, 32, and 64, plus initialization. Five common geometry-noise re-evaluation replicates were run per checkpoint. These repeats quantify geometry-noise Monte Carlo variability, not independent training-seed replication.

| Arm | Geometry population | Weak-path weight | Update-64 validation result |
|---|---|---:|---|
| P0 | Trainable | 10 | `-log Z` -156.35; KL 62.11; weak NLL 3361.39; sampled geometry ordering valid 0.1%; population mean valid 9% |
| P1 | Frozen anatomical | 10 | `-log Z` -210.14; KL 499.19; weak NLL 3512.29; sampled and mean geometry ordering valid 100% |
| P2 | Trainable | 0 | `-log Z` -304.31; KL 6.26; weak NLL 3982.40 (diagnostic only); sampled/mean ordering valid 100% |
| P3 | Frozen anatomical | 0 | `-log Z` -298.29; KL 6.13; weak NLL 3981.78 (diagnostic only); sampled/mean ordering valid 100% |

`-log Z` more negative indicates better measurement compatibility. At initialization it was about -258.00, KL 0, weak NLL 3838.94. Common-noise repeat SDs were small for the selected P3 endpoint (about 0.1 for `-log Z`, 0.1 for KL, and 0.75 for weak NLL). P0 variation was larger; the table reports repeat means.

The corrected gradient diagnostics confirm that multiplying the weak-path term by 10 makes its gradients dominate early optimization. At update 1 in P0, global pre-clip gradient norm was 66,220 and the clip scale was `7.55e-5`; the physical-tolerance group alone had weak-term gradient norm 6,633 before multiplication, while the posterior mean and covariance heads had weak-term norms 192 and 212. At update 8, P0 global pre-clip norm was 96,718 with scale `5.17e-5`. The actual whole-model parameter displacement was 0.029 at update 1 and 0.244 by update 8. In the zero-weak-weight arms, update-1 global norms were about 297 (clip scale 0.0168), and update-8 norms about 404 (scale about 0.0123). Thus clipping limits step magnitude but cannot correct the weak term's direction. At update 8, P0 weak-vs-measurement gradient cosine was negative in the geometry transformer (-0.732), posterior mean head (-0.211), covariance head (-0.155), contact prior (-0.229), and physical tolerances (-0.365).

At P0 update 11, the worst per-example objective was 476,094 (motion `clip010051`, right foot, 160 frames), including weak-path NLL 47,590. The P0 90th percentile objective was 102,829 versus median 4,751. This identifies sequence-summed outliers as a substantial additional driver. P0 geometry became invalid; P1 demonstrates that freezing the population does not rescue the weak-weight-10 posterior, which develops KL 499 and severe posterior displacement. With `omega_weak=0`, P2/P3 retain valid geometry and much better measurement compatibility; P2 and P3 are nearly identical, so training the geometry population was not needed for this diagnostic.

**Interpretation:** in the corrected implementation, the weak-label term is the principal destabilizing factor. Removing the population anchor aggravates physical invalidity, but the anchor alone does not make `omega_weak=10` viable. The original failure was also confounded by the indexing defect and double reduction. The corrected results do not justify changing thresholds or adding geometry regularizers.

## Selected posterior and contact diagnostics

P3 (`omega_weak=0`, frozen anatomical geometry population) is selected as a provisional **label-free adaptation**, not as the manuscript's Eq. (86) weak-supervised fit. At update 64, left/right posterior geometry means remained close to the anatomical means: coefficient RMS shifts were 0.0575 and 0.0299. All sampled posterior geometry passed heel–pad–toe ordering on the evaluation panel. The P3 measurement compatibility improved to -298.29 from -258.00 at initialization, with KL 6.13. P3 is thus a usable bounded source for the next staged experiment, subject to the limitations below.

P3 contact-state occupancy was `[0.1457, 0.6576, 0.0335, 0.0318, 0.0310, 0.0799, 0.0206]`; transition frequency was 0.131 per frame. Mean durations by state were approximately `[9.11, 32.44, 1.00, 16.46, 1.00, 5.61, 1.01]` frames. Compared with the original recovered teacher run in fixed-floor mode on the same validation clips, B6 occupancy was `[0.1729, 0.5584, 0.0405, 0.0630, 0.0278, 0.0714, 0.0660]`, transition frequency 0.107, and durations `[10.03, 26.07, 2.64, 6.29, 2.28, 4.97, 2.88]`. B6 is a diagnostic reference, not ground truth. P3 shows longer flat/forefoot sticking segments and one-frame sliding states; it does not simply reproduce B6.

The fixed-floor B6 versus P0–P3 geometry overlay is saved at `geometry_overlay.png` in the factorial directory; detailed per-foot geometry, covariance, ordering, contact-state, and B6 summaries are in `geometry_and_b6_reference.json`.

## Eq. (45) sensitivity and Eq. (129) prior

A validation-only, one-M-step Eq. (45) sensitivity calculation used five paired geometry-noise draws, without changing or saving a posterior checkpoint. The current P3 airborne tolerance was mean 0.1012 m and SD 0.0597 m. Responsibility-weighted validation calibration would move these to mean 0.1824 m and SD 0.2236 m. In this sensitivity calculation, airborne occupancy fell from 0.1457 to 0.1195 and transitions rose from 0.1313 to 0.1543 per frame; measured compatibility changed from -298.29 to -430.83. This is a meaningful semantic shift, and the occupancy moves farther from B6's diagnostic value. Eq. (45) is therefore recorded but not applied. This is not evidence that B6 is correct; it is a reason to retain explicit calibration identity and inspect lift behavior before choosing it.

The frozen P3 posterior's marginals were cached for 256 training and 64 validation geometry-draw records (four draws per motion), then used to fit the separate `GeometryContactPrior` for 30 epochs (AdamW, `1e-3`, batch size 32). Best validation expected negative log prior was about 39.79 nats per motion; posterior chain entropy was about 8.92 and posterior-to-prior KL about 30.87 nats per motion (about 0.272 expected negative log prior per foot-frame). The fit completed, but the KL is material and should be treated as a posterior-to-deployment approximation, not evidence of a close match. The fitted prior has one text/geometry-conditioned transition matrix per foot and is time-homogeneous; any manuscript claim requiring a richer time-varying transition model remains a discrepancy.

P3, the Eq. (129) prior, and Eq. (45) artifacts:

- P3 checkpoint: `/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt`.
- Prior best checkpoint and manifest: `/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/eq129_p3_adaptation_v2/geometry_contact_prior_best.pt` and `manifest.json`.
- Prior history and frozen marginals are in that same directory; cached marginals are retained, not regenerated at fitting time.
- Eq. (45) sensitivity: `/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/eq45_p3_one_step_calibration.json`.
- Five-replicate matched posterior evaluation: `/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/paired_eval_5rep/paired_noise_re_evaluation.json`.

## Generator-stage status (updated 2026-12-04)

The authoritative 82-page manuscript specifies native 67D HumanML3D RIC coordinates and Y-up world coordinates. The active executable generator calls the canonical four-coordinate Eq. (51) residual in `models/PhysMARD.py`; no older 69D FK or Eq. (9) residual is used. This is native representation fidelity, not an approximation to the superseded 27-page draft.

P3-linked training now loads the SHA-bound frozen posterior, draws reparameterized geometry and an exact FFBS contact path for each recorded motion, and supplies the same `(g,s)` to contact conditioning and Eq. (51). It uses P3's exact frozen calibration, inverse-variance Eq. (110), and the full-mask auxiliary pass. Initialization and zero-output projections, the independent residual reference, masks, separate noise draws, decoder gradients, and frozen posterior/decoder parameters passed the integrated preflight. All 50 timesteps are included. The GPU0-less sandbox probe is not evidence about host GPU availability; the project environment was verified on an RTX A6000.

The selected coefficient is `c_PIDM=9.906140756756081e-11`, from the prespecified rule `0.05 / max_t (||grad[R/(2 Sigma_k)]|| / ||grad[L_native]||)`. The maximum calibrated gradient ratio is 0.05 and the median is 0.002385. This calibration is unusually small because the variance-weighted physical gradient is very large relative to the native MSE; no timestep cap or extra loss term was added. The detailed JSON output contains per-timestep height/pitch/velocity gradients, cosines, residual sums, decoder-input gradients and finite checks.

S2-A is in progress at `/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-A/model/`; it has begun updating from the original 48k EMA direct-z0 initializer. S2-B will use identical settings and streams with only the calibrated nonzero physical coefficient changed. The independent time-varying deployment-prior fit and generated-motion controllability analysis remain pending and are not represented as completed here.

## Source and validation changes

Workspace code changes on `research/manuscript-baseline`:

- `models/foot_contact/manuscript_posterior.py`: explicit paired-batch path indexing and diagnostic term/noise hooks.
- `models/foot_contact/training/fit_manuscript_posterior.py`: corrected per-row validation reduction.
- `models/foot_contact/training/diagnose_eq86_factorial.py`: matched four-arm training and per-term gradient instrumentation.
- `models/foot_contact/training/reevaluate_eq86_factorial.py`: common-noise checkpoint reevaluation.
- `models/foot_contact/training/evaluate_eq86_geometry_and_b6.py`: geometry/contact/B6 diagnostic comparison.
- `models/foot_contact/training/fit_eq129_from_manuscript_posterior.py`: frozen-P3 Eq. (129) distillation.
- `tests/test_manuscript_posterior.py`: regression for batch-paired weak-path scoring.

Focused posterior tests passed: **6 passed**. The old report was replaced with this corrected status. Five-arm motion-quality and controllability results are not available because the generator pilot has not started.

## Historical interpretation

The corrected factorial found that the weak-path likelihood weight 10 destabilized early posterior fitting. The zero-weight P2/P3 comparison retains valid geometry; P3's frozen anatomical geometry population is the selected provisional adaptation. These observations do not mean all heuristic labels were removed: weak states initialized the contact Markov prior. The deployment prior fit described above was time-homogeneous and trained on a small set of unique motions; the current task separately fits the Eq. (127) time-varying prior using broader train and held-out development data.

Use the consolidated generator-pilot report for the final checkpoints, paired controllability analyses, prior comparison, and remaining limitations.
