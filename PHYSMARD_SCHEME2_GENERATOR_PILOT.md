# PhysMARD Scheme 2 generator pilot

**Status:** S2-A and S2-B completed 3,000 updates. The fixed validation-only 256-item generation and contact-intervention evaluation is complete. The blinded orthographic package is complete and checksum-verified. The full-corpus time-varying deployment-prior fit remains active on the host; its text-only comparison is therefore pending.

## Findings so far

The integrated P3-conditioned generator ran end to end with the authoritative manuscript's four-coordinate Eq. (51) residual and Eq. (111) weighting. The frozen P3 posterior was label-free in its fit (`omega_weak=0`) but retains weak-state-based Markov initialization; it is a provisional adaptation, not an exact weak-supervised Eq. (86) fit. Direct-z0 remains the deliberate checkpoint-compatibility adaptation.

The 3,000-update pilot does not yet show a useful quality–physics trade-off. On the fixed development panel, S2-B's small-panel diagnostic FID is modestly lower than the 48k initializer (1.419 vs. 1.658), but R-precision and CLIP changes are mixed. Its joint penetration rates are close to the initializer and slightly worse than S2-A at several thresholds. S2-B retains most measured airborne motion overall, with small category-specific reductions, but the bounded interventions show weak response to supplied contact paths: persistent support speeds remain high and support-height errors remain large. These are descriptive results from one training seed, not replicated training-seed evidence.

## Source and method identity

- Branch: `research/manuscript-baseline`.
- Last already-pushed commit: `aa7829f4bcea53db0903a1d8991274a0c67cfb01`; the current integration/evaluation/report changes are pending commit and remote readback.
- Authoritative manuscript: the supplied 82-page `Phys_Informed_Variatioal_MDM.pdf` (SHA-256 `f8dc13cf56303b85cc44968836aaa8408bfa51f1b9739ceb212f4dfb4ad6f79d`). It specifies native 67D HumanML3D RIC/Y-up and the four-coordinate generated-motion residual in Eqs. (51)–(56). The older 69D FK/Eq. (9) account is superseded and does not describe this baseline.
- Executable training path: `train_MARDM.py` → `PhysMARD.forward_loss` → `models/PhysMARD.py` Eq. (51) residual. The generator was not switched to an isolated obsolete Eq. (9) implementation.
- P3 posterior: `/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt`, SHA-256 `25d8a73120d5f2ddde2803337bc1755ac56d3a2d0418b63b2b8e550288cd81b7`.
- P3 calibration: `P3_update64_frozen_checkpoint_scales_no_Eq45_recalibration`; frozen in both generator arms. Geometry and exact FFBS state paths are sampled once per training example and passed to both conditioning and the physical residual. B6 and the text deployment prior were not used for teacher-conditioned pilot training.
- Original 48k EMA initializer SHA-256: `494895cc8e146bb72bc1c4d4090c089f954c20c8b81728dcae060f8aa5a9f44f`.
- Frozen decoder SHA-256: `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`.

The 50-timestep preflight used the authoritative variance convention and staged objective. All 50 timesteps were finite. Native direct-z0 loss was `0.0101696933`, native parameter-gradient norm `0.04232878`, and the selected coefficient was `c_PIDM=9.906140756756081e-11`, calibrated to a maximum per-timestep physics/native gradient ratio of `0.05` (median `0.0023854`). Total-gradient cosine with the native branch ranged from `-0.02068` to `0.04267` (median `-0.00996`). Frozen posterior/decoder parameter gradients were zero while decoder-input gradients remained finite. The four-motion per-timestep outlier-share median was `0.428` (range `0.292–0.868`); this concentration diagnostic has only four examples.

## Training runs

Both arms used the same seed `20261204`, initialization, data-order protocol, posterior sample stream, optimizer and auxiliary draw path. The only intended difference was `c_PIDM=0` for A versus `9.906140756756081e-11` for B. No joint training was run.

| Arm | Updates | Endpoint train loss | Recorded validation loss | Checkpoints |
|---|---:|---:|---:|---|
| S2-A, data loss only | 3,000 | `0.00885864` | `0.00896295` at update 3,000 | 500-step checkpoints through 3,000; registry hashes all saved files |
| S2-B, Eq. (51)/(111) | 3,000 | `0.00847433` | `0.00823449` at update 1,534; no separate update-3,000 validation was written | 500-step checkpoints through 3,000 plus preserved 1,534 epoch boundary |

S2-B's final checkpoint SHA-256 is `20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57`; the separately preserved 1,534-update epoch checkpoint SHA-256 is `d43d055d5b871cd534fec51aeb669724600b9d49fd24d11dbf0e84908349cb3f`. The initial GPU1 attempt was stopped at 80 updates after unrelated GPU contention; it had no checkpoint and its logs/manifest are archived in `runs/attempts/S2-B_gpu1_incomplete_80updates`. Only this task's process was stopped; unrelated GPU jobs were left alone.

## Development panel and provenance

Evaluation read only the immutable HumanML3D validation panel at `private/experiments/recovery_closeout_20261203/dev_panel_256.json` and the saved validation references. Its 256 caption/segment items cover 247 unique motion IDs because several motions have multiple eligible caption segments. All model arrays use the same ordered items, captions, lengths, paired generation seeds, P3 geometry, and P3 FFBS paths. Uncertainty resampling averages repeated caption items within motion ID and resamples 247 motion clusters; it is not training-seed replication.

Category counts are 48 walking, 40 running, 40 jumping, 40 dancing, 32 deliberate-foot-lift, 32 other, and 24 stationary items. Sampling retained direct-xstart, 18 DDIM steps, CFG 4.5, temperature 1.0. No generated output was selected by reference quality. The first P3 conditions were saved before generation; each natural array was generated once and reused for the physical and quality metrics.

The four legacy A–D evaluators from the earlier recovery work accessed `HumanML3D/test.txt` and began evaluation. Their logs are preserved and marked as historical exposure; no completed generated test arrays were found. This development task did not access the test partition, and historical exposure is not described as untouched.

## Generation quality

These are 256-item development diagnostics, not standard full-dataset benchmark scores. The reference row is reported for embedding-based metrics; FID is relative to the recorded references.

| Model | Diagnostic FID ↓ | R-precision @1 / @2 / @3 ↑ | Matching distance ↓ | CLIP alignment ↑ | Diversity |
|---|---:|---|---:|---:|---:|
| 48k EMA initializer | 1.658 | 0.137 / 0.250 / 0.313 | 3.143 | 0.642 | 9.177 |
| S2-A | 1.454 | 0.152 / 0.238 / 0.301 | 3.125 | 0.651 | 9.368 |
| S2-B | 1.419 | 0.141 / 0.230 / 0.297 | 3.140 | 0.644 | 9.446 |

The FID reduction is small-panel and descriptive. Ranking is mixed: S2-A has the strongest top-1 R-precision and CLIP alignment; neither trained arm dominates every metric.

## Physical comparison

Foot penetration and foot clearance are computed from the generated/recorded motions in meters. “Airborne” here means both ankle and toe landmarks for a foot are at least 5 cm above fixed Y=0; the P3 planned-air occupancy is reported separately. Contact-height and pitch errors are teacher-derived support proxies using P3 geometry and states, not independent ground-truth contacts.

| Model | Measured airborne frames | Both feet airborne | Penetration >1 mm | >5 mm | >10 mm | >20 mm | Flat-stick support >20 mm | Motion amplitude RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recorded reference | 0.407 | 0.129 | 0 | 0 | 0 | 0 | 0.084 | 0.604 |
| 48k EMA initializer | 0.485 | 0.156 | 0.01665 | 0.00676 | 0.00308 | 0.000892 | 0.403 | 0.604 |
| S2-A | 0.477 | 0.156 | 0.01589 | 0.00665 | 0.00291 | 0.000926 | 0.391 | 0.603 |
| S2-B | 0.466 | 0.155 | 0.01623 | 0.00709 | 0.00309 | 0.000905 | 0.385 | 0.604 |

Penetration is not clearly improved by S2-B over the initializer; S2-A is slightly better at some thresholds, while B is slightly worse at >5 and >10 mm. The worst observed joint penetration is 137.9 mm for S2-B, 111.7 mm for S2-A, and 113.2 mm for the initializer. The flat-stick proxy remains elevated in roughly 39% of frames for both trained arms, so its modest reduction cannot be treated as reliable contact adherence.

| Caption stratum | 48k airborne | S2-A airborne | S2-B airborne | 48k mean max foot height (m) | S2-B mean max foot height (m) |
|---|---:|---:|---:|---:|---:|
| Walking | 0.513 | 0.507 | 0.493 | 0.369 | 0.358 |
| Running | 0.715 | 0.717 | 0.717 | 0.438 | 0.446 |
| Jumping | 0.523 | 0.525 | 0.505 | 0.619 | 0.630 |
| Dancing | 0.454 | 0.414 | 0.410 | 0.365 | 0.343 |
| Deliberate foot lift | 0.617 | 0.614 | 0.585 | 0.860 | 0.826 |
| Stationary | 0.226 | 0.214 | 0.206 | 0.201 | 0.197 |

S2-B preserves most running and jumping airborne motion by this threshold, but lowers measured airborne frames in dancing, deliberate-foot-lift, and stationary strata. These decreases are not automatically beneficial. Overall motion amplitude and root movement are close across models; per-category values and full foot-height percentiles are in the saved `summary.json`.

Clustered paired differences for S2-B versus the 48k initializer (mean difference, 95% bootstrap interval) were: measured airborne fraction `-0.0191 [-0.0289, -0.0088]`; both-feet airborne fraction `-0.0020 [-0.0090, 0.0059]`; penetration rate >1 mm `-0.00075 [-0.00229, 0.00069]`; >5 mm `+0.00008 [-0.00080, 0.00095]`; >10 mm `-0.00011 [-0.00057, 0.00035]`; >20 mm approximately `0.00000 [-0.00024, 0.00023]`; root horizontal path `-0.073 m [-0.136, -0.002]`; and motion-amplitude RMS `-0.00080 [-0.00251, 0.00074]`. These intervals resample the 247 unique panel motion IDs after averaging repeated caption items within motion. They do not measure training-seed uncertainty. S2-B versus S2-A airborne fraction was `-0.0111 [-0.0175, -0.0050]`; the >5 mm penetration difference was `+0.00040 [-0.00034, 0.00109]`.

## Contact controllability

Four fixed examples (walking 31, running 20, jumping 73, dancing 88) were generated under natural P3 paths and four substitutions: flat stick, flat slide, toe-tip stick, and a bilateral airborne interval. Text, geometry, length, and initial sampling seed were held fixed per example/model; no motions were regenerated for metric calculation.

The intervention response is weak. Averaged over the four examples, S2-B's max foot-joint penetration ranged from 4.07 to 4.09 mm across the five supplied plans; its support-height absolute error ranged from 7.9 to 8.4 cm. Mean persistent support-point speed was 1.13–1.27 m/s and mean persistent sticking-segment displacement about 0.25–0.29 m. These small plan-dependent changes do not show strong realized contact control. S2-B reduced the four-example average maximum penetration versus A and the initializer, but contact-height error and persistent motion remain large. The low response points to inadequate learned contact adherence/conditioning; this bounded diagnostic does not identify whether the primary cause is the prior, architecture, physical objective, or training duration.

## Deployment prior and text-only generation

The historical time-homogeneous prior remains preserved as a diagnostic control. A full-corpus Eq. (127) time-varying `ContactMarkovPrior` is being fitted by Eq. (129) node/edge-marginal distillation from frozen P3 posterior marginals, with positional information and four geometry draws per eligible motion. The official manifests list 23,384 train and 1,460 validation IDs; the fit filters these to valid HumanML3D `[T,22,3]` motions with eligible captions and records exclusions in its manifest. It uses train and validation only; no test split is opened. At this report revision, the original run is still reading motion data, with host process in uninterruptible disk wait and 74 MB read; no posterior cache or fit checkpoint has been written. The text-only generation comparison cannot complete until this prior checkpoint exists.

## Blinded visual review

The package was rendered from saved motions only: walking, running, jumping, and dancing examples, with eight normal-speed and half-speed synchronized videos. Each video places the recorded reference beside three independently anonymized candidates; side, front, top-down, and foot/lower-leg close-up views share fixed spatial scales and world coordinates. Contact states are displayed over time; recorded ankle/toe joints are distinguished from inferred heel, forefoot-pad, and toe-tip landmarks. ZIP integrity passed and the answer key remains sealed. SHA-256: `5e4fc347e90ce9bade782a908464ab96898d28073806f20754529c38c70f3459`.

Target ZIP: `/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/PHYSMARD_SCHEME2_ORTHOGRAPHIC_CONTACT_REVIEW.zip`.

## Validation, caveats, and next controlled experiment

- Full regression suite last completed with `46 passed, 2 dependency warnings` after the physical-metric changes. Later bootstrap/finalizer edits pass `py_compile` and `git diff --check`; a subsequent full-suite rerun produced no output while shared disk I/O was stalled and was interrupted, so those later edits do not have a completed full-suite rerun.
- CUDA execution used the project's `yoon_sd` environment and RTX A6000; GPU 0 was selected after unrelated jobs saturated GPU 1. No CPU fallback was used for training or evaluation.
- Historical test exposure remains as documented above. This task accessed validation data only.
- One generator-training seed and one matched seed pair cannot establish training-seed uncertainty. The 256-item panel, repeated caption IDs, and small intervention set limit generalization. The FID is a development diagnostic.
- The current evidence does not establish a useful quality–physics trade-off or reliable contact controllability. Recommend a controlled follow-up only after reviewing the blinded videos: keep initialization, data, sampler, P3 conditions, and budget fixed; compare a single targeted increase in contact-conditioning exposure against the current S2-B objective, with a matched data-only control and repeated training seeds. Pre-register measured lift/contact criteria and stop if semantic alignment or deliberate airborne motion degrades.

