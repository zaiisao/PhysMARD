# PhysMARD research preservation and authoritative manuscript baseline

**Status date:** 2026-12-04  
**Branch:** `research/manuscript-baseline`  
**Scope:** continuation after identifying the authoritative October 2026 manuscript. This report records completed validation and remaining prerequisites; it does not authorize training or test-set access.

## 1. Current state and preservation

The manuscript-baseline branch is based on the preserved research snapshot. The archival branch and annotated tag remain intact:

| Ref | Commit / object | Status |
|---|---|---|
| `research/archive-preserved-state-2026-12-04` | `875be151210efe11c95e1445616a51c4e70ad1b4` | Pushed to authorized `origin`; exact remote ref verified |
| `physmard-preserved-state-2026-12-04` | annotated tag object `4946c2a17c4dddc6d75093fdd899abb423d10006`, targeting archive commit above | Pushed and exact remote ref verified |
| `research/manuscript-baseline` | based on archive commit, with preliminary superseded draft checkpoint `e3d8758` and authoritative correction edits in this report’s working commit | Push verification recorded at closeout |

The first baseline preparation commit, `e3d8758`, is explicitly a checkpoint of work against the superseded 27-page paper. It is retained as history, not treated as the implementation target. The authoritative edits are layered after it. B6 multilevel support inference, staircase detection, geometry inference, FFBS, fixtures, regressions, visualization tools, manifests, and checkpoint provenance remain recoverable in the archive; none were removed or overwritten.

The Fatcat checkout was inspected: the recovered source matched the S3/current preserved source for the relevant changes, with no unique source commits or uncommitted source differences detected. Divergent artifact copies on disk4 were retained separately; 80 of 84 corresponding paths matched the earlier disk3 snapshot, while four differed. No copy was silently selected over another.

Large checkpoints, datasets, videos, and arrays remain outside Git. The artifact inventory and checksums are recorded in `manifests/physmard_research_artifacts_20261204.json` and `.sha256`. The inventory currently records 469 files and 27,682,577,561 bytes with no missing paths; the separately recorded recovery metadata inventory has 95 files and 37,412,011 bytes. The transfer destination still has active resumable Fatcat imports, so the inventory is not a final checksum of those in-flight shards.

### Fatcat migration (still in progress)

The four original disjoint resumable rsync workers were allowed to continue; no duplicate workers were launched. They target `/disk3/jaehoon/physmard_recovery_closeout_20261203/fatcat_import`. Last observed worker progress was approximately 12%, 8%, 18%, and 19%, with observed throughput varying roughly 1–12 MB/s. The original plan covers 951 files / 197.594 GB; at the earlier inventory 565 were present and 386 remained, totaling 61.884 GB. At the latest storage check `/disk3` had 334 GB free (7.3 TB volume, 96% used). This is presently sufficient for the known pending transfer and saved evaluation artifacts, but future experiment headroom is limited and must be rechecked before more arrays/checkpoints are created.

Transfer logs and partial files remain in place. There is no final source/destination count reconciliation, transfer-error closeout, or SHA-256 verification for all 951 files yet. Accordingly, migration is **not complete** and no final preservation claim is made for those transfers. Keep monitoring the existing workers; when they finish, compare source/destination file counts and sizes and SHA-256 all planned files, then update the permanent registry.

## 2. Authoritative manuscript identity and version correction

The supplied PDF was read directly and verified:

- **Title:** *Contact-Aware Fine-Tuning of MARDM with a Latent Contact-Chain Posterior and Physics-Informed Virtual Observations*
- **Authors:** Jaehoon Ahn, Jaesik Chung, Moon-Ryul Jung
- **Date / length:** October 2026, 82 pages
- **SHA-256:** `f8dc13cf56303b85cc44968836aaa8408bfa51f1b9739ceb212f4dfb4ad6f79d`
- **Supplied file:** `/home/sogang/.codex/attachments/50a9d480-ef4a-4071-a38c-3f22e7a723d8/Phys_Informed_Variatioal_MDM.pdf`

The repository copy `private/Phys_Informed_MDM_contact_aware_MARDM.pdf` is a different, 27-page earlier manuscript (SHA-256 `1052bf191ec4c6bf15a9674de9cf5e5293079907767041cb5020197b3352fc40`). It is retained as historical source and is not used as authority. The key correction is that the new paper’s Eq. (51) uses four scalar residual coordinates per foot/frame with state-dependent distributions; the older draft’s ten-coordinate masked residual and fixed pitch targets are not the target. The authoritative paper also explicitly uses native 67D HumanML3D RIC, Y-up, and makes guarded joint Scheme 1 the principal method while staged Scheme 2 is a required ablation and recommended warm start.

## 3. Existing compatible components and baseline changes

The authoritative objective is Eq. (24), with practical estimator Eq. (112): (A) conditional diffusion data term, (B) generated decoded-motion virtual-observation residual, (C) recorded-foot measurement compatibility with discrete paths marginalized by exact forward recursion, and (D) geometry posterior KL to a learned text-conditioned geometry population. The manuscript’s staged Eq. (111) is distinct from joint training. Existing FFBS and exact chain partition helpers are useful compatible machinery, but the recovered teacher is not the paper’s fitted posterior.

Implemented on the baseline branch:

- Updated generated-motion residual in `models/PhysMARD.py` to the Eq. (51) four-coordinate form: support height, pitch, and two horizontal velocities. Support point is ball for states 0–4 and toe tip for states 5–6; all states contribute. Airborne/contact height distributions, flat/non-flat pitch distributions, and sticking/sliding/free velocity tolerances are state-conditioned. The first frame’s velocity residual is zero. Geometry and physical calibration values are detached in residual term B, while the conditioning path remains distinct.
- Removed the earlier fixed-floor penetration add-on from this residual path; no extra unilateral penalty or hard foot anchoring was added.
- Added packaged-teacher calibration extraction as a compatibility aid only. These parameters are **not** claimed to be authoritative Eq. (86) posterior parameters.
- Added turning-and-translating HumanML3D RIC world-recovery regression coverage using an independent NumPy transcription of released reconstruction semantics, including half-angle yaw, destination-frame displacement rotation, absolute root Y, layouts, and differentiability.
- Added/updated residual tests for airborne height, stick/slide/free velocity behavior, support calibration, joint gradients, and no geometry gradient through term B. The full test suite passes (38 passed, 17 dependency warnings).
- Added a fail-closed `--physmard` training guard: training cannot start until an Eq. (86)-compatible posterior/calibration checkpoint exists. This prevents accidental substitution of the recovered B6 teacher. No training was started.

Existing pretrained backbone interface checks found the recovered 48k EMA checkpoint is direct-x0 prediction, hidden dimension 1024 with one block. With newly introduced zero-initialized conditioning outputs, the initialization-equivalence check had maximum absolute output difference 0.0. New adapter/cross-attention and CLIP-related missing state entries are expected and are not silently loaded as pretrained weights. This differs from the manuscript’s reference h=256/eight-block architecture, but retaining checkpoint compatibility is intentional.

### Remaining formulation differences and prerequisites

| Topic | Paper | Current implementation / status |
|---|---|---|
| Geometry population | Learned text-conditioned `p_eta(g|m)` (Eq. 42) and KL term D | Not fitted; existing geometry/teacher machinery is not this learned population. Scheme 2 posterior/prior fitting is not ready. |
| Contact posterior | Shared conditional construction `p_eta(g|m)p_eta(s|m,g)` and Eq. (66) in Scheme 1 | Existing packaged B6 teacher is a separately fitted, label-free posterior. It is valuable historical teacher, but not Eq. (86) and cannot stand in for it. |
| Weak states | Eq. (86) includes weak contact-label likelihood with `omega_weak=10`; labels are heuristic/noisy, not ground truth | No teacher retraining performed. Need a separately named weak-supervision posterior fit/config, retaining the label-free teacher unchanged. Scheme 2 may initialize prior from smoothed weak-label frequencies and hold it fixed during geometry posterior fitting. |
| Staged distillation | Eq. (129) distills text+geometry conditional contact Markov prior from exact teacher node/edge marginals | Helper exists, but authoritative posterior marginals and geometry population are absent. |
| Geometry KL floor | Scheme 1 requires persistent floor | Exact formula and where normalization/floor is applied are underspecified; resolve before joint run. |
| Diffusion weighting | Eq. (110) variance and Eq. (111)/(112) scaling | Direct-z0 MSE is deliberately retained; it is not mathematically identical to manuscript weighted epsilon / equivalent weighted clean-latent objective. Existing variance indexing follows the positive next posterior variance convention, but the coefficient must be recalibrated from actual gradients. No VLB or alternate weighting was added. |
| HumanML3D coordinates | Eqs. (30)–(38), native 67D RIC, Y-up | Correct representation; recovery tests now exercise turning and translation. It is not a 69D FK backbone. |
| Fixed floor | Fixed support plane | B6 staircase contacts on raised treads cannot be treated as ground-plane contacts without changing semantics. Preserve B6 as extension and test a fixed-floor teacher/posterior separately. |

No all-50-timestep gradient preflight was completed. The residual unit tests validate local gradients, not the full frozen decoder / masked auxiliary branch / posterior routes. The active project environment reports torch 2.2.0 built for CUDA 12.1 but `torch.cuda.is_available()` is false and device count is 0; host `nvidia-smi` cannot communicate with the NVIDIA driver in this execution environment. Do not silently run this GPU preflight on CPU. The remote Fatcat host’s GPUs were occupied by unrelated workloads and were not used. Independent physical evaluation below ran on CPU and is labeled as such.

## 4. Development evaluation and set provenance

No test partition was accessed during this continuation. The four prior recovery evaluation processes did access `HumanML3D/test.txt`; their logs and outputs remain preserved and marked as historical test-set exposure. The test partition is **not untouched**. Some November model-quality results have incomplete split manifests and must be treated as potentially exposed. No output from that exposure was used to change physics coefficients or the method. There is no authorization for further test evaluation during development.

The immutable development panel contains 1,024 validation IDs, with the first 256 reused from the original diagnostic and 768 appended. All five arms use matched IDs/captions/lengths and paired generation seeds; each generated array was reused for quality and historical physical metrics. Sampling retained direct-xstart, 18 DDIM steps, CFG 4.5, temperature 1; multimodality stayed disabled. No motion regeneration or training occurred during this continuation. Full arrays and per-motion quality profiles are under `private/experiments/recovery_closeout_20261203/validation_artifacts/`; quality summary is `dev_quality_summary_1024.json`, physical reevaluation is `dev_physical_results_1024_historical_b6.json`.

### Generation quality (1,024-item diagnostic)

| Model | FID (small-panel diagnostic) | R@1 / R@2 / R@3 | Matching distance | Diversity | CLIP alignment |
|---|---:|---|---:|---:|---:|
| Original 48k EMA initializer | 0.607 | .736 / .909 / .957 | 3.372 | 9.391 | .635 |
| A control, 12k EMA | 1.023 | .715 / .892 / .947 | 3.387 | 9.150 | .639 |
| B r0.1, 12k EMA | 1.123 | .723 / .897 / .955 | 3.415 | 9.205 | .640 |
| C r0.3, 12k EMA | 1.409 | .728 / .883 / .945 | 3.422 | 9.153 | .638 |
| D r1.0, 12k EMA | 2.126 | .715 / .884 / .947 | 3.526 | 9.169 | .635 |

FID here is a development diagnostic over a small panel, not a full-dataset benchmark. Values were recomputed from the same saved motions; multimodality was not run. Per-motion seed/motion uncertainty is not training-seed replication.

### Historical physical comparison (B6-derived proxies)

| Model | Joint-center penetration rate >1 mm | Mean depth (mm) | Maximum (mm) | B6 MAP airborne fraction | Persistent-stick speed (m/s) | Contact-support speed >0.15 m/s | Root horizontal speed (m/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 48k | .02236 | .1194 | 77.4 | .2195 | .0382 | .4856 | .3790 |
| A control | .02268 | .1037 | 65.2 | .1708 | .0385 | .4892 | .3180 |
| B r0.1 | .00231 | .0154 | 66.7 | .1339 | .0372 | .4526 | .2913 |
| C r0.3 | .00163 | .0126 | 60.3 | .1130 | .0368 | .4209 | .2688 |
| D r1.0 | .00100 | .0076 | 94.9 | .0859 | .0359 | .3738 | .2319 |
| Recorded reference | 0 | 0 | 0 | .1815 | .0165 | .0934 | .3211 |

The B6 “airborne” quantity is teacher-inferred MAP occupancy, not a ground-truth airborne label. The contact-support threshold is heuristic; plantar proxies are inferred landmarks, not mesh collision. Maximum penetration is not monotonic (D has the highest listed maximum among trained arms). Paired motion bootstrap intervals (10,000 resamples; one generated motion per item) show airborne-MAP deltas from 48k of −.0507, −.0857, −.1057, and −.1325 for A–D; root-speed deltas are −.0640, −.0904, −.1116, and −.1481 m/s. These are motion-level intervals, not training-seed replication. The stronger arms therefore reduce penetration but also suppress teacher-inferred airborne motion/root movement, while diagnostic FID worsens. This establishes a trade-off concern, not its causal mechanism or a claim of improvement in true contact.

Caption strata in the 1,024 panel include dancing (40), deliberate foot lift (43), jumping (76), running (53), stationary (105), walking (286), plus other items. For original 48k versus D, B6 MAP airborne fractions are: dancing .243→.090 (reference .177), deliberate lift .337→.195 (reference .336), jumping .367→.147 (reference .259), running .477→.218 (reference .337), stationary .101→.041 (reference .063), walking .341→.136 (reference .311). Both-feet-airborne fractions are .063→.012, .148→.079, .261→.099, .257→.065, .046→.028, and .125→.040 respectively. These category analyses are informative diagnostics, not labels or causal contact-controllability results. The fixed-camera blinded orthographic review ZIP remains at `/disk3/jaehoon/physmard_recovery_closeout_20261203/validation_artifacts/PHYSMARD_BLINDED_MOTION_REVIEW_ORTHOGRAPHIC.zip` (six selected examples, synchronized views and normal/half speed; answer key remains separate). The original eight-draw B6 staircase replay ZIP is at `/disk4/jaehoon/physmard_recovery_closeout_20261203/original_teacher_staircase_replay_20261203/eight_draw/original_teacher_staircase_replays.zip`; archive integrity passed, and regression was bitwise exact for clips 005285 and 009035 on selected metrics. The earlier “mean/max” displacement wording is incorrect: saved per-foot arrays are left/right foot means over time, not mean/max values.

## 5. Contact controllability, posterior comparison, and checkpoints

The requested bounded intervention (flat sticking, flat sliding, forefoot/toe-tip sticking, airborne), natural in-distribution path substitution, and teacher-conditioned versus text-prior-conditioned generation comparison were **not completed**. The available historical diagnostic script uses the old residual/architecture and cannot answer whether the corrected manuscript-baseline conditioning architecture reads contact. No intervention was run and no contact coefficients were tuned. The new manuscript checkpoint architecture has no trained checkpoint, so a retrospective comparison of that architecture is impossible without training, which is not authorized.

The four November arms have existing 3k, 6k, 9k, and 12k checkpoints. Their 12k endpoints were evaluated above. Earlier checkpoints and raw-vs-EMA trade-offs were not run in this continuation; select these after identifying a decision-relevant question from the endpoint results rather than evaluating every checkpoint automatically. No checkpoint was overwritten or replaced.

## 6. Scheme 2 then Scheme 1: roadmap and blockers

Before Scheme 2 training, fit a separately named fixed-floor posterior using the manuscript Eq. (86), with weak labels represented as noisy likelihood information (`omega_weak=10`), preserving the recovered label-free teacher unchanged. Record weak-label construction, state/transition smoothing (+1 for prior counts), four geometry draws, exact chain partition, and scale/normalization. Fit or define the necessary text-conditioned geometry population and establish a conditional prior. Validate posterior marginals and FFBS against exact enumeration, landmark selections, floor semantics, tolerance calibration, and held-out measurement compatibility. Raised stair contacts must be distinguished from true ground contacts; fixed Y=0 risks classifying them as airborne or incompatible and must not corrupt the B6 teacher.

Then prepare matched Scheme 2 controls from the same direct-z0 initialization: (i) native/data-only augmented architecture control and (ii) Eq. (111) physical generator, with independent native and auxiliary noise draws, full-mask proxy, frozen differentiable decoder, Eq. (110) variance convention, and recalibrated coefficient based on observed gradients. First complete a successful all-50-timestep gradient/numerical preflight on the intended GPU environment and the bounded contact interventions on the new architecture. Do not launch training until those pass.

For the subsequent principal Scheme 1, warm-start from validated Scheme 2, use a smaller posterior learning rate, tolerance warmup/freeze as specified, stop-gradients on residual tolerances and geometry in term B, and a defined persistent geometry-KL floor. Audit autograd paths to ensure no score-function gradient through sampled FFBS; update prior/tolerances through exact marginalized C and geometry population through D. Monitor held-out compatibility, geometry drift/KL collapse, state occupancy, tolerance degeneracy, and contact controllability.

Paper comparison labels B0–B4 refer to native MARDM, conventional geometry/contact losses, PIDM with deterministic binary constraints, binary contact conditioning with augmented architecture, and proposed joint latent-contact method. The staged latent-contact experiment is an essential additional ablation. Historical November A/B/C/D physics-strength arms are not B0–B4. Keep independent physical metrics separate from the training residual.

## 7. Manuscript reconciliation and next experiment

| Passage / issue | Scheme | Reconciliation | Remaining ambiguity |
|---|---|---|---|
| Sections 4, 15.1, 19 describe joint method as main result | Scheme 1 | Treat guarded joint objective Eq. (24)/(112) as principal target | KL-floor formula and normalization need exact convention |
| Section 15.2 and ordered Section 20 procedure describe frozen posterior/prior and generator fine-tuning | Scheme 2 | Treat as required staged ablation and recommended warm start, not replacement for Scheme 1 | Confirm staged prior/geometry initialization details if paper prose differs |
| Eq. (24) writes summed feet while Eq. (112) uses per-foot average `1/(2B)` | Joint | Preserve each stated estimator and explicitly document scaling in implementation | This halves C/D relative to A/B in Eq. (112); confirm whether intentional |
| Eq. (86) adds weak-label likelihood to posterior fitting | Posterior pretraining | Treat as a noisy regularizer, never ground truth; retain the recovered label-free teacher | Weak-label calibration and exact construction need to be frozen |
| Geometry KL floor and stop-gradient prose/pseudocode | Joint | Implement stop-gradients in B; do not invent KL-floor math | Floor location/value and detach scope through conditioning require confirmation or a documented decision |
| Direct-z0 MSE vs weighted epsilon likelihood | Staged adaptation | Retain direct-z0 as deliberate adaptation and use clean latent estimate in physics branch | Recalibrate coefficient; not mathematically identical weighting |

**Recommended next controlled experiment:** no training yet. First fit and validate the fixed-floor Eq. (86) posterior as a separate artifact while retaining B6 teacher unchanged; then run exact-enumeration/FFBS and numerical compatibility checks, and the bounded contact-path and teacher-vs-prior interventions with matched motion inputs on the new conditioning interfaces. Only after GPU all-timestep gradients and contact realization pass, run the matched Scheme 2 three-way pilot (native baseline, augmented data-only control, Eq. (111) physics-informed generator). This isolates controllability and physical-supervision effects before guarded joint Scheme 1 or B6 reintroduction.

## 8. Verification record and limitations

- `pytest tests -q` in the project environment: **38 passed**, 17 dependency/runtime warnings.
- `git diff --check`: passed before final report assembly.
- Authoritative PDF SHA-256 verified as listed above.
- Archive branch and annotated tag were pushed and exact remote hashes verified; baseline branch contains the authoritative continuation and its final push/ref must be checked after the report commit.
- Existing artifact manifests are hash inventories, not backups by themselves. In-flight Fatcat migration remains unfinished and requires final count/hash reconciliation.
- No training, test-set evaluation, checkpoint replacement, canonical-source replacement, or B6 deletion occurred.
- No conclusion here substitutes generation-seed/motion uncertainty for independent training-seed replication.
