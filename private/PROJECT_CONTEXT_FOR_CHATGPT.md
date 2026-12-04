# PhysMARD Contact-CRF Project: Handoff Context

**Prepared:** 2026-11-11  
**Purpose:** Carry this file into another ChatGPT conversation as a self-contained project summary.  
**Scope:** Current code and experiments for a structured foot-contact CRF/VAE, MARDM conditioning, and physics-informed losses.

## Executive summary

The project has a packaged seven-state structured foot-contact model, a physics-aware MARDM ground-penetration training path, experimental HMM/CRF utilities, and a methods draft describing how to combine a contact teacher with MARDM and PIDM-style virtual observations. The proposed complete pipeline is **not integrated**.

Experiments have not shown reliable physical obedience from contact-conditioned MARDM. The teacher is internally structured and often confident, but its labels have not been validated against independent ground truth. A fixed `y=0` floor is a major scope limitation: the CRF cannot distinguish a foot supported on an unobserved stair/platform from a foot floating above that plane. The PDF assumes this fixed plane and does not model terrain.

The user labeled 51 of 220 blinded frame-foot cases (45 distinct motions). A preliminary comparison to the packaged checkpoint shows a useful signal, not a validation result: three clearly labeled no-contact cases were assigned high-probability toe-tip sliding, while several labeled contacts at large heights are not adjudicable without terrain information. The 220-case set is purposefully stratified, not a random population sample.

## Repository and current workspace

- Repository: `/home/sogang/jaehoon/MARDM`
- Active branch: `add-foot-contact-vae`, at `afd61a4` (`Add tested contact CVAE HMM utilities`), synced with `origin/add-foot-contact-vae` at the time of review.
- The branch descends from the `main` physics work through `46e5cbf`; the current branch adds the contact VAE package and HMM utilities.
- Latest commit on the active branch is dated 2026-10-29. The draft PDF and diagnostic renderer were added locally on 2026-11-03 and were untracked in Git.
- `analysis` is a symlink to `/disk4/jaehoon/MARDM/analysis`; most experiment reports and artifacts live there and are not tracked in the repository.
- A local review form is at `contact_review_form/`. It has 220 blinded case images, server-backed save/export support, and the user’s first seven chat labels prefilled. The form data file `server_annotations.json` is ignored by Git.
- A password-protected server was started on GPU host `S3`, bound to loopback port 8765. The active SSH endpoint observed in the environment was `163.239.104.198:8000` (not port 22). No password is recorded in this report. The user had not confirmed that the forwarded page worked from their computer.
- Other local untracked items noted earlier: `Phys_Informed_MDM_contact_aware_MARDM.pdf` and `scripts/render_physmard_ground_diagnostic.py`.

## Implemented components

### Structured foot-contact model

The packaged code is under `models/foot_contact_vae/`. It accepts HumanML3D world-space joints `[T,22,3]` at 20 fps and returns per-foot, per-frame probabilities for seven states:

0. airborne/unloaded
1. flat sticking
2. flat sliding
3. forefoot sticking
4. forefoot sliding
5. toe-tip sticking
6. toe-tip sliding

The model infers anatomical plantar geometry (heel, forefoot pad, toe tip) and uses an exact HMM/forward-backward calculation for temporally structured state probabilities. Its geometry variable describes points on the foot; it is **not** a terrain or floor variable. The packaged checkpoint is `models/foot_contact_vae/checkpoints/humanml3d_best.pt`, SHA-256 `0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f`.

The packaged inference model is not itself a text-conditioned prior and does not alter motion. `models/contact_cvae.py` adds experimental helpers (a text-conditioned Markov prior, exact HMM marginals/KL and path sampling, geometry sampling, and a score-function loss); these helpers are not an end-to-end trained/integrated contact CVAE pipeline.

### Physics-aware MARDM

`models/PhysMARD.py` implements calibrated ground-penetration likelihood supervision using decoded DDIM clean estimates. It assumes HumanML3D and a fixed ground plane. Contact consistency, balance, and mechanical-energy likelihoods remain disabled placeholders. Mainline physics work also includes timestep calibration, numerical stabilization, diagnostics, and DDIM clean-estimate support.

The root `README.md` is stale relative to this code: it says physics training is not implemented and `--physics` raises `NotImplementedError`, although the ground-penetration training path exists. Contact-specific physics remains unimplemented.

## What the PDF proposes—and omits

`Phys_Informed_MDM_contact_aware_MARDM.pdf` is a methods/design draft titled **“Contact-Aware Fine-Tuning of MARDM with a Pretrained Latent-CRF Teacher and Physics-Informed Virtual Observations.”** It proposes:

1. Train a teacher from observed foot kinematics. Infer continuous anatomical foot geometry `g` and a temporally coherent seven-state contact path `s` with a structured posterior/CRF.
2. Freeze the teacher and sample `(g,s)` while fine-tuning MARDM.
3. Add separate geometry and contact cross-attention routes to MARDM while retaining text conditioning.
4. Decode continuous clean motion latents and apply state-gated, zero-valued Gaussian virtual observations for support-point height, foot orientation, and sticking velocity, alongside the native MARDM masked diffusion objective.
5. Use a text-conditioned contact prior at inference, when observation-dependent teacher inputs are unavailable.

**Floor/terrain assumption in the draft:** the motion-coordinate section sets world up to `z` and ground height to `h0 = 0 m`. Contact height residuals are measured against that fixed value. The draft contains no latent floor height, terrain profile, stair/platform model, or environmental observation. Its `g` is foot anatomy, not terrain. Thus the method as written is scoped to a known flat plane. It does not resolve the raised-support ambiguity discussed below.

The PDF describes a proposal, not an integrated implementation or an empirically validated result. It also states that Gaussian virtual observations encourage consistency but cannot guarantee exact constraint satisfaction.

## Experimental issues already found

The detailed experiment reports are in:

- `/disk4/jaehoon/MARDM/analysis/contact_cvae_sandbox/reports/physmard_cvae_diffusion_reboot.md`
- `/disk4/jaehoon/MARDM/analysis/contact_cvae_sandbox/reports/physmard_next_step_decision.md`
- `/disk4/jaehoon/MARDM/analysis/contact_cvae_sandbox/reports/standalone_emission_vae_diagnostic.md`
- `/disk4/jaehoon/MARDM/analysis/contact_cvae_sandbox/reports/contact_utilization_diagnostic.md`

Main findings:

- A foot-only probabilistic decoder can obey supplied sticking states under its own training setup. That does not demonstrate full-body MARDM control.
- The earlier 3,000-update contact-conditioned MARDM run preserved general generation quality but did not establish reliable physical obedience. Its best checkpoint modestly reduced a sticking-violation rate from about `0.647` to `0.537`, but roughly 54% of supplied sticking frames still exceeded the `0.1 m/s` violation threshold; results were non-monotonic and based on small fixed panels.
- Interventions changed generated motion but often did not satisfy the requested condition. In a diagnostic, forcing a foot to stick increased its speed on every moving clip; forcing it airborne still left it judged in contact 54–100% of the time. Geometry interventions changed joints by only about 5 mm. Treat the frozen foot model used to judge generated motion as a proxy, not independent ground truth.
- The text prior and observation-dependent posterior diverged. The text prior has no motion-aligned timing and performed worse physically than reference-posterior conditions in the reported panels.
- A bounded 400-update frozen-adapter pilot had no consistent winner between two temporal conditioning mappings. It did not clear the gate for more training.
- A confirmed low-swing failure exists: a foot only 1–2 cm above the floor and moving quickly can be classified as sliding rather than airborne. The model’s high posterior confidence is not proof of correctness.
- HumanML3D’s floor is not measured terrain. Its `y=0` normalization uses a sequence-wide minimum over joints/frames. A fixed 20 mm contact-height cutoff excludes plausible planted toes in some sequences; stance height varies across sequences.
- The annotation audit found that foot stillness and foot load are different quantities; an external force-based detector is not ground truth for kinematic contact. No independently adjudicated contact labels were available before the user review.
- Two implementation defects in the experimental contact-conditioned generation path (padding leakage in contact pooling and CFG=1 mask handling) were repaired in the sandbox and regression-checked. They do not explain or resolve the physical-control failure.
- The MARDM masked-denoising reconstruction used in the experimental CVAE/GSNN runs is not established as a normalized sequence likelihood matching the final remasking sampler. Therefore the proposed CVAE algebra does not establish that the implemented objective is an exact ELBO. There is also a DDPM `t=0` endpoint variance mismatch in the remasking path and classifier-free guidance changes the sampling law. Avoid claiming an exact combined ELBO from the current implementation.

The experiment decision was to pause further decoder training until contact supervision and evaluation are better validated.

## User’s blinded annotation and preliminary CRF comparison

### Review set and annotation protocol

The review images are in `/disk4/jaehoon/MARDM/analysis/contact_label_audit/review/blinded/`. The set has 220 cases, with case order shuffled after stratified sampling. It was designed to audit disagreements among HumanML3D pseudo-contact, PhysMARD’s mask, and UnderPressure force-based labels, plus difficult cases such as fast low toes, stationary elevated feet, transitions, and agreement controls. It is **not** a simple random sample from the motion population and was not designed specifically to validate this CRF.

Each image shows a 13-frame skeleton window and foot-height/speed plots, but no model prediction. The existing label choices are binary contact / non-contact / ambiguous. The original instructions define definite contact as toe/forefoot support near `y=0` or sequence stance height without horizontal movement; ambiguous includes heel-only support, floor offset, sliding, and mocap noise. This binary rubric does not separately label all seven CRF states. A foot can be in sliding contact even though it is not sticking, and toe speed may not equal the speed of the active heel/pad support point.

### Labels received so far

The user supplied an export containing **51 labeled cases, IDs 000–050**, from 45 distinct motions. Counts:

- Definite contact: 35
- Definite non-contact: 9
- Ambiguous/unobservable: 7

The export exactly matched the server-saved responses. The user has labeled one case, not two, for case 001: no contact at frame 188; the note says frame 186 looked supported and frame 188 appeared just off the ground. The hidden review answer key (`answer_key_DO_NOT_OPEN_BEFORE_ANNOTATING.csv`) was not opened for this analysis.

### Preliminary model score

The packaged checkpoint above was run on CPU (PyTorch 2.2.0; no visible GPU) for all 45 distinct clips, using 32 geometry samples and seed 95095. For a simple binary collapse, model contact probability was defined as `1 - P(airborne)`; threshold 0.5. Ambiguous labels were excluded. This is a preliminary comparison to one annotator, not ground truth.

| Measure | Result |
|---|---:|
| Evaluated clear cases | 44 (35 contact, 9 non-contact) |
| Confusion (`TP, FP, TN, FN`) | `31, 3, 6, 4` |
| Accuracy | 84.1% |
| Balanced accuracy | 77.6% |
| Contact precision / recall | 91.2% / 88.6% |
| Non-contact specificity | 66.7% (6 of only 9 negatives) |
| Brier score | 0.151 |
| ROC AUC | 0.919 |

A cluster bootstrap by motion produced very broad intervals (95%: accuracy 70.5–95.3%, balanced accuracy 53.4–94.4%, Brier 0.048–0.281). The small, stratified set makes all such intervals provisional.

Three of the nine user-labeled no-contact cases were assigned high-probability toe-tip sliding by the CRF:

| Case | User label | `P(any contact)` | CRF MAP | Toe height | Toe horizontal speed |
|---|---|---:|---|---:|---:|
| 001, frame 188 | No contact | 0.995 | toe-tip sliding | 36 mm | 0.268 m/s |
| 007, frame 7 | No contact | 0.928 | toe-tip sliding | 52 mm | 0.736 m/s |
| 033, frame 76 | No contact | 0.799 | toe-tip sliding | 74 mm | 0.215 m/s |

These are consistent with the known low-swing-versus-sliding confusion, though one annotator and kinematic-only images do not establish definitive error labels.

Four user-labeled contacts were assigned `P(any contact) ≈ 0`: one at 103 mm toe height and 0.707 m/s, and three stationary elevated cases at 433, 791, and 871 mm. Those three may represent raised support, but the scene/terrain is absent. They cannot fairly adjudicate a CRF that assumes `y=0` as its floor; the right label for evaluating fixed-floor contact may be ambiguous.

The same manual labels compared to the CRF’s *sticking-only* posterior (sum of flat/forefoot/toe-tip sticking states) yielded 26 TP, 0 FP, 9 TN, 9 FN (79.5% accuracy; 87.1% balanced accuracy). This is a different target from “any physical contact,” because sliding is contact without sticking. The discrepancy shows the need to define the validation target before making claims.

Simple fixed heuristics on the same 44 cases:

| Rule | Accuracy | Balanced accuracy | TP / FP / TN / FN |
|---|---:|---:|---:|
| Toe horizontal speed ≤ 0.1 m/s | 86.4% | 91.4% | 29 / 0 / 9 / 6 |
| Toe height ≤ 20 mm | 70.5% | 81.4% | 22 / 0 / 9 / 13 |
| Height ≤ 20 mm and speed ≤ 0.1 m/s | 59.1% | 74.3% | 17 / 0 / 9 / 18 |

These are descriptive comparisons only. The sample is stratified, labels are from one person, and the manual definition/rubric partially uses the same kinematic cues. Do not conclude that a speed rule is generally superior or that the CRF has population accuracy of 84%.

### Current interpretation

The 51 labels are enough to reveal important candidate failure modes, but not enough to certify reliability. They suggest:

1. The CRF often separates obvious terrestrial contact from fast swing, but it can confidently call some low fast swing “toe-tip sliding.”
2. A binary collapse hides the distinction between sticking and sliding; the form does not validate all seven modes.
3. Elevated support is not identifiable from the available motion representation alone. The fixed `y=0` model and the user’s broader idea of “supported somewhere” are not the same prediction target.
4. Full population-level calibration cannot be inferred from the 51 cases. Completing the other 169 would improve coverage of the preselected challenge strata, but would not make the set a random population sample or supply missing terrain labels.

Recommendation before more annotation: revise the rubric to distinguish (a) support on the known `y=0` plane, (b) apparent support on an elevated/unknown surface, (c) sliding/rolling contact, (d) no contact, and (e) unobservable/ambiguous. If the goal is specifically fixed-floor CRF validation, elevated-surface cases should be ambiguous or separately analyzed. For the full seven-state model, label support region and sticking/sliding from a temporal window, with an explicit unknown option. Ideally use two independent annotators and adjudicate disagreements.

## Floor/terrain modeling decision

Not modeling floor position is not a blocker for a narrow flat-ground CRF whose operating assumption is a known plane at `y=0`. It is a major blocker for claims about physical contact across stairs, platforms, sloped floors, or coordinate offsets.

A per-clip scalar floor height could model a global offset, but cannot represent stairs or variable terrain. A terrain-aware version would need a support surface `h(x,z)` or a compact time-varying/region-based terrain variable, shared consistently across both feet and constrained by a prior. Otherwise the model can explain arbitrary foot positions by moving the inferred floor. Foot motion alone is not sufficient to uniquely identify terrain in all clips; independent video, terrain labels, force/contact data, or strong assumptions are needed for validation. The teacher and physics loss would then need to condition on/infer this terrain variable, and text-only inference would need a compatible terrain prior or a narrower scope.

## Suggested next steps

1. **Lock the evaluation target.** Decide whether “contact” means contact with a fixed `y=0` floor, any support surface, or no-slip/sticking. Do not score those as interchangeable.
2. **Use the 51 labels for a qualitative error review.** The most informative issues are the three predicted sliding cases labeled no-contact and the elevated contacts labeled contact. Keep the answer key closed until the intended blind review is complete.
3. **Revise annotation categories** before asking the user to label more. For full seven-state evaluation, use short temporal windows and separately mark support region, sticking/sliding, and ambiguity.
4. **If stronger validation is required, finish the 220-case stress test** with at least a second independent annotator. Report per-stratum and per-state metrics, uncertainty clustered by motion, and calibration. Do not present the stratified results as unbiased population metrics.
5. **Keep CRF validation separate from generator validation.** First establish whether the teacher labels match independent review. Then test MARDM control with paired true, shuffled, and plausible alternative verified schedules, matched random seeds, physical metrics, and motion-quality controls.
6. **For terrain claims, either add and validate a terrain variable or explicitly scope the paper to a known flat plane.** The current PDF does not contain floor modeling.
7. **Correct the root README** to reflect the existing ground-penetration path while clearly stating that contact-aware physics is pending.

## Important paths

- Methods draft: `Phys_Informed_MDM_contact_aware_MARDM.pdf`
- Packaged CRF/VAE: `models/foot_contact_vae/`
- HMM/CVAE utilities: `models/contact_cvae.py`
- Physics-aware MARDM: `models/PhysMARD.py`
- Blinded review instructions: `/disk4/jaehoon/MARDM/analysis/contact_label_audit/review/README.md`
- User-facing form: `contact_review_form/index.html`
- Form server and tunnel instructions: `contact_review_form/server.py`, `contact_review_form/README.md`
- Oct 29 integration/pilot decision: `/disk4/jaehoon/MARDM/analysis/contact_cvae_sandbox/reports/physmard_next_step_decision.md`

---

**Carry-forward caution:** The hidden review answer key was not consulted. The user’s labels are a valuable first human review, but they are one annotator’s judgments from kinematic renderings, not independently adjudicated ground truth.
