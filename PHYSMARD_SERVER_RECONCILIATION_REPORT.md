# PhysMARD server reconciliation report

**Investigation date:** 2026-12-03 (Asia/Seoul)  
**Scope:** Read-only local S3-side recovery investigation. No training, checkpoint changes, repository operations, or bulk transfers were performed.

## Executive summary

S3 is operational and its large research volumes are mounted: `/disk1` (13 TB, only ~70 GB free), `/disk2` (1.8 TB, ~1.7 TB free), `/disk3` (7.3 TB, ~869 GB free), and `/disk4` (7.3 TB, ~370 GB free). Several MARDM research trees survive, including October diffusion/physics runs under `/disk1/jaehoon/MARDM/checkpoints/t2m` and extensive November analysis under `/disk4/jaehoon/MARDM/analysis`. The repository checkout has substantial uncommitted work and must be preserved.

The packaged structured foot-contact VAE at `models/foot_contact/checkpoints/humanml3d_best.pt` exactly matches the historical packaged-teacher hash `0a6b22…ced16f`. Its sidecar identifies the original raw checkpoint hash `0665bd…b2ebb`, source commit `b87b2bd`, and conversion provenance. The original raw checkpoint itself was not located in the inspected paths, so original raw recovery is not yet established. The package is a trained structured contact VAE; it should not be conflated with the separate historical multilevel B6 teacher without checking model/source identity.

The specifically cited mature 24k/36k/48k direct-z0 model and associated 145-item evaluations were not found in inspected S3 paths. A different direct-z0 training pilot is present: `/disk1/jaehoon/MARDM/checkpoints/t2m/z0u_{A_control,B_r0.1,C_r0.3,D_r1.0}` contain 3k/6k/9k/12k checkpoints, training logs and evaluation artifacts dated Nov. 21–22. The nearby `stab_z0_*` experiments and later analyses address estimator stability and objectives. These do not prove survival or absence of the historical 48k model outside searched roots.

The configured SSH alias `fatcat` could not connect: it attempted `ws1.csie.ntu.edu.tw`, which failed DNS resolution (`Temporary failure in name resolution`) and then closed key exchange. Consequently, no Fatcat-side inventory, comparison, migration size, or destination-specific plan can be certified. Bulk migration was not attempted. S3 has adequate capacity on `/disk2` or `/disk3` for a selective import, but not a comfortable margin on `/disk1` or `/`.

**Immediate research recommendation:** do not restart training yet. First restore SSH access to Fatcat, locate and verify the 48k direct-z0 evidence and original raw B6/contact-teacher source, and finish a matched evaluation of extant checkpoints. If 48k survives, evaluate it and its final raw/EMA results before deciding whether to use it. Current local evidence does not identify the last pre-outage experiment or planned next experiment with confidence.

## Investigation limits and machine state

- Local host: `S3`, user `sogang`, workspace `/home/sogang/jaehoon/MARDM`.
- Mounts observed with `df -hT`: `/disk1` 13 TB / 70 GB free; `/disk2` 1.8 TB / 1.7 TB free; `/disk3` 7.3 TB / 869 GB free; `/disk4` 7.3 TB / 370 GB free; root 879 GB / 30 GB free (97%). These free-space figures make `/disk2` the preferred import destination pending quota and directory checks.
- `nvidia-smi` failed with “couldn't communicate with the NVIDIA driver.” Hardware/driver visibility was not further diagnosed; this report makes no claim that the host lacks GPUs. No project Python CUDA probe was run.
- No filesystem health or SMART utilities were run; mounted volumes were readable in directory listings, but this does not certify disk health or filesystem integrity.
- `rsync` availability on either host could not be checked because SSH failed; S3 `command -v rsync` was not independently run.
- No model environment/CUDA probes were run.
- The initial `find .. -name AGENTS.md` produced no visible result before the subsequent listing; supplied AGENTS instructions were followed.

## Immediate pre-outage status

### What is established

The tracked repository history reaches commit `eb7980a` (“Add text contact prior distillation trainer”), timestamped Nov. 20, 2026 17:43 +09:00. The preceding commit `d19538f` added contact-conditioned PhysMARD training. Earlier commits from Oct. 8–10 added DDPM defaults, clean prediction exposure, a physics-loss scaffold, sequence-total VLB, ground likelihood, and DDIM clean estimates. On Nov. 21–22, S3-hosted z0 objective runs reached 12,000 iterations according to logs and checkpoint naming; these dates are after the stated outage start and conflict with a straightforward interpretation that S3 was inaccessible from Nov. 24 onward only if this is pre-outage evidence (they are consistent with that date).

The available run log for `z0u_A_control` ends at iteration 12,000 and 100% of its configured 12,000 iterations, with validation loss 0.006. `z0u_D_r1.0` likewise reaches iteration 12,000 and validation loss 0.006. Evaluation logs and generated-motion/penetration assets exist for at least A, C, and D; their content needs structured review. The z0 variants have different objective/control labels, not proof that any one was selected.

### Unknowns that must not be guessed

1. Last completed experiment immediately before the outage: not identified; the last clearly timestamped S3-local research activity before Nov. 24 is the Nov. 21–22 pilot/analysis evidence, but repository timestamps and surviving files alone cannot establish the actual final action.
2. Last process still running at outage: unknown. No live historical process record was recovered.
3. Planned next experiment and adopted checkpoint: unknown from inspected local evidence.
4. The supplied 48k direct-z0 summary says four evaluations were in progress at 101/145, 51/145, 72/145, and 87/145. No matching evaluation completion record or result was located.
5. No verified final FID, R-precision, matching distance, diversity, or multimodality results for 36k/48k were recovered.
6. No evidence shows the 48k model was superseded, abandoned, or selected. No evidence establishes that the named model survives on S3.

## Historical direct-z0 recovery

Searches covered the MARDM repository, `/disk1/jaehoon/MARDM`, `/disk4/jaehoon/MARDM`, `/disk4/jaehoon/PhysMARD_experiments`, and relevant home research paths. The named 24k/36k/48k weights, raw/EMA pairs, optimizer states, associated config, and 145-row evaluation outputs were not found in those inspected trees. This is a bounded negative search, not proof of absence from all mounted disks, archives, backups, or remote Fatcat.

Found instead:

| Evidence | Location | Conclusion |
|---|---|---|
| 12k direct-z0/control checkpoints | `/disk1/jaehoon/MARDM/checkpoints/t2m/z0u_A_control/model/` | `it003000.tar`, `it006000.tar`, `it009000.tar`, `it012000.tar`, `latest.tar`; 12k run log completes. |
| 12k direct-z0 physics variant | `/disk1/jaehoon/MARDM/checkpoints/t2m/z0u_D_r1.0/model/` | Same checkpoint milestones; run log completes. |
| Other z0 objective variants | `/disk1/jaehoon/MARDM/checkpoints/t2m/z0u_B_r0.1`, `z0u_C_r0.3` | 12k checkpoint sets and logs exist. |
| Smaller stability runs | `/disk1/jaehoon/MARDM/checkpoints/t2m/stab_z0_*` | Logs, latest checkpoint and balance diagnostics exist. |
| Objective/estimator diagnostic | `/disk4/jaehoon/MARDM/analysis/pidm_terminal_timestep/report.md` | Reports epsilon x0 instability at terminal t=49 for a diagnostic; the native sampler structurally suppresses that estimate. It recommends excluding t=49 from the one-step physics estimator and recalibrating physics weight, subject to controlled validation. |
| GT-latent audit | `/disk4/jaehoon/MARDM/analysis/pidm_gt_latent_audit/report.md` | Local report recommends restricted physics timestep domain, parameter-gradient recalibration, and an explicit mask decision; these are diagnostics, not a completed training conclusion. |

No exact init procedure or full parameterization for the cited missing 48k artifact could be reconstructed. Inspect the existing source/config and serialized checkpoint metadata once the relevant file is located. Do not assume direct-z0 from a filename alone.

## S3 asset inventory

### Source and repository

- Canonical working tree: `/home/sogang/jaehoon/MARDM`, branch `main`, HEAD `eb7980a` (also `origin/main` in the local refs).
- Other local linked worktrees/branches observed: `MARDM-sliding` at `46e5cbf` and `analysis/fixed_contact_slide/worktree` at the same commit.
- Tracked working changes present in ten files, including diffusion, MARDM/PhysMARD, training/evaluation, and foot-contact inference/model code; three untracked test files exist. They were not changed by this investigation.
- S3 experiment snapshots and patches exist below `/disk1/jaehoon/MARDM/checkpoints`; source review and diagnostic work are below `/disk4/jaehoon/MARDM/analysis` and `private/` in the checkout.
- The local Git history shows Oct. 8–10 physics/VLB commits, Oct. 24–29 foot-contact packaging/cleanup, and Nov. 20 text-contact-prior/PhysMARD commits. No branch merge or repository reconciliation was performed.

### Teacher and contact model

- Packaged checkpoint: `/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt`, 108,305 bytes; SHA-256 exactly `0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f`.
- Sidecar `humanml3d_best.json` says this was converted from source checkpoint SHA-256 `0665bd3b676d34336d91ed237661c7da9cbe570a087a80e9051c2294034b2ebb`, source commit `b87b2bd…`, best validation ELBO 953.0833, 20 fps, 22 world-space joints in meters, hidden size 64, and a seven-state contact ordering. It describes removal/folding of zero context channels and fixed lookup/floor entries.
- Training manifest records original source path `/disk4/jaehoon/MARDM/analysis/joint_contact_physics/checkpoints/best.pt`, dataset `/disk4/jaehoon/HumanML3D`, and train/validation splits. The original raw file was not confirmed at that path in the audit; its expected hash is recorded in the package metadata.
- `models/foot_contact/training/config.yaml`: CUDA device `cuda:2`, seed 42, 1000 training clips, 30 validation clips, 200 epochs, batch 16 sequences, 8 geometry samples, learning rate 0.001. This config is the package-training config and does not by itself prove provenance for the separate historical B6 teacher or “fixed-scale” runs.
- The packaged VAE should not automatically be called the historical B6 teacher: verify class/state layout, emissions, inference implementation, and source before equating them.
- Geometry priors and teacher code are in the packaged repository. Original October fixed-floor reference, raw B6 weights, original calibration sidecars, and the A/B/C Fatcat teacher reconstructions have not been inventoried locally in this pass.

### Motion data and generative model

- `/disk4/jaehoon/HumanML3D` is explicitly referenced by the contact training manifest/config and exists as a dataset root in the training configuration; exact content equivalence to outage reconstructions was not tested.
- `/disk4/jaehoon/MARDM` contains MARDM analysis/research and checkpoints referenced in reports. `/disk1/jaehoon/MARDM/checkpoints/t2m` contains large original MARDM training/evaluation checkpoints, including October baselines and physics runs, November contact prior files, and 12k z0 runs.
- `/disk4/jaehoon/PhysMARD_experiments/objective_estimator_20261017` contains A/B/C/D objective-estimator experiment inputs and checkpoints, including 500-step endpoints; these are not the cited 48k backbone.
- Text-conditioned contact-prior files are present at `/disk1/jaehoon/MARDM/checkpoints/t2m/contact_prior/contact_prior_best.pt` plus train/validation teacher stats and a training log. Exact compatibility and selected provenance were not read from their full configs in this pass.
- The present audit does not establish survival of original AE, text encoder, original pretrained diffusion model, or all original generated motion arrays by exhaustive hashes.

## Original teacher and emission comparison

The packaged hash matches exactly; the package metadata ties it to the expected raw source hash. This is strong evidence that the packaged artifact was produced from a raw checkpoint with the stated hash, but only the packaged hash was independently recomputed here. Raw hash match remains unverified because the source file was not found/hashed.

No transformed emission values in physical units were extracted in this pass. Therefore the requested comparison table across October reference, final B6, defective Fatcat models, and arms A/B/C cannot be filled from local S3 evidence. The specific initial Fatcat inversion values came from the request and were not independently checked here. Do not attribute the reported inversion to initialization alone without matched source/config evidence.

“Fixed-scale” semantics, optimizer restart rationale, validation-best epoch 28 vs final epoch, and checkpoint selection were not resolved from original source/logs. Those details appear to concern Fatcat reconstruction records, which were unavailable remotely.

## Data equivalence, source, and math reconciliation

### Data equivalence

Original HumanML3D data are present/referenced on `/disk4`; no content hash comparison was made against Fatcat arrays. Fatcat arrays are therefore neither confirmed identical nor confirmed different. Before migration, compare per-file path/size/hash and split/normalization sidecars; avoid migrating data that is byte-identical or regenerable when original S3 assets are intact.

### Source reconciliation

S3 Git HEAD `eb7980a` is a coherent committed history through Nov. 20, while the working tree contains further uncommitted changes. The Oct. 8–10 source commits include sequence-total VLB, optional physics hooks and DDIM clean-estimate scaffolding; the Nov. 20 commits include contact-prior sampling, contact-conditioned PhysMARD and a prior-distillation trainer. The local status does not reveal which files correspond to outage-era Fatcat-only changes. Fatcat repo diff and untracked file audit are blocked by SSH.

The delivered local diagnostic reports are valuable findings: terminal epsilon-to-x0 singularity at t=49, parameter-gradient imbalance, and a mismatch between partial-mask implementation and the stated PDF all-mask formulation. These should be treated as hypotheses supported by bounded diagnostics, not as proof that a particular objective improves generation. The optional unilateral nonpenetration term and staircase behavior were not verified in recovered training runs.

### Mathematical formulation status

Evidence in code/history supports these statuses:

| Direction | Status visible on S3 |
|---|---|
| Variational latent foot geometry/contact-state inference | Implemented in packaged contact model; historical inference equivalence needs audit. |
| Text-conditioned contact prior | Distillation checkpoint/trainer and contact-conditioned PhysMARD commits exist; full generation benefit is not established here. |
| Contact-conditioned generation `p(z|g,s,c)` | Implemented in experimental/current code and minival/replay reports; not established as selected final formulation. |
| Sequence-summed VLB | Implemented in Oct. 9 commit `39a941b`; compatibility with later objectives/checkpoints requires controlled comparison. |
| Direct-z0 prediction | Current local changes and Nov. 21 z0 runs exist; historical mature 48k status remains unknown. |
| Probabilistic physical residuals | October and November runs/diagnostics exist; objective scale, timestep validity, mask choice and quality effects remain open. |
| Joint training vs two-stage fallback | Experimental code/replay evidence exists; no final adopted decision recovered. |

The manuscript/PDF source and professor correspondence were not available in this bounded local review, so code-to-manuscript discrepancies beyond those described in the local diagnostics remain open.

## Chronological research history (evidence-bounded)

| Date | Evidence | State |
|---|---|---|
| Oct. 8, 2026 | Git commits `bbe6014`, `2b59c13`, `229b9ed`, `0d5ab7d` | DDPM default, clean prediction exposure and physics scaffolding. |
| Oct. 9, 2026 | `39a941b` | Sequence-total VLB and terminal prior committed. |
| Oct. 10, 2026 | `5867c9d` through `46e5cbf`; checkpoints under `/disk1/.../checkpoints/t2m` | Calibrated ground likelihood, logging, gradient stabilization, timestep scaling and DDIM clean estimates; multiple physics/control runs saved. |
| Oct. 17, 2026 | `/disk4/jaehoon/PhysMARD_experiments/objective_estimator_20261017` | A/B/C/D short objective-estimator study, 500-step artifacts. |
| Oct. 24–29, 2026 | Git commits `4e8a1f5`, `f0a9e89`, `55b647d`, `afd61a4` | Frozen/package structured foot-contact VAE source; utilities tested and packaged. |
| Nov. 16–18, 2026 | `private/physmard_source_review`, minival/replay and gradient probe artifacts | Contact-conditioned design, source-port parity, generation minival and gradient diagnostics. |
| Nov. 20, 2026 | Commits `d19538f`, `eb7980a` | Contact-conditioned PhysMARD and text prior distillation trainer committed. |
| Nov. 21–22, 2026 | `/disk1/.../z0u_*` logs/checkpoints | Several direct-z0 objective arms reached 12k iterations; evaluation artifacts partially present. |
| Nov. 20–22, 2026 | `/disk4/.../pidm_gt_latent_audit`, `/pidm_terminal_timestep` | Diagnostic reports on x0 instability, gradient balance and masking. |
| Nov. 24 onward | Fatcat user-supplied history | Extensive recovery/reconstruction work described in request, not independently inventoried because SSH unavailable. |

The exact pre-outage last completed/running experiment, final evaluation review, checkpoint decision, and immediate planned next step remain unresolved. The requested 48k and 36k/48k evaluations may be in an unsearched archive or on Fatcat.

## Scientific findings reconciliation

- **Direct-z0:** S3 has 12k z0 arms and x0 stability diagnostics. They support further testing but do not resolve whether the missing 48k model is a better baseline. The native epsilon model’s terminal one-step x0 estimate can be unstable at t=49; that is a surrogate-estimator issue in the cited diagnostic, not evidence that native sampled generations fail identically.
- **N2b masking/noise/EMA:** not independently inventoried on S3 by experimental arm. No factorial-completion claim is made.
- **Floor/nonpenetration:** October calibrated-ground and later penetration metrics exist. A controlled ~11 mm floor-reference result and plantarl landmark distinctions were supplied in the request but were not reconstructed from S3 files in this pass. The optional unilateral penalty was not validated here through controlled training.
- **Teacher reconstruction:** Fatcat’s latent-emission degeneracy, calibrated initialization, A/B/C study and provisional B4103 result remain important comparison evidence as described by the user, but cannot be verified remotely. Recovery of the packaged S3 contact VAE does not automatically supersede or validate B4103; identify whether both represent the same model family first.
- **Staircase discrepancy:** unresolved. S3’s reported code/data/checkpoints may permit replay, but the original staircase visual package, calibrated floor sidecar, and exact historical teacher/inference pair were not located in this audit. Use original assets once found; do not infer a result from the current package alone.

## Checkpoint compatibility and authoritative asset recommendations

| Component | Historical evidence | Provisional recommendation |
|---|---|---|
| Canonical repository | S3 `main` at `eb7980a`, plus dirty worktree; Fatcat history unavailable | Preserve S3 tree and dirty diff as a baseline; compare Fatcat commit graph and files before choosing a merged authoritative source. |
| HumanML3D | `/disk4/jaehoon/HumanML3D` referenced by teacher manifest | Prefer original S3 assets after split, preprocessing and normalization hashes are confirmed. |
| Contact VAE packaged checkpoint | Exact expected package SHA-256 match | Preserve and use for package-specific experiments; verify raw source hash and do not equate it to B6 without model identity proof. |
| Original B6 teacher | Raw source expected hash listed in package metadata but not independently located; model family may differ | Search/read-only hash the original raw B6 path and verify inference replay before adoption. |
| Text contact prior | `contact_prior_best.pt` exists on S3 | Retain as experimental; validate teacher/data split and checkpoint compatibility. |
| Autoencoder | Large MARDM checkpoints/data trees exist | Identify exact checkpoint and normalization before selecting; no single authoritative AE established here. |
| Diffusion backbone | Oct. baselines and Nov. 12k z0 arms exist; cited 48k missing from bounded search | Do not select by update count alone; locate and compare 48k and 12k checkpoints under matched sampler/evaluation. |
| Parameterization | S3 current code includes epsilon defaults and direct-z0 experimental support | Record parameterization in config and checkpoint metadata; avoid inferring from filenames. |
| Diffusion objective | Sequence-summed VLB committed; later direct-z0 experiments exist | Keep objective alternatives as explicit experiment arms; audit objective/checkpoint compatibility before fine-tuning. |
| Physics objective | Probabilistic residual implementation and diagnostics exist | Restrict estimator validity and recalibrate only in a controlled experiment; keep native data objective unchanged as control. |
| Evaluation | Existing FID/penetration/evaluation infrastructure | Use matched prompt/split/seeds, quality and physical metrics, raw/EMA, and preserve all generated arrays. |
| Registry | Scattered manifests/logs/reports | Consolidate paths, hashes, git commit/diff, data versions, environment, and status in a machine-readable registry. |

## Migration plan (not executed)

### Destination

Proposed isolated destination after checking existing path and quota:

`/disk2/jaehoon/physmard_fatcat_import_20261203/`

`/disk2` has about 1.7 TB free in the observed `df` snapshot. Recheck immediately before transfer. Keep imports separate from original trees and preserve relative paths under category subdirectories.

### Manifest categories

The Fatcat source list is explicitly provisional because remote inspection failed. No transfer sizes can be responsibly claimed yet.

| Category | Planned inclusion | Estimate/status |
|---|---|---|
| Essential | Unique scripts/source snapshots, reports, configs, registries, numerical results, small sidecars | Unknown until Fatcat inventory. Transfer after per-file conflict checks. |
| Important archives | Teacher A/B/C checkpoints, replay bundles, synthetic fixtures, annotations, visual-review packages | Potentially large; include all nine checkpoints and provenance if unique. Size unknown. |
| Optional | Regenerable figures, redundant visualizations, intermediate debug output | Exclude by default; add only when not reproducible or useful as review evidence. |
| Redundant | Byte-identical S3 assets, caches, environments, temp files, credentials | Exclude. Do not traverse symlinks. |

The S3 import destination has ample capacity for typical research artifacts, but total migration size and hard-link-aware unique size cannot be computed before Fatcat is reachable. The root filesystem should not be used for staging.

### Transfer protocol

`migrate_fatcat_to_s3.sh` is supplied as a guarded template. It consumes an explicit NUL-delimited manifest of source-relative paths, uses `ssh fatcat`, performs source and capacity checks, refuses any existing destination file, prints an rsync dry run first, and requires `EXECUTE_BULK_MIGRATION=YES` to transfer. It uses no `--delete`, does not follow symlinks, logs output, and verifies file count, bytes, and SHA-256 after transfer. It is intentionally not run. Populate its manifest only after remote review and report approval.

## Recommended next experiment and execution order

### Decision now

Do not immediately resume training. The strongest next action is a recovery evaluation, not a new model run:

1. Restore `ssh fatcat` DNS/connectivity and inventory the named Fatcat workspaces read-only; collect file lists, sizes, symlink/hard-link metadata, hashes for key assets, logs and manifests.
2. Search S3 archives/backups (including any additional research storage paths) for the 24k/36k/48k direct-z0 raw/EMA checkpoints, evaluation job records, and original raw teacher. Verify exact hashes and checkpoint update counters.
3. Review completed S3 12k z0 evaluation artifacts and the historical 48k four-job evaluation outputs; complete only evaluations proven interrupted/incomplete and necessary to select a starting checkpoint.
4. Compare original teacher and Fatcat B4103 using a matched inference replay on the same motions, geometry prior, floor calibration, and visualization set. Resolve model-family identity before using either for physics fine-tuning.
5. Confirm data/preprocessing and AE compatibility by hashes/normalization, then run a small matched validation-only compatibility probe, not training.
6. After the report and migration manifest are reviewed, selectively import unique Fatcat assets; use the guarded script and verify hashes.
7. Only then choose a controlled training experiment. Candidate: matched data-only vs physics-informed fine-tuning from the strongest verified mature direct-z0 checkpoint, with same teacher/data/config/seeds and only the physics term differing. Evaluate generation quality (FID, R-precision, matching distance, diversity/multimodality), per-timestep x0 error, physical residuals, foot skating, joint/plantar penetration, raw and EMA weights, and visual staircase/contact cases. Prerequisites include identifying 48k provenance, selected teacher, valid timestep/mask rule, calibrated physics coefficient, and active GPU/Python environment.

The one-step terminal estimator evidence argues against using an unmodified t=49 x0 probe; the local report’s proposed t≤48 restriction and matched gradient recalibration should be tested separately from mask choice. The proposed training study is not executed here.

## Direct answers to requested conclusions

1. Last completed pre-outage experiment: **not established**; S3-local z0 arms complete at 12k on Nov. 21–22.
2. Last running/interrupted experiment: **unknown**; no process/job record recovered.
3. Next planned test: **unknown** from S3 evidence.
4. 48k direct-z0 survival: **not located in bounded S3 search; unconfirmed**.
5. 36k/48k evaluations finished: **unknown; final results not found**.
6. Final generation-quality results: **not recovered**.
7. Preferred checkpoint selected: **not established**.
8. Later experiment superseded it: **not established**; local 12k z0 arms are distinct and do not prove supersession.
9. Original contact teacher survived: packaged contact VAE survives; original raw teacher/B6 identity is **unconfirmed**.
10. Raw/package hashes: packaged hash matches exactly; raw hash **not independently checked**.
11. Original emission parameters: **not extracted**.
12. Fixed-scale procedure: **unresolved**; original logs/config unavailable in this audit.
13. Original motion data: HumanML3D exists at the referenced S3 path; full integrity/provenance not certified.
14. Fatcat arrays identical to S3: **not compared**.
15. Original text-conditioned contact prior: S3 `contact_prior_best.pt` exists; whether it is the requested original checkpoint is **unconfirmed**.
16. Original PhysMARD checkpoints: October MARDM/physics checkpoints survive; specific historical mature direct-z0 checkpoint remains unlocated.
17. Repository histories: S3 has committed history through `eb7980a` plus dirty worktree; Fatcat history unavailable.
18. Genuine Fatcat methodological improvements: cannot independently classify without remote diff. S3-local objective/estimator analyses are useful diagnostics.
19. Redundant reconstruction tasks: recovery of the packaged structured contact VAE is partly redundant for its package artifact; the B6/raw teacher reconstruction is not shown redundant.
20. Fatcat findings that remain valid: preserve as described by request, but external verification is blocked; local terminal-estimator diagnostics remain useful within their sample/config limits.
21. Findings needing original re-evaluation: teacher emissions/visual behavior, staircase shaking, data equivalence, mature backbone quality, and objective compatibility.
22. Staircase discrepancy resolved: **no**.
23. Mature backbone compatibility with newer objective: **not established**; architecture/objective/checkpoint metadata must be checked.
24. Remaining conflicts: manuscript vs code, B6 vs packaged contact VAE identity, mask semantics, valid physics timestep domain, VLB vs epsilon/direct-z0 objectives, and checkpoint choice.
25. Artifacts to transfer: unique Fatcat code, reports/results/configs, all meaningful checkpoints and provenance, selected review/replay packages; exact paths/sizes await remote inventory.
26. Migration size: **unknown** until Fatcat is reachable.
27. S3 capacity: adequate on `/disk2` for a selective import in the observed snapshot; recheck before transfer.
28. Authoritative assets: provisionally preserve S3 originals and current dirty tree; adopt only after hash/source compatibility checks. Retain Fatcat reconstructions as comparison artifacts.
29. Before training: recover remote evidence, verify 48k and teacher, reconcile data/AE/config, review migration report, and verify GPU plus intended Python CUDA environment.
30. Best next experiment: first complete matched evaluation/recovery; then controlled data-only vs physics fine-tuning from the best verified mature backbone with a selected teacher and calibrated estimator.

## Supporting files

- `server_asset_inventory.json`: bounded local inventory and environment facts.
- `checkpoint_provenance.csv`: selected checkpoint evidence and unresolved provenance.
- `data_equivalence_manifest.json`: data roots and comparison status.
- `source_reconciliation.json`: Git state and local change inventory.
- `experiment_timeline.json`: chronological evidence records.
- `migration_manifest.json`: provisional categories; Fatcat rows pending remote access.
- `migration_checksums.sha256`: verified packaged teacher hash only.
- `migrate_fatcat_to_s3.sh`: guarded, unexecuted transfer template.

## Recommended execution order

Reconnect Fatcat → inventory and hash evidence → locate/check S3 archives → resolve original teacher and mature diffusion checkpoint → review/evaluate completed artifacts → compare methods and reconcile manuscript → finalize destination and explicit transfer manifest → run guarded bulk migration after review → select and run the next controlled experiment.
