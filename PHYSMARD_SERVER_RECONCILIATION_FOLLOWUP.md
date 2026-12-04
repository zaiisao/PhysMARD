# PhysMARD — Targeted reconciliation follow-up

**Prepared:** 2026-12-03  
**Scope:** Recovery and reconciliation of the original S3 research state, November 21–22 direct-z0 runs, original packaged contact teacher, bounded staircase replay, HumanML3D/contact-prior assets, and Fatcat findings. No training, canonical source edits, checkpoint replacement, merge, or bulk migration was performed.

## Executive findings

The last established pre-outage result was a controlled, single-seed 12,000-update comparison of direct clean-latent prediction with uniform contact-physics penalties. Increasing the calibrated penalty improved saved-motion contact-height adherence and reduced penetration. Skating moved non-monotonically, airborne fraction fell, and the available runs did not report FID, R-precision, matching distance, diversity, or multimodality. Therefore the highest coefficient (D) is the best of these runs on the measured physical metrics, but there is no evidence that it is the best overall generator.

All four November arms began from the same mature 48k EMA direct-z0 backbone, with new adapter parameters and identical training setup. The 48k model was a historical precursor, not an alternate initialization: its EMA checkpoint is explicitly logged as the common November initializer.

The exact original packaged contact teacher is present and usable. Its transformed emissions are physically sensible and differ sharply from the defective Fatcat replacement. The original raw training checkpoint was also found at the expected path and its expected SHA. Current packaged B6 consumes the components preserved by the package; an inference-only replay on the two original S3 staircase clips succeeded using the original package and current unrestricted B6. Raw-checkpoint recovery is not a prerequisite for packaged B6 replay. One meaningful caveat remains: packaging dropped the raw model’s −1.09 cm floor buffer, while current B6 uses floor zero, so the replay validates the packaged/current B6 convention rather than bit-for-bit raw-likelihood coordinates.

Fatcat SSH connectivity was an execution sandbox restriction rather than a remote host outage. Its checkout is clean and at exactly the S3 canonical commit. Fatcat contains distinct diagnostic results and selective migration candidates, but no bulk import was run because the proposed `/disk2` destination is read-only in this execution context.

## 1. Environment and preservation

### Connectivity and GPU visibility

- `ssh -G fatcat` resolves to user `jaehoon`, host `140.112.170.38`, port `2202`, via `lab-jump`; `ssh -G lab-jump` identifies `ws1.csie.ntu.edu.tw`.
- Ordinary sandbox DNS lookup and initial SSH failed. An authorized SSH attempt subsequently connected, showing this was a local execution/network permission boundary, not evidence that Fatcat was down.
- `command -v rsync` returned `/usr/bin/rsync` on both S3 and Fatcat.
- On S3, `nvidia-smi` failed with “couldn't communicate with the NVIDIA driver.” NVIDIA kernel modules 550.90.07 were present, but no `/dev/nvidia*` device nodes were visible. In the intended environment `/disk4/anaconda3/envs/MARDM/bin/python`, PyTorch was 2.2.0 and `torch.cuda.is_available()` was false. This establishes GPU unavailability in this execution environment, not absence of physical GPUs on the host.
- Fatcat’s GPUs were visible (an A6000 and three RTX PRO 6000 Blackwell devices), but were already 93–100% utilized with approximately 43–92 GB occupied. No workload was started there.
- S3 mount free space observed: `/disk1` about 70 GB, `/disk2` about 1.7 TB, `/disk3` about 782 GB, `/disk4` about 370 GB; root was 97% full. `/disk2` is mounted read-only here, owned `nobody:nogroup`, and failed a write-permission check. Thus the suggested import target is not writable from this context.

### Archive and canonical tree

Before the authorized inference replay, a non-destructive snapshot was created at `/tmp/physmard_state_archive_20261203/`. It contains a Git bundle, binary-capable unstaged diff, staged diff (empty), repository status, hashes, and the relevant untracked tests and support reports. Credentials and regenerable data were excluded. `/disk2` was not used because it is read-only here.

The canonical checkout remained unchanged by this investigation. Its HEAD is `eb7980ac7fd480612be330bd5b68bbb7d84c4639`. It has ten pre-existing modified tracked files and three untracked test files, described in §7. The replay outputs and this report are additional untracked research artifacts. No tests were run.

### Post-commit source changes and experiment dependence

The ten modified source files are working-tree changes relative to the canonical HEAD, and the archive preserves their exact diff. They form a coherent direct-x0/physics-training implementation, plus teacher inference efficiency and metadata support. The November runs depend on this modified implementation: direct xstart, partial masking, worker-side teacher labels, the coefficient calibration/balance logging, and the corresponding checkpoint flags are part of their recorded commands. The three untracked tests document intended behavior for physics weighting, worker/parallel teacher partition equivalence, and xstart prediction/sampling. No evidence found in the checkout attributes individual modifications to specific author/time commits; their pre-outage provenance is the archived working-tree state, not a committed history entry.

## 2. What was being tested: November 21–22 direct-z0 runs

### Arms and exact protocol

The four runs are:

- `z0u_A_control`
- `z0u_B_r0.1`
- `z0u_C_r0.3`
- `z0u_D_r1.0`

Each trained 12,000 updates and saved checkpoints at 3k, 6k, 9k, and 12k. Final training logs confirm completion for all four. All used EMA weights for the completed physical evaluation. B has only a partial evaluation startup log and no completed result artifact.

The hypothesis was that a uniform contact-physics penalty, at several coefficients calibrated against the data gradient, would improve physical plausibility of motions generated by a direct clean-latent predictor. This was a dose comparison with one shared seed, not a multi-seed study.

| Setting | All arms | A control | B `r0.1` | C `r0.3` | D `r1.0` |
|---|---|---:|---:|---:|---:|
| Initialization | Same 48k EMA direct-x0 checkpoint; new adapter parameters | same | same | same | same |
| Prediction/data target | Direct clean latent (`xstart`), MSE; no VLB | same | same | same | same |
| Training budget | 12,000 updates; checkpoints 3k/6k/9k/12k | same | same | same | same |
| Seed / batch | 3407 / 64 | same | same | same | same |
| Optimizer | AdamW, betas (0.9, 0.99), lr 1e-4, weight decay 1e-5 | same | same | same | same |
| Warmup / schedule | 500-update warmup; MultiStepLR milestone 50k, so no decay by 12k | same | same | same | same |
| Clip / EMA | grad clip 1.0 / EMA 0.9999 | same | same | same | same |
| Timestep/noise | One sequence-shared uniform timestep among 50; four noisy copies | same | same | same | same |
| Mask / teacher | Partial physics mask; original packaged contact teacher labels; worker pipeline | same | same | same | same |
| Contact prior | Loaded for text-only contact evaluation; not used to generate teacher training labels | same | same | same | same |
| `c` coefficient | — | 0 | `2.960429727238864e-7` | `8.881289181716591e-7` | `2.960429727238864e-6` |
| Arm label meaning | Target physics/data gradient norm ratio from matched `c=1` calibration | 0 | 0.1 | 0.3 | 1.0 |

The `r` suffix denotes the target *gradient norm ratio* at calibration; it is not the scalar physics-loss/data-loss ratio. The implemented physics term is uniform `c × R_contact`, with optional penetration likelihood disabled. Standard partial masking was used, not all-coordinate masking. Physics DDIM reduced steps were zero. The teacher supplies geometry, contact-state labels, support heights, and state information on recorded motions. The text prior distills the teacher’s HMM state posteriors and is used in evaluation, not as the training-label source.

### Completed physical evaluation (EMA)

The available evaluation JSONs for A, C, and D report the following. B did not finish evaluation. Values are reproduced at available precision.

| Metric | A control | C `r0.3` | D `r1.0` |
|---|---:|---:|---:|
| Text-only penetration rate | 0.007329 | 0.001061 | 0.000801 |
| Text-only mean penetration depth | 0.1194 mm | 0.01735 mm | 0.01299 mm |
| Text-only skate speed | 0.23786 m/s | 0.24304 m/s | 0.22875 m/s |
| Text-only skate ratio | 0.08984 | 0.09287 | 0.08631 |
| Text-only near-floor fraction | 0.45281 | 0.45102 | 0.46790 |
| Text-only airborne fraction | 0.08775 | 0.04995 | 0.03276 |
| Teacher-conditioned penetration rate | 0.006262 | 0.000623 | 0.000486 |
| Teacher-conditioned mean penetration | 0.10133 mm | 0.00940 mm | 0.00654 mm |
| Teacher-conditioned skate speed | 0.23619 m/s | 0.23916 m/s | 0.22637 m/s |
| Teacher-conditioned skate ratio | 0.09019 | 0.09455 | 0.08862 |
| Teacher-conditioned near-floor fraction | 0.45555 | 0.45125 | 0.46866 |
| Teacher-conditioned airborne fraction | 0.09145 | 0.05845 | 0.04346 |
| Adherence height / active coordinate | 8.031 | 6.299 | 3.566 |
| Adherence pitch / active coordinate | 1.241 | 0.748 | 0.515 |
| Adherence velocity / sequence | 4020 | 3014 | 2124 |
| Total adherence / sequence | 7540.4 | 5711.8 | 3687.3 |
| Stance agreement | 0.8445 | 0.8665 | 0.8764 |

The physical ground-truth reference has zero penetration, skate speed 0.10261 m/s, skate ratio 0.04947, and airborne fraction 0.0798. The evaluation outputs do not include FID, R-precision, matching distance, diversity, multimodality, maximum penetration, or plantar-specific penetration. The available records are EMA evaluations; there is no matched raw-versus-EMA quality table. No per-timestep latent-error table was reported for these 12k arms.

Interpretation: D is strongest on the reported penetration, adherence, and stance metrics. C is worse than A on skating speed/ratio; D improves those skating values relative to A but remains far from the ground-truth reference. Airborne fraction decreases as the coefficient rises. The result supports improved measured contact adherence and reduced penetration, with a mixed skating/airtime trade-off. It does not establish overall generation-quality improvement or statistical significance.

### Gradient balance and stability evidence

There are 240 balance-log rows for each B/C/D arm. Median measured gradient statistics:

| Arm | Median data grad norm | Median physics grad norm | Median physics/data ratio | Median cosine |
|---|---:|---:|---:|---:|
| B `r0.1` | 0.0108489 | 0.0003793 | 0.03439 | 0.08351 |
| C `r0.3` | 0.0108807 | 0.0008645 | 0.08344 | 0.08151 |
| D `r1.0` | 0.0109852 | 0.0021413 | 0.19803 | 0.07965 |

At update 50 the respective ratios were about 0.0861, 0.1979, and 0.4383. Actual median ratios were below target after training; the data/physics gradient directions were weakly aligned. These logs do not show exploding gradients, but D’s physics contribution became appreciable. The 400-update `stab_z0_*` exploratory runs are not 12k results and cannot be used as final arm outcomes.

## 3. Stability work and chronology

The 12k November runs used direct xstart prediction. Historical epsilon-prediction diagnostics identified a separate terminal-step issue: with `alpha_bar[49] ≈ 9.71e-7`, converting epsilon error to x0 amplifies error by roughly 1015. An epsilon RMSE of 0.006 at that step corresponds to about 6.18 x0 RMSE. Native iterative sampling has additional denoising steps and does not behave like this single-step physics estimator.

By comparison, the mature direct-x0 backbone’s measured clean-latent RMSE at t49 was about 0.175. This is not a reason to exclude timestep 49 from direct-x0 training. The diagnostic concerns epsilon-to-x0 conversion, not the direct xstart target. Fatcat’s later S7 direct-x0 VLB experiments separately found that VLB improved scale balance but left gradient directions weakly aligned. That finding is distinct from the November xstart-MSE coefficient comparison.

The local `stab_z0_*` records are short 400-update exploratory probes (final measured ratios approximately 0.061, 0.196, 0.432; loss around 0.007), not completed model comparisons. The PIDM terminal-timestep and GT-latent audits establish the estimator amplification and latent-scale concerns; they do not overturn the direct-x0 November results. The materials inspected do not establish a post-November 22 completed 12k continuation. The unresolved point on November 24 was whether a physics-weighted direct-x0 model could retain text-to-motion quality while improving contact, especially under controlled evaluation and more than one seed.

## 4. Historical 48k direct-z0 backbone

The mature backbone survives at `/disk4/jaehoon/MARDM/analysis/xstart_pilot/runs/xstart_ext2`. It includes 30k, 36k, 42k, and 48k checkpoints, `init_z0_48k_ema.tar` (~1.18 GB), `step48000.tar` (~2.37 GB), a completion record for 48,000 steps, and complete four-item evaluation JSONs at 36k and 48k for raw and EMA models. Each evaluation uses one repeat; there is no multimodality result.

The pilot converted the prediction head from epsilon to xstart by resetting that output head, while retaining a frozen autoencoder and the native MARDM objective. It did not use PIDM. Recorded setup: batch 64, seed 3407, AdamW betas 0.9/0.99, learning rate 1e-4, weight decay 1e-5, 500 warmup steps, 48k updates.

| Checkpoint | FID ↓ | R-precision top1 ↑ | top2 ↑ | top3 ↑ | Matching ↓ | Diversity | CLIP ↑ | RMSE t0 | t10 | t48 | t49 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 36k raw | 0.842686 | 0.438147 | 0.633836 | 0.740086 | 3.563690 | 10.217075 | 0.605092 | 0.043233 | 0.080885 | 0.178875 | 0.179194 |
| 36k EMA | 0.524860 | 0.465302 | 0.660129 | 0.767026 | 3.391263 | 10.353027 | 0.627275 | 0.038809 | 0.078651 | 0.175042 | 0.175358 |
| 48k raw | 1.092289 | 0.443750 | 0.632112 | 0.739224 | 3.616789 | 9.880238 | 0.601546 | 0.042975 | 0.081627 | 0.179423 | 0.179809 |
| 48k EMA | 0.484689 | 0.473707 | 0.663362 | 0.764871 | 3.388191 | 10.225098 | 0.629239 | 0.038781 | 0.078960 | 0.174736 | 0.175065 |

48k EMA has best FID, top1, and matching distance; 36k EMA is slightly better on top2/top3 and diversity. These single-repeat results do not prove the 48k endpoint is universally best. The key provenance point is conclusive: November training logs explicitly load `init_z0_48k_ema.tar`, so November’s four 12k runs fine-tuned the older mature backbone rather than starting from an independent initialization. The 48k backbone was reused, not superseded before the November experiment.

## 5. Original contact teacher: checkpoint, transformed parameters, and B6

### Checkpoint provenance and parameter transforms

The raw checkpoint exists at `/disk4/jaehoon/MARDM/analysis/joint_contact_physics/checkpoints/best.pt`, SHA-256 `0665bd3b676d34336d91ed237661c7da9cbe570a087a80e9051c2294034b2ebb`, matching the expected digest. The packaged checkpoint is `models/foot_contact/checkpoints/humanml3d_best.pt`, SHA-256 `0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f`. Raw source commit: `b87b2bdf6af961ac8eec5ed476af36d4842dc161`; best validation ELBO 953.0833.

The original training used fixed-scale then scale-finetuning stages, nominally 100 epochs each. The initial run stopped at epoch 31 and restarted from the best epoch-28 weights with a fresh optimizer and 69 further epochs, followed by 100 scale-finetune epochs. It used batch 16, eight geometry samples, Adam lr .001, gradient clip 10, hidden width 64, seed 731, and train/validation/test clip counts 1000/30/50 with split seeds 1/2/3. The recorded GPU was RTX A6000. These are historical training records; no training was repeated.

The packaged model was produced by removing four zero context input channels, folding zero-input prior layers into static logits, and dropping lookup buffers and the floor buffer. A direct mapping check found all retained mapped parameter values bit-exact: prior initialization/transition, geometry buffers, first five encoder channels, conv/head weights, normalization, and emission parameters. The package therefore preserves the parameters needed by current inference without a numerical adapter. However, raw `emission.floor_height` is −0.0109 m; the package omits it and current B6 uses floor zero. The difference is a 1.09 cm coordinate reference for strict raw-likelihood equivalence. The package is sufficient for reproducing packaged/current B6 behavior, but it does not restore the omitted raw floor convention.

Physical parameters below are after the historical implementation’s actual softplus/mean transforms:

| Emission parameter | Original package value |
|---|---:|
| Contact-height SD | 0.01009057 m |
| Air-height mean offset above floor | 0.14821462 m |
| Air-height SD | 0.16110949 m |
| Flat-pitch SD | 0.02634929 rad |
| Nonflat-pitch mean | −0.5888952 rad |
| Nonflat-pitch SD | 0.37233150 rad |
| Sticking-speed SD | 0.01621254 m/s |
| Sliding-speed SD | 0.5 m/s (fixed) |
| Free-speed SD | 1.350595 m/s |

The air mean is an offset above the reference floor. With packaged floor zero, its absolute mean is 0.14821 m; applying the raw −0.0109 m floor gives 0.13731 m. Contact is modeled tightly around the support plane, while airborne height and free speed have broad distributions. Flat pitch is tightly concentrated, while nonflat pitch centers around a downward-tilted configuration. Sticking expects low speed; sliding allows substantially higher speed; free motion is broad.

### Geometry, posterior, state, and normalization

Geometry prior means (left and right feet, in the model’s feature coordinate order):

- left: `[-0.05739966, -0.55548733, 0.87420255, -0.17766558, 1.40248096, 0.05602076]`
- right: `[-0.11404563, -0.49649781, 0.85878289, -0.19065766, 1.40809584, 0.00387205]`

The corresponding stored 6×6 covariance matrices are:

```text
left = [[ 2.4693922e-4, -2.4491243e-5,  1.0858248e-4,  5.5328179e-5, -2.1249968e-4, -6.7144538e-5],
        [-2.4491243e-5,  9.9093086e-5, -6.7524103e-5,  1.5649553e-5, -8.8056659e-6,  2.9464756e-5],
        [ 1.0858248e-4, -6.7524103e-5,  8.8839309e-4,  1.9976631e-4, -1.6330148e-4, -7.4100572e-5],
        [ 5.5328179e-5,  1.5649553e-5,  1.9976631e-4,  9.7014403e-5, -7.4845622e-5, -1.5083515e-5],
        [-2.1249968e-4, -8.8056659e-6, -1.6330148e-4, -7.4845622e-5,  3.7888906e-4,  1.0856895e-4],
        [-6.7144538e-5,  2.9464756e-5, -7.4100572e-5, -1.5083515e-5,  1.0856895e-4,  7.0520604e-5]]
right = [[ 9.9812802e-5, -1.6552423e-5,  6.2664018e-5,  2.4239378e-5, -4.1634881e-5,  4.4246626e-6],
         [-1.6552423e-5,  4.3749846e-5,  3.5953997e-6,  3.5318960e-6, -4.7156577e-6,  5.4997341e-5],
         [ 6.2664018e-5,  3.5953997e-6,  1.1862820e-4,  4.7059078e-5, -4.6089473e-5,  3.9082446e-5],
         [ 2.4239378e-5,  3.5318960e-6,  4.7059078e-5,  8.7538305e-5,  5.9791214e-6,  3.4843917e-5],
         [-4.1634881e-5, -4.7156577e-6, -4.6089473e-5,  5.9791214e-6,  1.6020979e-4,  2.2019838e-5],
         [ 4.4246626e-6,  5.4997341e-5,  3.9082446e-5,  3.4843917e-5,  2.2019838e-5,  1.9353749e-4]]
```

Feature normalization means are `[0.101056136, 0.045520887, -0.408011496, 0.406428754, 0.395050257]`; standard deviations are `[0.106682949, 0.099623621, 0.263508141, 0.825427472, 0.899411619]`.

The geometry posterior emits 27 values: six standardized mean offsets and 21 lower-triangular covariance parameters. Diagonal Cholesky values are exponentiated; off-diagonal entries are used directly. The resulting Cholesky factor is applied around the geometry prior mean. This is a learned distribution over foot geometry, not a single replacement geometry file.

State order is `airborne, flat_sticking, flat_sliding, forefoot_sticking, forefoot_sliding, toe_tip_sticking, toe_tip_sliding`. Initial probabilities are `[0.13612616, 0.65306038, 0.03214276, 0.05816156, 0.01176267, 0.06888541, 0.03986109]`. The transition matrix, in this state order, is:

```text
[[0.9177324, 0.0112794, 0.0252635, 0.0016121, 0.0144215, 0.0026257, 0.0270655],
 [0.0010649, 0.9665946, 0.0143984, 0.0018417, 0.0004810, 0.0116442, 0.0039753],
 [0.0449911, 0.2855306, 0.6203606, 0.0043170, 0.0164477, 0.0104108, 0.0179422],
 [0.0084837, 0.0123175, 0.0019681, 0.8276096, 0.1038760, 0.0131104, 0.0326347],
 [0.0249593, 0.0683573, 0.0507518, 0.2609508, 0.5865352, 0.0000001, 0.0084453],
 [0.0064385, 0.0129403, 0.0000183, 0.0021330, 0.0000000, 0.7815874, 0.1968824],
 [0.1463823, 0.0122307, 0.0052927, 0.0070857, 0.0004180, 0.1051827, 0.7234079]]
```

These are row-wise softmaxes of the stored transition logits, rounded to seven decimal places. The diagonal probabilities favor state persistence, while off-diagonal structure permits interpretable transitions among airborne, flat, forefoot, and toe-tip contact modes and their sticking/sliding variants.

### Comparison against defective and reconstructed teachers

The defective Fatcat replacement’s transformed emissions were contact SD 0.205656 m, air mean −0.008176 m, air SD 0.004480 m, flat-pitch SD 0.45699 rad, nonflat mean −0.32062 rad / SD 0.083569, stick SD 0.075893 m/s, slide SD 1.501211 m/s, and free SD 0.011814 m/s. These invert the original semantics in several important dimensions: contact is extremely loose, airborne height is nearly fixed at/below floor, flat pitch is loose, sticking is permissive, and free speed is tightly constrained.

The corrected A/B/C epoch-200 reconstructions have these transformed emission summaries:

| Reconstruction | Contact SD (m) | Air mean / SD (m) | Flat SD (rad) | Nonflat mean / SD (rad) | Stick SD (m/s) | Slide SD (m/s) | Free SD (m/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | .010072 | .166426 / .234359 | .024319 | −.556099 / .381684 | .004265 | .036473 | 1.24563 |
| B | .009940 | .155600 / .151400 | .080000 | −.430000 / .400000 | .016360 | .300000 | .800000 |
| C | .010120 | .173920 / .240290 | .030009 | −.571931 / .386730 | .009681 | .150002 | 1.34970 |

These reconstructions are useful calibration/recovery artifacts but are not exact substitutes for the original: all differ in one or more emissions and were trained as reconstructions. Since the exact original package and raw checkpoint are recovered, experiments whose sole purpose was to substitute A/B/C for the original teacher are redundant. The corrected B4103 fixed-physical checkpoint SHA is `fc4daa78e1d35c7123f6735051f7467eeca7acc0a9f3f8d84308cb79fd6dd504`; its nine epoch-200 checkpoints total 974,493 bytes.

### Is the package sufficient for B6?

Yes, for the historical/current packaged B6 inference path. B6 consumes the learned state/emission model, geometry posterior/prior, normalization, and transition/init parameters. Those required tensors survive the package conversion. The package removes components that are not needed for this inference path: four all-zero context channels, foldable zero-input prior layers, lookup buffers, and floor metadata. The original S3 B6 support-hypothesis implementation was located, along with standalone historical scripts and Fatcat’s archived B6 implementation. No calibration sidecar or reconstructed geometry is required for the current package path, and no deterministic adapter is required for the current loader. Use the original package directly.

The raw checkpoint is therefore not a prerequisite for reproducing the packaged B6 inference outputs. It remains relevant if the goal is strict comparison under the raw −0.0109 m floor convention or recovery of the original training state. The package itself must not be modified to compensate.

## 6. Original staircase replay

A bounded CPU inference-only replay used the original packaged teacher, original S3 motion arrays, current unrestricted B6 support-hypothesis implementation, seed 95095, one geometry draw per foot, no smoothing, and no floor snapping. It produced posterior archives and fixed-camera videos in `private/experiments/original_teacher_staircase_replay_20261203/`.

| Clip | Frames | Candidate levels (cm) | Hypotheses | MAP support set | Posterior mass on MAP set |
|---|---:|---|---:|---|---:|
| 005285 | 110 | 0, −1.6478, 18.9695, 41.1266, 61.6199, 84.8328 | 47 | Negative near-floor candidate plus all positive stair candidates; zero excluded | 0.9999997737 |
| 009035 | 123 | 0, 18.9921, 38.0417, 58.5022, 77.3370 | 31 | All five candidates | 1.0 |

For 005285 the posterior inclusion probability for the zero plane is `2.263e-7`; negative near-floor and all positive levels are approximately 1. For 009035 the posterior supports all listed candidate levels. These are model posterior probabilities, not independently verified accuracy scores.

| Replay summary | 005285 | 009035 |
|---|---:|---:|
| Mean contact probability | 0.833079 | 0.840119 |
| Conditional sticking occupancy | 0.708804 | 0.772986 |
| Conditional sliding occupancy | 0.261666 | 0.225136 |
| Flat / forefoot / toe-tip region occupancy | .288485 / .395048 / .286937 | .705682 / .063800 / .228641 |
| Contact level switches | 0 | 0 |
| Contact region switches | 15 | 22 |
| Top support-level confidence | 0.999999923 | 1.0 |

Historical intervals provide reference support candidates, not independent ground truth. In 005285, right-foot intervals R39–46, R64–68, R69–77 associate with levels about 0.62, 0.19, 0.19 respectively; left L11 and L55 associate with about 0.85 and 0.42. In 009035, right R36–46 is about 0.19; R60–66 and R68–72 about 0.585; left L114 about 0.773. Replay probabilities over the matching contact intervals were near 1, conditional on contact.

Mean frame displacement at 20 fps (not contact-marker switching) was:

| Clip | Ankle L/R | Toe L/R | Mapped support L/R | Persistent sticking-point speed mean / p95 |
|---|---|---|---|---|
| 005285 | 19.64 / 21.51 mm/frame | 16.73 / 17.76 mm/frame | 18.26 / 18.79 mm/frame | 0.02715 / 0.09788 m/s (140 pairs) |
| 009035 | 16.98 / 18.63 mm/frame | 16.17 / 17.43 mm/frame | 19.40 / 22.97 mm/frame | 0.03100 / 0.09413 m/s (176 pairs) |

The replay recovers persistent level assignments and substantial sticking-state occupancy while retaining measurable motion jitter and frequent anatomical-region switches. A contact-region switch is not the same as a support-level switch or a discontinuous motion correction. No smoothing or snapping was applied. Original saved outputs suitable for a byte-level or frame-level comparison were not found in the inspected S3 materials, so this is a reproducibility replay rather than a numerical comparison against a prior output file.

Artifacts:

- [005285 posterior archive](/home/sogang/jaehoon/MARDM/private/experiments/original_teacher_staircase_replay_20261203/005285_posterior.npz)
- [009035 posterior archive](/home/sogang/jaehoon/MARDM/private/experiments/original_teacher_staircase_replay_20261203/009035_posterior.npz)
- [005285 fixed-camera animation](/home/sogang/jaehoon/MARDM/private/experiments/original_teacher_staircase_replay_20261203/005285_fixed_camera.mp4)
- [009035 fixed-camera animation](/home/sogang/jaehoon/MARDM/private/experiments/original_teacher_staircase_replay_20261203/009035_fixed_camera.mp4)

The floor-reference caveat in §5 applies: this replay demonstrates original packaged-teacher/current-B6 behavior with the package’s zero-floor convention, not a re-evaluation using raw floor metadata.

## 7. HumanML3D, autoencoder, and contact prior

The original dataset is present under `/disk4/jaehoon/HumanML3D`: motion arrays, split lists, and mean/std statistics. Motion arrays have shape `[T,22,3]`, world coordinates in meters at 20 fps. Original S3 arrays remain authoritative for the replay and training assets.

The frozen autoencoder checkpoint is `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar` (~216 MB; 2024 timestamp). The 48k generator checkpoint does not embed an AE content hash, so exact AE-to-generator binding is not cryptographically certified by the checkpoint itself.

The text-conditioned contact prior is `/disk1/jaehoon/MARDM/checkpoints/t2m/contact_prior/contact_prior_best.pt` (~629 KB). Its records identify epoch 20 as best, validation cross-entropy 0.413756 per frame/foot, and a 30-epoch training log. It distills the original default teacher’s HMM `gamma1` and `xi_sum`, uses 1,000 train clips / 2,000 feet and 30 validation clips / 60 feet, and uses CLIP ViT-B/32 conditioning. Its seven-state representation covers contact mode/region but does not predict support heights. The checkpoint does not embed the teacher SHA. It is compatible with the original packaged teacher’s state ordering and is already loaded for the completed November text-only evaluation; no retraining is indicated.

Fatcat’s reconstructed staircase arrays share clip IDs but are not byte-identical to the S3 arrays. For 005285, S3 SHA `6970b05903fe8e6ad5b3480214d857643b0fc2578618bc88cfb3ac15db974dab`, Fatcat SHA `fe07f06174ea6bad2822972434a100cabd17c21cf6fccc488e44cdfd38e33a6e`. For 009035, S3 SHA `119fb39c7ecbef636326c138fa70e2adca40cd87f22b945ff8fb4f0c8f01d025`, Fatcat SHA `0c39fbaf174d630d0f9abcf872e0e9a2a481d8512a8e85fba7170e7b356e3c59`. Fatcat reconstructed normalization also differs from the original package statistics, so it should not replace S3 data for exact replay.

## 8. Dirty source changes: what the recovered implementation does

The preserved working-tree changes relative to `eb7980a` implement the following:

| File | Change and research role |
|---|---|
| `diffusions/diffusion/gaussian_diffusion.py` | Makes START_X prediction use the model output as the clean state and routes the corresponding diffusion calculations. |
| `models/DiffMLPs.py` | Supports epsilon/xstart targets, correct mean-type selection, output-head reset for conversion, and x0-aware DDIM dispatch. |
| `models/MARDM.py` | Threads the prediction parameterization through the MARDM model. |
| `models/PhysMARD.py` | Adds uniform/inverse-variance physics weighting, partial/full masks, separately exposed loss terms, and optional penetration likelihood. |
| `train_MARDM.py` | Adds direct-xstart initialization/adapters, worker teacher labels, text-prior evaluation, gradient-balance logging, and checkpoint/config flags. |
| `evaluation_MARDM.py` | Constructs models according to prediction parameterization. |
| `utils/contact_teacher.py` | Adds CPU worker-side teacher labeling and microbatched worker pipeline. |
| `utils/train_utils.py` | Records additional checkpoint metadata. |
| `models/foot_contact/source/model.py` | Adds sequential exact partition computation, reducing teacher sampling complexity to O(TK²). |
| `models/foot_contact/inference.py` | Uses the sequential partition path for support hypotheses. |

Untracked tests cover physics weighting, teacher forward partition versus parallel computation, and xstart prediction/sampling. These are implementation changes and regression assertions, not new scientific results by themselves. The exact source snapshot and binary diff are preserved in the archive path above. The original checkout was not edited further.

## 9. Fatcat reconciliation and selective migration

Fatcat’s canonical Git HEAD exactly matches S3 (`eb7980ac7fd480612be330bd5b68bbb7d84c4639`) and is clean. The Fatcat work is in separate experiment folders, source snapshots, and artifacts; no Fatcat changes were merged into the canonical repository.

Distinct Fatcat findings include:

- S7 matched-objective direct-x0/VLB gradient diagnostics. Sequence-summed VLB itself is not new: it already exists in the S3 October 9 commit `39a941b`. The Fatcat work is an adaptation/controlled empirical study for direct-x0 and its gradients, not invention of sequence-total VLB.
- N2b paired generation, oracle/bypass comparisons, and 300-update controlled tests. All-mask context lowered raw 1 mm penetration relative to repository partial masking by roughly 0.45–0.59 percentage points; independent physics noise had smaller/mixed effects. These runs were short and did not include a full FID/R-precision suite, so they are diagnostics, not a validated final model comparison.
- Controlled floor-reference experiments and synthetic controls. They provide targeted diagnostics; the available record does not establish full causal validation for every floor condition or optional unilateral nonpenetration term.
- Corrected contact teacher reconstruction, annotations/review artifacts, and a standalone historical B6 implementation with a 13-clip production parity check (maximum difference 3.81e-5). This supports source equivalence for that tested setup, not raw-versus-package floor equivalence.
- Historical direct-x0 source snapshots and numerical reports.

Fatcat experiment roots identified include:

| Experiment | Approximate size |
|---|---:|
| `physmard_causal_experiments/20261125_fatcat_gpu` | 149 GB |
| `physmard_recovery/direct_z0_20251125` | 115 GB |
| `floor_reference_controlled_20261126` | 81 GB |
| `physmard_contact_teacher_reconstruction_corrected_20261127` | 747 MB |
| `physmard_teacher_recovery_20261127` | 68 MB |
| `physmard_b6_historical_replay_20261127` | 11 MB |

Selective migration should target `/disk2/jaehoon/physmard_fatcat_import_20261203/` only after write access is available. The candidate set is: unique source snapshots and patches; concise experiment reports/configs/manifests; numerical results and the S7/N2b/floor-control records; B6 source and replay evidence; teacher provenance and selected annotations/visualizations; 15 final 5-arm×3-seed VLB endpoints (35,645,655,465 bytes); 9 direct-x0 E/A/C endpoints (21,387,393,279 bytes); 9 floor F0/F1/F2 endpoints (21,387,393,279 bytes); and the nine corrected teacher epoch-200 checkpoints (974,493 bytes). These three motion-checkpoint groups total about 78.4 GB, before the unique N2b paired checkpoints, whose exact incremental size still needs a hash/size manifest. The teacher files are below 1 MB.

Exclude whole experiment roots, intermediate checkpoints where a final endpoint suffices, regenerable caches, datasets already present on S3, environments, credentials, and duplicate canonical source. The migration inventory and checksums exist locally, but **no dry-run or transfer was executed**, because `/disk2` is read-only in this context. There is no claim that a remote quota was verified beyond observed filesystem free space.

## 10. Sixteen required scientific conclusions

1. **What were the four November runs testing?** A one-seed coefficient-dose comparison of uniform contact physics versus data loss for a shared direct-x0 model, with target physics/data gradient ratios 0, 0.1, 0.3, and 1.0.
2. **What were their final quantitative results?** See the complete physical-metric table in §2. A, C, D completed the recorded physical evaluation; B’s evaluation did not complete. All trained 12k updates. No full generation-quality metrics were produced for these arms.
3. **Which experiment was most successful?** D on the measured penetration, adherence, and stance metrics. It is not established as best overall because quality metrics are absent and airtime/skating tradeoffs remain.
4. **What was the last established research finding before outage?** By 12k, larger calibrated physics coefficients reduced contact penetration and improved saved-motion adherence/stance agreement; skating response was mixed and airborne fraction dropped. It was a one-seed finding, not a completed quality-versus-physics conclusion.
5. **What was the next unresolved question?** Whether the improved physical metrics persist with acceptable text-to-motion quality, using completed generation metrics and a controlled multi-seed comparison; also whether alternate masking materially changes the tradeoff.
6. **What do dirty changes implement?** Direct-x0 diffusion/training, physics weighting/masking and diagnostics, teacher worker inference, prediction-aware evaluation/checkpoint metadata, plus exact sequential teacher partition inference. Details are in §8.
7. **How do original and reconstructed emissions differ?** The original has contact SD .01009m, air mean offset .1482m / SD .1611m, flat-pitch SD .02635rad, stick SD .01621m/s, slide SD .5m/s, free SD 1.3506m/s. Defective Fatcat values invert several semantics; corrected A/B/C are closer but still not exact. Full tables are in §5.
8. **Is the original packaged teacher sufficient for B6?** Yes for packaged/current B6. Required learned tensors survive exactly; raw checkpoint is not a prerequisite. Raw floor metadata at −1.09cm is omitted, which matters only for strict raw-floor equivalence.
9. **Can original staircase behavior be reproduced?** Yes. The bounded CPU replay ran on both original S3 clips with persistent support-level posterior and generated animations. No original saved output was available for direct output comparison.
10. **Does the original contact prior remain usable?** Yes. It is the original seven-state teacher-distilled prior, loaded in November evaluation. It does not encode support heights and does not require retraining for the recovered path.
11. **Relationship between October 48k and November 12k?** The 48k EMA direct-x0 model is the common November initializer. November adds 12k fine-tuning with physics coefficients and adapter parameters; it is not a separate initialization lineage.
12. **Which Fatcat changes are genuinely new?** New empirical direct-x0/VLB gradient diagnostics and adaptation, N2b paired/controlled experiments, floor-reference diagnostics, corrected teacher reconstruction/review, and replay artifacts. Sequence-summed VLB formulation itself predates Fatcat on S3 (commit `39a941b`).
13. **Which recovery experiments are redundant?** Reconstructing a substitute teacher solely because the original was missing, and repeating B6 inference solely to test whether the package loads. The exact original package/raw checkpoint are recovered and package B6 replay succeeded. A/B/C still have value as reconstruction/calibration studies.
14. **Which original checkpoint should be the next experimental starting point?** `init_z0_48k_ema.tar`, the mature direct-x0 EMA checkpoint explicitly used by all four November runs. It has the strongest historical quality balance in the surviving single-repeat evaluation, while its limitations should be recognized.
15. **What must be migrated from Fatcat?** Unique source snapshots, complete numerical reports/configs/manifests for S7/N2b/floor controls, B6 replay/source evidence, teacher provenance and selected annotation assets, and the selected final checkpoint endpoints listed in §9. Do not import duplicate canonical source or bulky intermediates.
16. **Smallest scientifically justified next experiment?** A paired-seed, short controlled direct-x0 comparison from the 48k EMA initializer, using control versus the already informative D coefficient (optionally C as an intermediate only if budget permits), with the same data/seed pairing, explicit partial-mask setting, and completed text-to-motion quality plus the existing physics metrics. The narrowest useful version is two arms (A vs D) over at least two seeds and a fixed short budget, with FID/R-precision/matching/diversity and penetration/skating/airtime reported from the same checkpoints. This directly tests whether D’s physical gains survive a generation-quality check; no new full-scale training is justified before that question is answered.

## Remaining blockers and limitations

- Fatcat was reachable through authorized SSH, and its inventory was reconciled. Bulk migration remains unperformed because the requested `/disk2` target is read-only from this execution context. A writable destination/permission is required to move files.
- No physical GPU workload could run on S3 in the current environment: driver communication failed, device nodes were absent, and intended-environment CUDA visibility was false. Fatcat GPUs were visible but heavily occupied. This did not block the CPU-only replay.
- B’s November physical evaluation never completed. The 12k arms have no FID, R-precision, matching, diversity, multimodality, max-penetration, plantar-penetration, or raw-versus-EMA comparison. Those omissions prevent selecting an overall winner.
- The package omits the raw teacher’s −0.0109m floor buffer; replay uses package/current B6 floor zero. No original saved staircase posterior/video was found for exact output comparison.
- The AE checkpoint is present, but generator checkpoint metadata does not pin its hash. The text-prior checkpoint similarly does not embed the teacher SHA, although its training records and the November evaluation path tie it to the original teacher lineage.
- Fatcat and S3 staircase arrays with the same IDs are not byte-identical. Exact replay must use the original S3 arrays as done here.
- No tests were run, per instruction. No training, canonical source edits, checkpoint replacement, merge, or bulk transfer was performed.
