# MARDM from-scratch reproduction — setup and preflight status

**Status:** preflight in progress; full training has not started.

This report is updated as the three authorized native training runs proceed. The HumanML3D test split is excluded. The upstream evaluator is not used because its script directly opens `test.txt`.

## Workspace and provenance

- Isolated worktree: `/home/sogang/jaehoon/MARDM/repro_workspace`
- Branch: `research/mardm-from-scratch-reproduction`
- Upstream repository: [neu-3dvi/MARDM](https://github.com/neu-3dvi/MARDM); pinned commit `4579ec83a97340f5bffcad71ccbc212c0735028d`.
- Relevant training/model/data files are unchanged from the dataset audit’s reference commit `443313b2482674d0cb2223721708652fd9b78faf`; the pinned commit contributes no diff in the training, model, diffusion, or loader files being reproduced. The only local source changes are the explicit DDPM output-target selector and the resumable experiment driver.
- The supplied URL `neu-vi/MARDM` redirects to the official `neu-3dvi/MARDM` repository.
- Official reference archives were downloaded from the authors’ Hugging Face links listed in the README and verified:

| Reference | Archive SHA-256 | Extracted checkpoint SHA-256 |
|---|---|---|
| DDPM-XL | `50102bfbebc2288e2d8a7766ce58f89839e98bc26e04794769f236e75afda6c6` | `142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526` |
| SiT-XL | `7d47658f2414f712273487d170fd334ffb57b515bae1c60062152b21a45accfa` | `194733240a9b41eda2e9fcbdbafda98b7fc03274e0138160428cec7a16f9f600` |

Extracted assets live on disk1 under `/disk1/jaehoon/MARDM/official_repro_assets/`; no pretrained generator weights initialize the three scratch arms. The official DDPM, official SiT, local historical epsilon model, and inherited direct-z0 model are evaluation references only.

The local historical epsilon checkpoint (`ff585143062f25df279eb5624db5ebb08fef9310b9e7deb68aacd9c13f337f17`) and official DDPM checkpoint both report update 191,500/epoch 499 and have 160 matching model keys and shapes. They are **not tensor-identical**: only the fixed positional encoding tensor matches exactly among the raw model tensors. Thus the local checkpoint is not verified as a byte- or tensor-copy of the public release.

## Dataset, AE, normalization, and panel

- Dataset: `/disk4/jaehoon/HumanML3D`; the previous exhaustive audit found 24,546 official-loader training records, 1,530 validation records, all eligible mirrored records, and no extra cache restriction. The loader source and effective-record inventory are included in the manifests.
- This run uses the upstream HumanML3D representation, truncating to the 67 features selected by the official loader, with motion lengths 40–199 frames, unit length 4, padded/cropped to 196.
- Frozen official AE: `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`; verified SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`. Its input width is 67 and latent width is **512**. The first initialization check incorrectly used 67 for the generator latent width; it was discarded and regenerated with the verified 512 width before any training.
- Runtime normalization files are `Mean.npy` and `Std.npy`, hashes `b90becd7146f8e4fbc1ff31b5f42fef01de3242556886bb9a704a7ae922b006c` and `3a56040b9310af9fc575f6229c8b90be97013216d49ef6491fc3b481e6429704`.
- Fixed development panel manifests are copied under `manifests/dev_panel_256.json` and `manifests/dev_panel_1024.json`; hashes are respectively `0b4c4b012b6f9f606f65a8eb0b976e877fe5b118235e6dfd266fe08903fe12d0` and `149ad3530eb742ec8644ec722c86e45c66e0788b47fae1dcdbc0768a092496ac`. They identify validation only. Existing validation reference arrays are referenced in-place and are not duplicated.

## Official configurations recovered from source

Both XL generators have a one-layer, 1,024-wide, 16-head masked autoregressive Transformer with 4,096-wide feed-forward layer and dropout 0.2. Their conditional DiffMLP is 16 residual blocks at width 1,792, input/output width 512. Each has 290,816,512 trainable generator parameters; including frozen CLIP, the instantiated MARDM has 442,093,825 parameters. The AE is separate and frozen. CLIP ViT-B/32 text encoding is frozen; classifier-free text drop is 0.1.

| Setting | DDPM epsilon / direct-z0 | SiT |
|---|---|---|
| Training path | 50-step cosine DDPM; uniform integer timestep per selected latent token; forward Gaussian corruption | Linear interpolant (x_t=(1-t)x_{noise}+t x_{data}), (tsim U[0,1]) per token |
| Prediction/loss | epsilon target, ordinary MSE; direct-z0 arm uses (x_0) target, ordinary unweighted MSE | velocity (x_{data}-x_{noise}), ordinary unweighted MSE |
| Masking | one cosine-scheduled mask count per sequence; at least one valid token; 10% masked tokens replaced by Gaussian noise and 88% of remaining masked tokens by learned mask token | same outer masking |
| DiffMLP batch multiplier | 4 | 4 |
| Optimizer | AdamW, lr (2e-4), betas (0.9, 0.99), weight decay (10^{-5}) | same |
| Schedule | warmup 2,000 updates; MultiStepLR at 50,000, gamma 0.1, scheduler stepped each update | same |
| Batch/budget | 64; 500 epochs × 383 batches = 191,500 updates | released checkpoint and README use the same HumanML3D budget |
| EMA / precision | EMA 0.9999, initialized from raw initialization; FP32, TF32 allowed; no clipping | same |
| Native sampling | ancestral DDPM, 50 inner steps | probability-flow ODE, Dopri5, (t=0) to 1, 50 saved points, atol (10^{-6}), rtol (10^{-3}) |
| Outer generation | 18 iterations, CFG 4.5, temperature 1 | 18 iterations, CFG 4.5, temperature 1 |

SiT is not DDPM (v)-prediction. Its code uses a linear interpolation path and directly integrates the predicted vector field. Along that path, an instantaneous clean estimate is (x_{data}=x_t+(1-t)hat v), with output Jacobian (1-t).

The official training script’s `evaluation_MARDM.py` reads the test split, so it is excluded. We use a validation-only harness for evaluations. Official evaluation uses separate documented scripts/settings; those results will be labeled separately from the fixed common development comparison.

## Initialization and diffusion math checks

Seed 3407 produced exact tensor equality across all 160 non-CLIP generator state entries for DDPM epsilon, SiT, and DDPM direct-z0 initialization. This includes the transformer and conditional MLP; no generator checkpoint was loaded. The direct-z0 toggle changes the Gaussian diffusion mean type from epsilon to clean-start and therefore changes only the target interpretation, training target, and sampler’s corresponding clean-start interpretation—not parameters or architecture.

The schedule math preflight used the source’s actual 50-step cosine beta construction:

- (\bar\alpha_0=0.9982524865), (\bar\alpha_{49}=9.71193\times10^{-7}).
- (mathrm{SNR}_0=571.24), (mathrm{SNR}_{49}=9.71194\times10^{-7}).
- At timestep 49, the epsilon-to-clean estimate Jacobian is 1,014.72.
- For algebraically corresponding predictions, (mathrm{MSE}_{\epsilon}=mathrm{SNR}(t)mathrm{MSE}_{x_0}) held across all 50 timesteps with maximum absolute double-precision error (8.9\times10^{-16}).

The per-step values are in `manifests/diffusion_math_preflight.json`. The 1,014.7 amplification is reproduced by the official schedule itself; it is not evidence of a learned-model failure.

![Official MARDM cosine schedule and epsilon-to-clean conditioning](../figures/ddpm_cosine_schedule.png)

## Initialization equality and the preflight still required

Current initialization manifest: `manifests/initialization_manifest.json`. Shared initialization tensor file: `initialization_common.pt` (1.18 GB, untracked artifact). Direct-z0 and epsilon parameter settings have exact common weights.

GPU status was checked in the host environment: four RTX A6000s, GPUs 0 and 2 were idle, GPUs 1 and 3 were occupied by unrelated jobs and are left untouched. The intended environment is `/home/sogang/mnt/db_2/anaconda3/envs/MARDM`, PyTorch 2.2.0/CUDA 12.1; CUDA reports available on all four GPUs in host execution. The restricted shell cannot see the NVIDIA driver, so GPU operations are run through the authorized host execution path.

Storage at setup: approximately 106 GB free on the worktree filesystem, 53 GB on disk1, 132 GB on disk3, and 22 GB on disk4. The training plan keeps one arm’s milestone checkpoints on disk1 and two arms’ checkpoints on the worktree filesystem, with one rolling resumable checkpoint per arm. The downloaded archives are redundant after hash-verified extraction and will be removed only after their checksums are persisted, preserving the extracted official references.

### Preflight update: completed

- Real training batches (64 records) passed forward, finite-loss, backward, optimizer-update, EMA-update, and native generation/decode checks for epsilon DDPM, SiT, and direct-z0 DDPM.
- Every arm reached finite nonzero DiffMLP gradients immediately. The official zero-initialized modulation/output layers delay gradients into the autoregressive Transformer and text projection for the first two updates; those gradients became nonzero by updates 3–5 in all arms. This staged gradient flow is recorded in `manifests/model_preflight_results.json`.
- All generated latent/decode shapes were correct: `[1, 512, 8]` and `[1, 32, 67]`. Peak PyTorch allocated GPU memory was 13.24 GB at batch 64 on an RTX A6000. No OOM occurred.
- Exact checkpoint restoration passed. A two-step uninterrupted DDPM epsilon run and a one-step save followed by resume produced exactly equal raw model, EMA, AdamW state, scheduler, epoch/cursor/permutation, Python/NumPy/CPU/CUDA RNG states, and actual sampled-batch/crop fingerprints at updates 1 and 2. Result: `manifests/resume_equivalence.json`. Temporary 14 GB checkpoints were deleted after comparison.
- Full scientific training began after the preflight passed. A, B, and C are now active on three RTX A6000 GPUs; the live allocation and update counts are recorded below.

### Frozen validation baselines

The first attempted generation used TF32 enabled and was interrupted before saving any arrays when I found that upstream `sample.py` disables TF32. The harness now follows that upstream precision setting. The only files affected by that stopped run were process memory; no partial generation file was written.

The official DDPM EMA, official SiT EMA, local historical epsilon EMA, and inherited direct-z0 48k EMA were generated on the fixed 256-item validation panel with their native samplers. Arrays were saved once and reused for quality and physical scoring. A/C scratch checkpoints are now being evaluated at milestones. The matched DDPM DDIM18 baseline comparison remains pending; it will be run at a selected milestone after the current evaluation workload clears. The test split is not read.

First completed reference: official DDPM EMA, native ancestral sampler, fixed panel of 256, 18 outer iterations, CFG 4.5, temperature 1, TF32 off, candidate pool 8:

| Diagnostic | Result |
|---|---:|
| FID | 1.0585 |
| R-precision @1 / @2 / @3 | 0.7031 / 0.9375 / 0.9766 |
| Matching distance | 3.1367 |
| Diversity | 9.3082 |
| CLIP alignment | 0.6597 |

This is a 256-item development diagnostic, not the standard full benchmark. Saved motions and metadata are in `generations/official_ddpm_ema_native/`; the per-item quality table uses motion IDs and category labels. No physical metric has been scored yet.

Second completed reference: inherited direct-z0 48k EMA, native ancestral sampler, same panel and settings. Diagnostic FID 1.0368; R-precision @1/@2/@3 0.7734/0.9219/0.9609; matching distance 3.0888; diversity 8.9377; CLIP 0.6419. Generation took 440.8 s (1.72 s/item). The full per-item quality/embedding outputs are saved under `generations/inherited_z0_48k_ema_native/` and will be reused for paired summaries. This is a small-panel diagnostic.

Third completed reference: official SiT EMA, native Dopri5 ODE sampler, same panel, outer settings and evaluator. Diagnostic FID 1.0956; R-precision @1/@2/@3 0.7617/0.9258/0.9844; matching distance 2.9826; diversity 9.1555; CLIP 0.6717. The saved generation records the official ODE tolerances and validation provenance in `generations/official_sit_ema_native/`. Scores are 256-item diagnostics and are not directly interpreted as full-benchmark reproduction results.

Fourth completed reference: local historical epsilon EMA (191,500 updates), native ancestral sampler. Diagnostic FID 0.9608; R-precision @1/@2/@3 0.7578/0.9180/0.9648; matching distance 3.1261; diversity 9.3687; CLIP 0.6498. Generation took 1,414.3 seconds (5.52 seconds/item) while sharing GPU 0 with the A training arm; this is a contended runtime and should not be treated as an isolated throughput benchmark. Arrays and scoring outputs are in `generations/local_historical_eps_191500_ema_native/`.

| Frozen EMA reference | Native sampler | FID diagnostic | R@1 | Matching distance | Diversity | CLIP |
|---|---|---:|---:|---:|---:|---:|
| Official DDPM release | Ancestral 50 | 1.0585 | .7031 | 3.1367 | 9.3082 | .6597 |
| Local historical epsilon, 191.5k | Ancestral 50 | .9608 | .7578 | 3.1261 | 9.3687 | .6498 |
| Inherited direct-z0 EMA, 48k | Ancestral 50 | 1.0368 | .7734 | 3.0888 | 8.9377 | .6419 |
| Official SiT release | Dopri5 ODE | 1.0956 | .7617 | 2.9826 | 9.1555 | .6717 |

R-precision uses the established batch-grouped candidate pool of 8. These four figures are fixed-panel diagnostics only; cross-sampler and cross-formulation absolute differences are descriptive, not a single-variable causal comparison. The official DDPM metrics were scored before item-embedding persistence was added to the scorer; its saved per-item quality table remains available, and the same arrays can be rescored if paired bootstrap embeddings are needed.

Physical-coordinate proxies were computed from those same saved arrays. The decoder/evaluator normalization round trip agrees within 3.1e-7 on valid frames. Under the HumanML3D floor-aligned Y-up coordinate convention, the reference panel’s ankle/distal-foot joint-center penetration rate is 0; generated rates are 1.09% (official DDPM), 1.69% (local historical epsilon), and 2.14% (inherited direct-z0). Mean per-motion near-floor distal-joint fraction (y<=50 mm) is 0.732 for reference, 0.645, 0.648, and 0.678 respectively. The both-distal-foot-joints-above-100-mm clearance fraction is 0.060 for reference and 0.085, 0.085, and 0.071. These are joint-center and geometric clearance proxies only; they are not plantar collision or contact-state measurements. The ankle-center >50-mm criterion was rejected as an airborne proxy because it classified 82% of recorded frames as both-feet-airborne; the corrected distal-foot clearance proxy is saved in the final metrics and still does not infer intent or true airborne intervals. Per-item results and paired differences are saved beside each generation array in `*_physical_per_item.json` and `*_physical_metrics.json`.

The local historical epsilon baseline finished on GPU 0 while sharing with the A training process; its 1,414-second panel time is therefore contended. Earlier generation manifests reported zero diffusion network calls because the counter missed the CFG Python method (the actual generation completed). The harness now wraps `forward_with_cfg` and records proper network-forward call counts for subsequent runs. Future launches set `CUDA_VISIBLE_DEVICES` explicitly. SiT’s adaptive ODE took materially longer per panel than fixed-step DDPM generation.

## DDIM18 sampler audit and correction

The first selected-milestone DDIM18 attempt exposed two evaluation-harness issues before the sampler audit. First, the upstream `ddim18` string parser cannot select exactly 18 integer-stride points from the 50-step base schedule; it raised before writing an array. The supported uniform 18-section spacing is exactly `[0,3,6,9,12,14,17,20,23,26,29,32,35,37,40,43,46,49]`, recorded in `manifests/ddim18_timestep_schedule.json`. Second, `DiffMLPs.sample` always calls `p_sample_loop`, so merely swapping in an 18-step `SpacedDiffusion` still ran ancestral transitions. Those first attempted outputs are preserved in directories named `*_spaced18_ancestral/` with corrected manifests and are not reported as DDIM results.

The validation harness now routes the requested 18-point spaced diffusion to the actual `ddim_sample_loop` with `eta=0`; the model/training implementation and training jobs are unchanged. Corrected true DDIM18 generation completed for C raw update 5,000: FID 1.463, R-precision@1/2/3 .645/.855/.930, matching distance 3.746, diversity 9.575, CLIP .586; 256 motions took 164.1 seconds and 10,368 network calls. This is close to its ancestral-50 FID 1.673 on the same panel. The matched A raw update-5,000 true DDIM18 evaluation also completed: FID 44.309, R-precision@1/2/3 .215/.344/.563, matching distance 7.593, diversity 3.519, CLIP .338; 164.9 seconds and 10,368 network calls. Its ancestral-50 FID was 4.135. This large sampler-sensitive difference is an early checkpoint observation on the fixed panel; it will be rechecked at later milestones and is not attributed to prediction parameterization alone. Full arrays/metrics are in `generations/{A_DDPM_EPS,C_DDPM_Z0}_u005000_raw_ddim18_true/`. Full arrays and metric files are in `generations/C_DDPM_Z0_u005000_raw_ddim18_true/`. The DDIM audit and script fix are limited to evaluation and do not change training.

## Reproduction driver and deviations

`scripts/train_run.py` uses official model, AE, loader, loss, masking, diffusion, optimizer, scheduler and EMA components. It freezes the AE explicitly and uses a saved permutation/cursor with zero loader workers so a mid-epoch checkpoint records enough sampler and RNG state for exact resume. This changes loader worker mechanics, not the effective data/caption/crop distribution. A compact batch fingerprint stream will verify that A and C see matching sampled data and crops.

The direct-z0 arm sets the official diffusion implementation’s `predict_xstart=True` for both training and generation. It retains the same 50-step cosine forward process and DDPM ancestral transitions; no SNR weighting is introduced.

The isolated branch is `research/mardm-from-scratch-reproduction`, based on upstream MARDM commit `4579ec83a97340f5bffcad71ccbc212c0735028d`. A/C training instances recorded source commit `7e1a59745195ecc1ba429dfcdb6bb75fb4712e27`; later commits only added report, checksum/status monitoring, and the queued B launcher, without changing the training driver or model implementation. Per-run `config.json` stores the driver/model source hashes, dataset/normalization/AE hashes, GPU, and precision.

## Training run status

Native training began from the shared random initialization. At the latest verified refresh (2026-12-06 19:39 host time), all arms were active on separate RTX A6000 GPUs: `A_DDPM_EPS` on GPU 0 at update 35,750, `B_SIT` on GPU 1 at update 26,400, and `C_DDPM_Z0` on GPU 2 at update 40,400. A/C use the same seed, batch size 64, record-order stream, captions/crops and DDPM noise/mask/dropout random streams; sampled-batch fingerprints match. B uses its official SiT formulation and initialization policy. Current counts/losses/checkpoint paths are refreshed in `status/experiment_status.json`; persistent tmux sessions are `mardm_repro_A`, `mardm_repro_B`, and `mardm_repro_C`.

The latest validation losses were 0.02572 for A (step 22,214), 0.07422 for B (step 13,788), and 0.00774 for C (step 27,192). Recent 50-update training losses were 0.02590, 0.07527, and 0.00772 respectively. Native objective scales differ and should not be compared across arms. B’s 1k and 5k checkpoints and A/C milestone checkpoints are hashed in `manifests/checkpoint_hashes.json`. A writes to `/disk1/jaehoon/MARDM/from_scratch_runs/A_DDPM_EPS/`; B and C use the worktree filesystem.

The B SiT update-1,000 raw/EMA generation evaluations and C/A update-5,000 raw/EMA evaluations have completed on the fixed validation panel. Their results are summarized below and saved as complete generated arrays. The official SiT ODE is substantially more expensive for raw early weights than EMA, while the DDPM native sampler used about 900 model evaluations per eight-motion batch. GPU 3 was used for these evaluation-only jobs and is currently idle between evaluations.

At the latest resource check, temperatures were 87–92°C on GPUs 0–2 and 76°C on GPU 3; no assigned device was at the 95°C slowdown threshold. Free space was 75 GB on the worktree filesystem and 44 GB on disk1; disk3 was about 132 GB free at the earlier check and receives no output; disk4 is full and used as read-only source data. Further checkpoint writes and storage are being monitored.
C update-5,000 raw/EMA results are available on the same panel. Raw FID was 1.673 (R@1/2/3 .656/.875/.918; matching 3.788; diversity 9.357; CLIP .572), versus EMA FID 100.29 (.223/.410/.543; matching 9.828; diversity 1.667; CLIP .174). The raw state had 5.92% mean ankle/distal joint-center penetration proxy, 64.4% near-floor distal-foot fraction and 9.88% both-feet clearance proxy. Its EMA still retained 60.65% of the random initialization under the 0.9999 recurrence and produced near-floor feet with no both-feet clearance. These are early single-seed results, not mature model comparisons. See `generations/C_DDPM_Z0_u005000_{raw,ema}_native/`.

At update 12,000, C raw scored FID 2.231, R-precision@1/2/3 .676/.848/.926, matching distance 3.789, diversity 8.755 and CLIP .572. Its EMA scored FID 84.812, .250/.410/.535, matching 9.652, diversity 3.229 and CLIP .218. The 0.9999 EMA retains 30.12% initialization contribution at 12k; the EMA near-floor distal-foot fraction was 97.7%, with only 0.055% mean joint-center penetration proxy. The raw state had 3.01% penetration proxy and 47.6% near-floor frames. This continues the early raw/EMA separation while neither state is a mature checkpoint. See `generations/C_DDPM_Z0_u012000_{raw,ema}_native/`.

At the common update-12,000 milestone, the raw checkpoint metrics were: A epsilon FID 1.068, R@1 .680, matching distance 3.768, diversity 9.638 and CLIP .578; B SiT FID 1.683, R@1 .652, matching 3.724, diversity 9.312 and CLIP .578; C direct-z0 FID 2.231, R@1 .676, matching 3.789, diversity 8.755 and CLIP .572. Their matched EMA FIDs were 48.13, 32.88 and 84.81 respectively, with much lower R-precision/diversity. This reflects the extremely slow 0.9999 EMA’s initialization contribution at 12k (30.12%) and is not evidence that raw is generally the preferred final model. The generation formulations/samplers differ for B versus DDPM, so the cross-variant values are descriptive, not an isolated causal comparison. All are 256-item diagnostics; motion-cluster confidence intervals and mature checkpoints remain pending.

A_DDPM_EPS update-5,000 raw scored FID 4.135, R-precision@1/2/3 .633/.855/.918, matching distance 4.085, diversity 9.001, CLIP .530. EMA scored FID 51.079, .125/.266/.383, matching distance 8.253, diversity 2.841 and CLIP .107. At this milestone the initialized EMA retains `0.9999^5000 = 60.65%` of its starting random generator contribution; its low-quality output and larger airborne clearance proxy reflect EMA lag in this early trajectory, not a mature-model comparison. Raw mean ankle/distal joint-center penetration proxy was 4.20%, versus 17.33% for EMA. These remain small-panel early diagnostics; arrays and physical metrics are in `generations/A_DDPM_EPS_u005000_{raw,ema}_native/`.

At update 12,000, true DDIM18 scored A raw FID 48.35 versus ancestral-50 FID 1.068; C raw scored DDIM18 FID 1.806 versus ancestral FID 2.231. Thus the large A sampler gap persisted from 5k to 12k, while C remained close across samplers. This matched early evidence is consistent with epsilon DDPM being much more sensitive to the reduced-step deterministic sampler in this training trajectory, but the experiment does not yet isolate whether that comes from the output parameterization, its uniform epsilon loss weighting, or another interaction. DDIM generation used eta=0 and the exact 18-step schedule recorded above. Small-panel uncertainty is not yet computed; treat this as a descriptive signal pending later checkpoints and paired cluster bootstrap. Saved arrays: `generations/A_DDPM_EPS_u012000_raw_ddim18_true/` and `generations/C_DDPM_Z0_u012000_raw_ddim18_true/`.

A update-12,000 raw scored FID 1.068, R-precision@1/2/3 .680/.848/.934, matching distance 3.768, diversity 9.638 and CLIP .578; generation took 446.4 seconds. Its joint-center penetration proxy was 1.69% and near-floor distal-foot fraction 59.5%. The paired EMA scored FID 48.13, .164/.309/.449, matching 7.976, diversity 2.792 and CLIP .177; penetration proxy was 23.8% and near-floor fraction 28.7%. The EMA remains substantially affected by early averaging. Arrays and metrics are in `generations/A_DDPM_EPS_u012000_{raw,ema}_native/`.

The first scratch checkpoint evaluation is complete for A update-1,000 raw and EMA. Raw: diagnostic FID 40.50, R@1 .172, matching distance 8.30, diversity 4.91, CLIP .118. EMA: FID 52.10, R@1 .117, matching distance 8.24, diversity 2.80, CLIP .107. Both are very poor at this early training point; EMA does not yet improve this checkpoint. Physical proxies are extreme and nonphysical: raw mean per-motion root horizontal speed about 203 m/s and path length 1,538 m; EMA about 614 m/s and path length 4,367 m. This is an early trajectory result, not grounds to stop the authorized run.  Both state keys came from the same update-1,000 checkpoint; saved arrays, quality and physical files are in `generations/A_DDPM_EPS_u001000_{raw,ema}_native/`.

B update-12,000 raw scored FID 1.683, R-precision@1/2/3 .652/.848/.922, matching distance 3.724, diversity 9.312 and CLIP .578. Raw ODE generation took 952.0 seconds with 61,824 network evaluations, compared with 666.5 seconds / 43,932 calls for EMA. Raw mean joint-center penetration proxy was 3.38%, and its near-floor distal-foot fraction was 67.3%. Against the paired EMA FID 32.875, this shows the raw state has learned useful text-to-motion behavior by 12k while the slow EMA still obscures much of it; the EMA’s 30.12% initialization contribution remains substantial. These are single-seed 256-item diagnostics and not proof of mature quality or reproduced benchmark performance. Raw/EMA arrays and scoring are in `generations/B_SIT_u012000_{raw,ema}_native/`.

B update-12,000 EMA completed generation in 666.5 seconds with 43,932 network evaluations. It scored FID 32.875, R-precision@1/2/3 .383/.570/.711, matching distance 6.406, diversity 4.608 and CLIP .311. The mean ankle/distal joint-center penetration proxy was 2.17%, while the near-floor distal-foot fraction remained 91.7%. This shows quality progression from the 1k EMA checkpoint, but does not establish convergence or intended support/contact; the slow EMA still includes 30.12% initialization contribution at 12k. The corresponding raw evaluation is running and has generated 32/256 motions so far. Results are saved under `generations/B_SIT_u012000_ema_native/`.

The B SiT update-1,000 raw native-sampler evaluation has now completed on the same 256-item validation panel: diagnostic FID 29.71, R-precision@1/2/3 .242/.375/.559, matching distance 8.226, diversity 5.929, and CLIP alignment .175. The generation took 913.9 seconds (3.57 seconds per motion; 58,170 network evaluations) under the official Dopri5 sampler. Its joint-center penetration proxy mean was 26.4% of ankle/distal-foot frames, near-floor distal-foot fraction 81.0%, both-feet-above-100mm geometric clearance fraction 13.6%, mean root horizontal speed 0.458 m/s, and mean root path length 3.29 m. These are early, substantially underfit development outputs; the joint-center and clearance measures are geometric proxies. They do not support a model-quality conclusion at update 1,000. Results are in `generations/B_SIT_u001000_raw_native/`. The same B checkpoint’s EMA evaluation is also complete. It produced FID 58.78, R-precision@1/2/3 .137/.285/.414, matching distance 7.764, diversity 1.308, and CLIP .148. EMA generation took 127.8 seconds (8,064 network evaluations), compared with the raw model’s 913.9 seconds (58,170 evaluations); the adaptive ODE is sensitive to the model’s vector field and this large NFE difference is itself recorded. EMA’s generated joint-center penetration proxy was 6.46%, near-floor distal-foot fraction 32.5%, and both-feet geometric clearance proxy 21.5%. At update 1,000, decay 0.9999 leaves a factor of `0.9999^1000 = 0.9048` of the initialization in the EMA recursion, so the poorer EMA generation is consistent with a very early average dominated by random initialization. This is not evidence about mature EMA performance. Raw/EMA arrays and metrics are in `generations/B_SIT_u001000_{raw,ema}_native/`.

GPU utilization, temperatures and free storage continue to be monitored by the persistent status process. The compact JSON status is the most current source between these report updates.

## Reproduction artifacts

- `scripts/verify_initialization.py`
- `scripts/math_preflight.py`
- `scripts/plot_diffusion_schedule.py`
- `scripts/train_run.py`
- `manifests/dataset_normalization_manifest.json`
- `manifests/effective_train_validation_records.json`
- `manifests/initialization_manifest.json`
- `manifests/pretrained_checkpoint_audit.json`
- `manifests/diffusion_math_preflight.json`
- `manifests/dev_panel_256.json`
- `manifests/dev_panel_1024.json`

Training commands, job IDs, resume commands, status and measured results will be added here after preflight. No success claim is made before a run is actually verified.
