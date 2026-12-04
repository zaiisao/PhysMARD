# PhysMARD Scheme 2 posterior and generator validation

**Run date:** 2026-12-04  
**Branch:** `research/manuscript-baseline`  
**Decision:** the bounded Eq. (86) fit failed validation geometry plausibility in its first epoch. The posterior checkpoint is preserved for diagnosis only. Deployment-prior distillation, generator preflight, and the two Scheme 2 generator arms were withheld.

## Execution environment and data provenance

The earlier CUDA failures were caused by the restricted execution context, not an S3 host driver failure. With authorized host access, `nvidia-smi` reported four RTX A6000 GPUs and driver 550.90.07; the MARDM environment reported PyTorch 2.2.0, CUDA build 12.1, four visible GPUs, and `torch.cuda.is_available() == True`. A real CUDA forward/backward smoke test on GPU 0 passed. GPUs 2 and 3 were busy with unrelated work and were not used. GPU 0 was used for the short posterior runs; unrelated GPU processes were not stopped or changed.

`research/manuscript-baseline` pointed to `a3775f65821c760616ddde98167c2b4d63cfe887` on the authorized remote when checked. Disk space at launch was 70 GB free on `/disk1`, 317 GB on `/disk3`, and 250 GB on `/disk4`. New experiment outputs were written under `/disk3/jaehoon/physmard_scheme2_20261204/`. Existing Fatcat transfer workers were left alone; their completion was not required for these runs.

The exact 82-page October 2026 manuscript PDF was the authority identified in the prior report; no older PDF was substituted. Fitting used only the official HumanML3D `train.txt` and `val.txt` lists under `/disk4/jaehoon/HumanML3D`; no test IDs were read. For the substantive run, seed `20261204` selected 512 valid training clips and 128 validation clips, two feet per clip, with first-caption selection fixed. Split-file hashes, selected IDs, caption hashes, thresholds, tolerances, hyperparameters, and device are recorded in each run manifest. The frozen OpenAI CLIP ViT-B/32 text encoder was available locally and verified against SHA-256 `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`; no replacement text encoder was used.

Historical test-set exposure from the earlier recovery evaluation remains documented in the previous closeout report. This continuation did not access the test partition.

## Posterior implementation

A new implementation was added separately from the recovered B6 teacher in [manuscript_posterior.py](/home/sogang/jaehoon/MARDM/models/foot_contact/manuscript_posterior.py) and [fit_manuscript_posterior.py](/home/sogang/jaehoon/MARDM/models/foot_contact/training/fit_manuscript_posterior.py). It contains:

- A shared four-layer, eight-head, width-256 geometry Transformer, 15 per-frame features plus a two-dimensional side embedding, and a reparameterized six-dimensional full-covariance Gaussian per foot.
- A text-conditioned full-covariance geometry population initialized to the SMPL-derived anatomical mean/covariance. Its Cholesky diagonal is now positive by construction; this corrected implementation passed a test with a strongly negative raw diagonal.
- A text-, geometry-, side-, and time-conditioned seven-state Markov chain with row-normalized initial and transition distributions.
- The fixed-floor Eq. (44)–(50) normalized Gaussian observation factors: support height, flat geometry-derived pitch, non-flat pitch, and transition-dependent two-dimensional stick/slide/free velocity. The fixed floor is Y=0; no B6 support level or extra collision penalty is used.
- Four reparameterized geometry draws and the Eq. (86) objective: negative exact log partition, analytic full-covariance Gaussian KL, and normalized weak-path likelihood with `omega_weak=10`.
- Manuscript weak states at `hweak=0.025 m` and `vweak=0.12 m/s`, using the anatomical prior mean at initialization; initial and transition counts receive +1 smoothing. Counts used for fitting came only from selected training clips. The deployment prior remains a separate model and was not fitted in this run.

For the principal staged configuration, the posterior fit allowed `(phi, eta, sigma)` to move, following the explicit Section 15.2 direction in the user’s correction. This resolves the paper’s conflicting descriptions in favor of that direction; Section 8.6 also describes the staged weak-label initialization with `eta` held fixed while `phi` is optimized. The run manifest records the selected interpretation.

Two implementation details remain less literal than the paper’s calibration prose: physical tolerances were optimized as positive constrained parameters within Eq. (86), rather than applying a separate responsibility-weighted Eq. (45) M-step and freezing the airborne fit after one or two passes; and the trainer uses AdamW (`lr=2e-4`, weight decay `1e-4`) with gradient-norm clipping at 5. These choices are recorded and should be resolved before another substantive fit. The paper does not specify these optimizer details. The corrected substantive run used zero Transformer dropout; an earlier invalidated run used PyTorch’s default 0.1.

## Weak-state threshold audit

A 64-clip official validation-only panel (16,302 foot-frames; seed `20261214`) was used before substantive fitting. The threshold labels were compared with one sample from the preserved B6 teacher in fixed-floor mode. This is a model-to-model comparison, not ground truth or independent annotation.

| Quantity | Threshold weak states | B6 fixed-floor sample |
|---|---:|---:|
| Airborne occupancy | 20.48% | 19.78% |
| Flat states (1–2) | 51.21% | 51.90% |
| Forefoot states (3–4) | 19.81% | 9.80% |
| Toe-tip states (5–6) | 8.50% | 18.52% |
| Exact seven-state agreement | — | 68.68% |
| Airborne/contact agreement | — | 94.18% |
| Sliding/sticking agreement | — | 89.07% |
| Region agreement | — | 72.48% |

The largest disagreement is a forefoot-versus-toe-tip allocation: weak thresholds assign more frames to forefoot and fewer to toe-tip than the B6 fixed-floor sample. Walking and jumping exact-state agreement were 63.9% and 64.0% respectively; category counts were 17 walking, 5 running, 5 jumping, 8 stationary, 1 dancing, and 28 other. These figures do not establish which labels are wrong. They do not show a systematic airborne disagreement with B6, but cannot determine whether legitimate sliding or airborne frames are misclassified without independent labels or human review. No threshold was changed. Full IDs, confusion matrix, and category summaries are in `posterior_weak_state_audit.json`.

## Smoke fits and substantive posterior fit

The first exploratory smoke directory, `posterior_smoke`, is explicitly marked non-result because a coding mistake allowed validation weak-state counts into the Markov initialization. It was preserved, not used scientifically. A second smoke run, `posterior_smoke_corrected`, still preceded the positive-definite geometry-population correction and is likewise not a fit result. The final smoke, `posterior_smoke_pd`, used 8 train clips, 4 validation clips, four geometry draws, and two optimizer updates. It remained finite, kept the validation mean geometry near anatomical initialization, and returned positive ordered tolerances. Its checkpoint is a pipeline smoke artifact only: [posterior_latest.pt](/disk3/jaehoon/physmard_scheme2_20261204/posterior_smoke_pd/posterior_latest.pt), SHA-256 `01f9650007f1a0317dc27d3e1e67388f2db2d52fbbb04e494b4f758f8aa9e320`.

The substantive run selected 512 official training clips and 128 official validation clips, seed `20261204`, batch size 16 foot-sequences, four geometry draws, 20 requested epochs, AdamW learning rate `2e-4`, and gradient-norm clipping 5. It ran on GPU 0. After 64 updates (one epoch), validation geometry had moved far from anatomical geometry, and the held-out `-log Z` had worsened. The run was stopped during epoch 2, preserving the completed epoch-1 checkpoint. No data from the validation set entered the fit or weak-count initialization.

| Validation quantity | Before update | Epoch 1 (64 updates) |
|---|---:|---:|
| `-log Z` | -16.13 | 40.39 |
| Geometry KL | 0.00 | 7.63 |
| Weak-path NLL | 1085.45 | 896.08 |
| State transition rate | 0.103/frame | 0.126/frame (about 2.52/s at 20 fps) |
| Airborne occupancy | 17.45% | 22.13% |

Epoch-1 state occupancy was airborne .221, flat-stick .438, flat-slide .037, forefoot-stick .193, forefoot-slide .026, toe-stick .058, and toe-slide .027. This was neither an all-airborne solution nor all-contact occupancy, but the elevated transition rate and short posterior dwell tendencies merit attention. Positive tolerances remained finite and ordered: airborne mean 0.101 m, airborne SD 0.0596 m, contact SD 0.0300 m, flat-pitch SD 0.1277 rad, non-flat pitch mean -0.300 rad and SD 0.2657 rad; speed SDs were 0.0493 / 0.1766 / 0.4869 m/s for stick / slide / free. Air-mean/contact-SD ratio was 3.36.

The geometric failure is decisive. Coordinates below are `(a_h,b_h,a_p,b_p,a_r,b_r)` in ankle-to-toe foot-length units:

| Foot | Anatomical mean | Epoch-1 posterior mean | Epoch-1 text-population mean |
|---|---|---|---|
| Left | `[-.057,-.555,.874,-.178,1.402,.056]` | `[-.664,.177,-1.156,-.054,.455,-.051]` | `[-.320,-.075,-.193,.068,.470,-.135]` |
| Right | `[-.114,-.496,.859,-.191,1.408,.004]` | `[-.506,.014,.336,.228,.543,.126]` | `[-.579,-.016,.270,.143,.728,.211]` |

For the left foot, the posterior places the ball behind the ankle and the heel above it; both feet’s toe-tip length coordinates fall to roughly 0.45–0.54 from about 1.4. The learned text-population means also move substantially. This is not anatomically plausible and fails the required geometry validation. The 64-update train objective was 126,374; the validation weak-path term improved, but measurement compatibility and geometry deteriorated. The corrected positive-definite Cholesky parameterization was used in this second substantive run, so the failure persists after that code correction. The second run was stopped at its epoch-1 checkpoint and invalidated for all later stages.

The retained diagnostic checkpoint is [posterior_latest.pt](/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd/posterior_latest.pt), SHA-256 `e6e379b6193cac89855473d17ec1e480eaf70cfad938cdd946151d5c15769473`. Its manifest, train/validation IDs, frozen CLIP features, logs, code snapshot, and per-foot validation geometry summary are in the same run directory. Treat the checkpoint as a failed fit, not a deployable posterior.

## Correctness checks

New tests cover full-covariance Gaussian KL against PyTorch’s distribution implementation, brute-force chain partition and node/edge marginal equivalence, FFBS empirical path frequencies (3,000 draws on a short chain), finite posterior loss and gradients, anatomical initialization of the text geometry population, and positive population Cholesky diagonals. The full repository suite passes: **43 passed, 17 warnings**. `git diff --check` passes. These tests establish local mathematical behavior; they do not override the failed held-out geometry-plausibility result.

## Withheld stages and remaining blockers

Because the posterior failed geometry plausibility and measurement compatibility, no Eq. (129) deployment prior was distilled or validated. No all-50-timestep generator gradient preflight was run, no physics coefficient was calibrated from gradient measurements, and neither S2-A nor S2-B generator training began. The 48k EMA backbone and frozen autoencoder were not loaded for training in this continuation. No contact-controllability intervention, ordinary text-only generator evaluation, or new video package was produced. The untrained zero-initialized cross-attention response is not a prerequisite failure; the user correction correctly places meaningful contact realization after generator training. The blocking condition is the invalid posterior fit.

The earlier B6 teacher remains unchanged with recorded SHA-256 `0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f`. Neither failed posterior checkpoint replaces it. No model-generation checkpoint was overwritten. The private artifact registry now records 496 verified files, 27,818,389,989 bytes, and zero missing paths; all new `/disk3/jaehoon/physmard_scheme2_20261204/` artifacts were individually rehashed after registration. Fatcat’s separate resumable transfers were not modified.

## Recommendation

Do not distill a deployment prior or start generator training from either epoch-1 checkpoint. First diagnose the large Eq. (86) weak-path gradients and the movement of both `q_phi` and `p_eta` geometry means. Preserve the manuscript’s stated thresholds and `omega_weak=10`; do not hide the failure with ad hoc label changes. Reconcile the paper’s joint `(phi, eta, sigma)` optimization direction with its weak-label and airborne-tolerance calibration prescriptions, then validate the revised posterior on a development panel for geometry plausibility, measurement compatibility, contact occupancy, and dwell behavior before resuming Scheme 2. Once that passes, fit the separate Eq. (129) deployment prior and run generator preflight; only then begin the matched 3,000-update S2-A/S2-B pilot.
