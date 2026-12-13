# Root-detached physical supervision of vanilla MARDM

## Executive conclusion

**Answer:** this 10,000-update single-arm experiment does not establish that root-detached B6 supervision improves vanilla MARDM's root–limb coordination in native generation. The implementation passed its structural and numerical preflight, training completed, and the held-out denoising metrics improved in several lower-noise or partial-context settings. However, on the final paired 256-motion, two-seed generation panel, the EMA arm did not show a resolved improvement in the primary B6-weighted ankle/toe speed proxy, high-frequency foot jitter, root–foot cancellation, or root travel. The independent near-ground foot penetration fraction worsened slightly. Raw weights also show no coherent physical benefit and have a larger penetration increase. The evidence supports **Outcome D / inconclusive-to-no-benefit at this training budget**, not successful coordination learning.

The physical branch had zero direct decoded-feature gradient into the RIC root translation increments, heading increment, and root height. This did not freeze global motion at the parameter level: shared denoiser parameters still changed root predictions. The final EMA generated motions retained root travel and pose amplitude, so an obvious movement-suppression explanation is not supported. Neither is a physical-coordination improvement. The observed held-out reconstruction changes are modest and mixed; in particular, root-relative foot position error increased at t=0 in both partial- and all-mask settings.

This was one RD arm without a newly trained matched vanilla-only or unrestricted-physical control. Historical branches are useful context but differ in ancestry, parameterization, optimizer, or training budget. Thus, the experiment cannot isolate a causal effect against a matched fine-tuning control.

## Experimental setup and provenance

- Base branch/commit: repository `main` at `eb7980a`; official pretrained vanilla MARDM-DDPM-XL checkpoint, SHA-256 `142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526`.
- Initialization: original EMA weights copied identically to trainable model and the new EMA shadow at update zero. The step-zero generation is the exact reference condition.
- Native objective: original epsilon-prediction MARDM DDPM MSE (`use_kl=false`), cosine schedule, 50 training timesteps; `alpha_bar[0]=0.9982524864661346`. No direct-z0 or VLB replacement.
- Frozen AE: 67D HumanML3D RIC to latent-512, temporal compression 4; checkpoint SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`.
- Frozen B6: checkpoint SHA-256 `0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f`; sticking support-point displacement NLL, pooled variance `7.743428307878377e-7 m²/frame²`, Gaussian normalization retained. One coherent contact/support posterior path per clean reference was held fixed within the loss. Physical supervision was evaluated at native endpoint t=0 on every training batch.
- Intervention: detach the four decoded RIC root features only in the physical branch; preserve local joint gradients. Diffusion branch remains untouched. Config, hashes, historical evidence, and software/device details are recorded in `config.json`, `manifests/provenance.json`, and `EXPERIMENTAL_HISTORY_REVIEW.md`.
- Optimization: fresh AdamW (no compatible pretrained optimizer state), LR `2e-6`, weight decay `1e-5`, betas `(0.9,0.99)`, EMA `.9999`, effective batch 8, 10,000 updates, fixed physical weight `9.866765622197239e-7`. No per-arm tuning occurred.
- Generation: fixed 256-motion development panel, seeds 712046/712047, MAR=18, DDPM50, CFG=4.5, temperature=1. Shared panel, captions, lengths and RNG stream were used across checkpoint conditions. Both final raw and EMA outputs were generated. The original pretrained model is the exact update-zero reference.
- Runtime: training and inference used the project's CUDA/PyTorch environment; training on an NVIDIA RTX A6000. Final arrays and checkpoints remain on `/disk4/jaehoon/MARDM/root_detached_physical_supervision/` and are referenced with hashes in the final manifests.

## Preflight and optimization

Preflight checks verified that lambda zero reproduces the original objective and gradient; restricted and unrestricted physical likelihood forward values match; direct root-feature physical gradients are zero; local-foot gradients are finite/nonzero; and gradients pass through the frozen AE into trainable denoiser parameters. The base diffusion gradient remained unchanged. Endpoint epsilon-to-clean reconstruction matched the repository prediction within `1.21e-6` maximum absolute error.

The unweighted physical parameter-gradient norm was extremely large relative to the native diffusion gradient. Across two representative batches, native gradient norms were `0.1814` and `0.1315`; restricted physical norms were `6,278` and `8,780`. The selected fixed weight targets a 5% median gradient ratio; the two preflight batch cosines were `0.156` and `0.0096`. The one-step reversible AdamW sanity update changed the fixed-path NLL by about 7.44 nats while relative parameter RMS displacement was `5.54e-5`; exact restoration checks passed. These are implementation checks, not evidence of generalization.

Training completed at +10,000. The final logged native loss was `0.0207863`, weighted physical NLL `-0.0010006`, combined gradient norm `0.04288`, 71 contact episodes / 1,188 transitions, and structural root-feature physical gradient norm zero. Raw-to-initial parameter RMS displacement was `.00925`; raw-to-EMA relative parameter RMS was `.00510`. The original process stopped after update 1,716; its log was preserved, then updates after the last complete +1,000 checkpoint were replayed in a resumed run. The resumed run reached +10,000 cleanly; no update was skipped in the authoritative stream. Milestone optimizer summaries and checkpoint hashes are in `results/final_10000/`.

## Final held-out denoising evaluation

The same 256 recorded validation examples, normalization, noise, and masks were evaluated at t=0 and t=24 with partial and all-valid-token masks. Metrics are motion-level paired errors. Bootstrap intervals resample motion IDs; the four conditions use one fixed evaluation seed. See per-motion CSVs and `paired_summary.json` in `results/final_10000/`.

### EMA: +10,000 minus update zero

| Setting | Joint position RMSE | Root position RMSE | Root-relative foot position RMSE | Joint velocity RMSE | Joint acceleration RMSE | Root heading MAE |
|---|---:|---:|---:|---:|---:|---:|
| t=0, partial | -0.00126 m [-0.00180,-0.00076] | -0.00028 m [-0.00073,0.00013] | **+0.00063 m [0.00059,0.00067]** | -0.00213 m/s [-0.00234,-0.00191] | -0.0359 m/s² [-0.0393,-0.0326] | -0.00116 rad [-0.00152,-0.00082] |
| t=0, all | -0.00115 m [-0.00163,-0.00067] | +0.00025 m [-0.00020,0.00070] | **+0.00121 m [0.00114,0.00128]** | -0.00053 m/s [-0.00073,-0.00035] | -0.00477 m/s² [-0.00590,-0.00365] | -0.00098 rad [-0.00128,-0.00067] |
| t=24, partial | -0.00875 m [-0.01173,-0.00594] | -0.00793 m [-0.01089,-0.00514] | -0.00034 m [-0.00068,-0.00001] | -0.00815 m/s [-0.00945,-0.00694] | -0.0869 m/s² [-0.0946,-0.0798] | -0.00313 rad [-0.00447,-0.00180] |
| t=24, all | +0.00030 m [-0.00150,0.00206] | +0.00068 m [-0.00114,0.00246] | **+0.00059 m [0.00033,0.00084]** | +0.00027 m/s [-0.00046,0.00100] | +0.00258 m/s² [-0.00036,0.00551] | +0.00132 rad [0.00010,0.00260] |

Entries are mean differences and 95% motion-cluster bootstrap intervals; negative is lower error. The repository's native diffusion loss is recorded as `native_epsilon_loss`; it includes its native weighting/reduction and is not a raw epsilon MSE comparison across timesteps. The clean endpoint results show improved whole-body position and temporal reconstruction in some settings, alongside significant increases in root-relative foot position error at t=0 and all-mask t=24. Raw-weight results are fully available in the JSON and per-motion CSVs; they follow the same broad pattern, with less stable reconstruction gains. These findings do not show uniformly improved local limb coordination.

## Final native generation

### EMA primary comparison: +10,000 minus update zero

Paired differences aggregate two matched seeds and resample the 247 distinct `motion_id` source clusters represented in the panel; 512 generated rows are paired before clustering. Estimates below are generated condition minus initial condition, with 95% cluster-bootstrap intervals.

| Metric | Difference [95% CI] | Interpretation |
|---|---:|---|
| B6-weighted ankle/toe proxy speed (m/s) | -0.00428 [-0.01473, +0.00525] | no resolved reduction |
| B6-weighted root–foot cancellation efficiency | +0.00516 [-0.00593, +0.01655] | uncertain small increase |
| High-frequency foot jitter RMS (m) | -0.000264 [-0.001971, +0.000827] | no resolved reduction |
| Root travel (m) | +0.0306 [-0.0281, +0.0885] | preserved; no resolved shift |
| Near-ground foot speed (m/s) | -0.00574 [-0.01829, +0.00492] | no resolved reduction |
| Foot-frame fraction below ground by >5 mm | **+0.000688 [+0.000220, +0.001183]** | small but resolved deterioration |
| Root-relative pose amplitude RMS (m) | +0.000665 [+0.000366, +0.000963] | tiny increase, not suppression |
| B6 sticking probability | -0.000885 [-0.003206, +0.001460] | no resolved change |

The main support-point coordinate is an ankle/toe joint proxy, not the posterior sampled B6 mesh support point. Treat that physical measure as a proxy. The independent geometric metrics include the near-ground displacement, foot joint speed, penetration, root travel, pose amplitude, joint speed, and acceleration distributions. No increased contact coverage was observed. Thus, the central physical outcomes do not meet the success criteria; the detected penetration increase weighs against an overall physical gain.

Raw weights show no coherent improvement either: ankle/toe proxy speed difference `-0.00596 m/s` [−0.02701,+0.01350], cancellation `-0.00103` [−0.01471,+0.01231], jitter `-0.00051 m` [−0.00269,+0.00100], root travel `-0.0310 m` [−0.1015,+0.0339], and penetration `+0.00142` [+0.00093,+0.00194]. The raw/EMA penetration increase is therefore consistent in direction, though the absolute fraction is small.

### Semantic and motion-quality screens

The 256-motion FID is a small-panel screen and is not a benchmark estimate. Per seed, update-zero EMA FID was 1.008/1.132; final EMA was 1.012/0.974; final raw was 0.791/0.834. FID rankings vary by seed and should not be treated as evidence of quality improvement. EMA R-Precision top-1 averaged 0.613 at update zero and 0.623 at +10k; paired CI for the +10k minus update-zero top-1 difference was `+0.0111` [−0.0263,+0.0486]. Matching distance changed by `−0.0415` [−0.1001,+0.0155], CLIP alignment by `+0.00018` [−0.00549,+0.00589], and diversity stayed similar. None gives a resolved semantic change. Raw comparisons and per-motion quality records are included alongside EMA.

The pose amplitude and root travel results do not indicate broad movement suppression. But generation metrics also do not show that the local physical constraint improved coordination. Root–foot cancellation changes are uncertain, not evidence of a clear gain.

## Historical controls and interpretation

The earlier +1,000 and +3,000 screens did not resolve physical gains; at +3,000, EMA CIs for proxy speed, jitter, cancellation, and root travel included zero. The complete +10,000 panel remains consistent with that outcome. Previous Stage 6B/E3, unrestricted B6, direct-z0, and coordinate-level Arm E results remain historical context rather than matched causal controls. Their evidence/reproducibility status is documented in `EXPERIMENTAL_HISTORY_REVIEW.md`.

Observed result: the RD model learned measurable denoising changes without collapsing movement, but did not produce a statistically supported native-generation improvement in the primary physical metrics. The t=0 root-relative foot errors do not improve; geometric penetration increases. A possible explanation is that the supervised decoder-space correction did not transfer into the sampled denoiser trajectory, or shared-parameter coupling diluted the feature-level restriction. This run does not distinguish those mechanisms.

## Decision

1. **Did local checks reproduce?** Yes, structural gradient routing and endpoint formula checks passed.
2. **Did improvements transfer to native generation?** No clear transfer was observed at +10,000.
3. **Did physical gains exceed movement suppression?** No physical gain was established; motion amplitude and travel were preserved.
4. **Was quality preserved?** No clear semantic degradation was measured, but small-panel metric intervals are broad.
5. **Is the coordination problem solved?** No.

Do not adopt root-detached supervision as a successful vanilla-MARDM baseline on this evidence. The most defensible next step is to retain vanilla MARDM as the reference and require a matched vanilla fine-tuning control before any follow-up causal claim. If further work is approved, it should first verify the observed train-to-sampling transfer gap with a small preregistered matched control, not broaden the objective or tune guidance.

## Artifact index

- Implementation and commands: this directory's `objective.py`, `train.py`, `preflight.py`, `generate_panel.py`, `score_panel.py`, `evaluate_reconstruction.py`, `evaluate_quality_panel.py`, `summarize_final.py`.
- Final paired results: `results/final_10000/paired_summary.json` and per-motion CSVs. It contains the full physical/quality summaries, reconstruction manifests, contrasts and bootstrap intervals.
- Checkpoint hashes and optimizer milestone summaries: `results/final_10000/`.
- Large checkpoint files: `/disk4/jaehoon/MARDM/root_detached_physical_supervision/checkpoints/` (not in Git).
- Generated motion arrays: `/disk4/jaehoon/MARDM/root_detached_physical_supervision/generations/` (not in Git). Their SHA-256 values are recorded in `results/final_10000/generation_manifest.json`.
- Raw evaluation outputs and generation provenance remain on server storage; `paired_summary.json` records their paths.

A final matched-animation set was not produced for this run. Existing animations from other branches were not substituted because their checkpoint/sampler conditions do not match these final comparisons.
