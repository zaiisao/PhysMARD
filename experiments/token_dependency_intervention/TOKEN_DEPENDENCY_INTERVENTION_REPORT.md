# PhysMARD: Causal Cross-Token Dependency Intervention

## 1. Objective and scope

This inference-only study tests whether statistical dependencies between latent token positions explain physical differences between MARDM's native MAR=1 and MAR=18 generation, and whether MAR=18 dependency structure can improve MAR=1 while preserving each token position's empirical latent-vector distribution. The official pretrained MARDM EMA, frozen HumanML3D AE, sampler schedule, and conditioning are retained. No training, fine-tuning, loss changes, model parameter updates, physical optimization, or metric-informed assignment occurred.

The official `MARDM.forward_with_CFG` CFG=1 branch duplicates the token mask although the logits are not duplicated, causing an invalid reshape. The initial launch failed before any samples were produced. The actual generation used a local conditional-only CFG=1 implementation that samples selected masked tokens with `DiffMLPs.sample(..., temperature=1, cfg=1)`, writes those values into the existing latent state, and leaves the original MAR mask schedule and DDPM sampler unchanged. The exact affected code and reproduction command are described in `README.md`.

## 2. Model, panel, and seeds

The original official MARDM-DDPM-XL checkpoint `/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar` was loaded from `ema_mardm` (SHA-256 `142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526`). The frozen AE checkpoint is `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar` (SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`). The existing 64-row validation panel is `/disk4/jaehoon/MARDM/temporal_diffusion_head/references/heldout_denoising_inputs.npz` (SHA-256 `35aa568acb2becbdcdd7aeca2e2252544668d56a044d99e22ef9febc6b010673`). HumanML3D training mean/std hashes are `b90becd...b006c` and `3a5604...29704` respectively; complete hashes and paths are in `results/storage_manifest.json`.

The stratified 16-caption subset was fixed by caption semantics from panel indices `[1,2,5,6,16,18,20,24,30,31,40,44,51,56,58,63]`: 3 stationary, 5 walking, 2 running/rapid locomotion, 2 jumping, and 4 dancing. The running/rapid group contains one explicit jogging prompt and a second less-specific “moves quickly around” caption. Verbatim captions, source keys, requested lengths, token lengths, and seeds are in `results/generation_manifest.json` and `panel_selection.json`. Each caption and condition has 32 independent samples. Base seeds were deterministically separated by ensemble and caption; MAR1, MAR18, and the independent MAR18 reference used separate streams.

GPU 0 (RTX A6000) generated latent ensembles. GPU 2 (RTX A6000) ran frozen AE decoding, B6 inference, and frozen evaluation embeddings. GPUs 1 and 3 were occupied by vLLM and were not used or interrupted. PyTorch 2.2.0, CUDA 12.1. Model and AE parameters were not modified.

## 3. Interventions and conservation

For each caption, the three latent ensembles have shape `[32, valid_tokens, 512]`, zero-padded to 49 tokens in the saved archive. MAR1 and MAR18 are independently generated under native MAR iteration counts 1 and 18, CFG=1, temperature=1. A separate independently generated MAR18 ensemble is the restoration reference.

The supplied `token_dependency_interventions.py` was used. It constructs a shared whole-sequence permutation sham; independent token-position permutations; block permutations with block sizes 2, 4, and 8; positive MAR1 restoration via optimal assignment to independent MAR18 reference trajectories; and negative restoration after independently shuffling the reference trajectory's token positions. Token-position permutation is block size 1. Three permutation seeds were used. The same random permutation maps were paired across MAR1 and MAR18 within caption and seed.

Assignments use the supplied centered raw-latent inner-product cost (`scale=None`). No physical metric, B6 score, text score, or generated-motion metric contributes to the assignment. For every valid token position, the assignment maps all 32 output rows bijectively to the 32 source sample IDs. The source vector is copied without interpolation, scaling, or rounding. Thus the full 512D empirical latent-vector multiset at every token position is exactly conserved. All 576 saved assignment records passed bijection and inverse-reconstruction checks with zero maximum absolute error.

Positive restoration assignment is deterministic for a given source/reference pair. The code reruns it under three seeds but produces the same assignment; the decoded positive-restoration motion is stored once per caption. Negative restoration varies by seed. Whole-sequence shams only reorder intact source trajectories; their decoded arrays need not be duplicated because the source decoded arrays plus exact assignment recover them.

## 4. Decoding and metrics

Every unique condition was decoded with the same frozen AE. Outputs were denormalized with the HumanML3D training `Mean.npy`/`Std.npy` and canonical `recover_from_ric` conversion to 22 world-space joints in metres at 20 FPS. The saved decoded archive contains 496 condition/caption arrays of shape `[32,196,67]`; frames after each requested length are zero. The per-motion table has 18,944 rows over 37 metric conditions (including 3-seed whole-sequence sham aliases).

### Independent geometry

- **High-frequency foot jitter:** RMS of 5-frame moving-average residual for four foot x/z trajectories, using endpoint extrapolation.
- **Near-floor speed:** horizontal foot speed on transitions where either adjacent foot frame is within 5 cm of the floor.
- **Near-ground lag-4 displacement:** horizontal displacement over four frames (0.2 s) when both endpoints are within 5 cm.
- **Sustained near-ground displacement:** net horizontal displacement over contiguous near-ground runs of at least four frames.
- **Penetration:** fraction below −5 mm and average depth below zero.
- **Movement:** root travel/speed, root-relative pose RMS, and B6-nonsticking-weighted swing-support speed.
- **Root–support decomposition:** root, root-relative support, and world-support velocity energies plus their cross-term. The identity `world = root + relative` is verified; the maximum saved energy-identity residual is `4.92e-7`.

### Frozen B6 auxiliary metrics

The trained B6 model (SHA-256 `0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f`) inferred contact-state posteriors separately for each generated trajectory, using 16 geometry posterior samples. Reported metrics include grounded/sticking/sliding posterior coverage, posterior transition mass, MAP sticking-episode drift, posterior-weighted ankle/toe support-speed proxy, and posterior-weighted root-foot cancellation efficiency. The support-speed measure is an existing ankle/toe proxy, not the full sampled support surface; it is a frozen evaluator and does not affect assignment. No B6 likelihood/NLL against unavailable generated-motion contact labels is claimed.

### Semantics and diversity

The existing frozen MotionCLIP evaluator reports cosine similarity between each generated motion and its matching caption. Within-caption diversity is mean pairwise cosine distance in the frozen HumanML3D motion-matching evaluator embedding. Evaluation checkpoint hashes are recorded in `results/storage_manifest.json`. R-precision and FID are not reported: 16 captions with repeated identical text labels are not a valid retrieval benchmark, and the panel is too small for FID.

## 5. Statistical analysis

Metrics are first averaged across the 32 samples within each caption-condition. Contrasts are paired by caption. Bootstrap resampling uses 5,000 draws of caption clusters, stratified within the five motion categories. For permutation-gap analyses, the three assignment seeds are averaged within caption before bootstrap. Confidence intervals therefore quantify variability across the selected captions/categories; they do not represent variation across independent model checkpoint seeds. Exact per-motion rows and every bootstrap contrast are included in the compact results.

For lower-is-better physical metrics, the original gap is `MAR1 − MAR18`. For cancellation efficiency, higher is better and the sign is reversed. Gap fractions are emitted only when the caption-stratified 95% baseline-gap interval is positive. Destruction fraction is `(MAR18_permuted − MAR18)/(MAR1 − MAR18)`; restoration fraction is `(MAR1 − MAR1_restored)/(MAR1 − MAR18)`, with direction adjusted for higher-is-better metrics. Fractions are caption-level ratios averaged over captions; they are not ratios of pooled frame counts.

## 6. Results

### Baseline MAR gap

MAR=1 was worse than MAR=18 on jitter, near-floor speed, lag-4 displacement, B6 sticking proxy speed, and root-foot cancellation. Paired caption-bootstrap gaps were:

| Metric | MAR1 − MAR18 (or MAR18 − MAR1 for cancellation) | 95% CI |
|---|---:|---:|
| High-frequency foot jitter | +0.01225 m | [0.01001, 0.01464] |
| Near-floor foot speed | +0.3389 m/s | [0.2975, 0.3851] |
| Near-ground lag-4 displacement | +0.06281 m | [0.05430, 0.07225] |
| B6 sticking ankle/toe proxy speed | +0.2601 m/s | [0.2158, 0.3084] |
| B6 root-foot cancellation efficiency | MAR18 higher by 0.2164 | [0.1742, 0.2603] |

### Dependency destruction

MAR18 block-1 independent position shuffling worsened the metrics while preserving all position marginals. The mean fraction of the original MAR gap reproduced was 60.3% for jitter (95% CI 40.6–73.0%), 87.4% for near-floor speed (82.9–91.7%), 88.8% for lag-4 displacement (84.2–93.2%), 80.4% for B6 proxy speed (73.0–87.7%), and 100.5% for cancellation (88.8–114.7%). The jitter point estimate passes 50%, but its lower interval does not. For the other four principal metrics the complete intervals exceed 50%.

Block-size results generally decayed with larger blocks. For example, near-floor-speed gap reproduction was 87.4%, 73.9%, 42.8%, and 20.5% for block sizes 1, 2, 4, and 8. Lag-4 was 88.8%, 79.7%, 46.8%, and 21.8%. B6 sticking proxy speed was 80.4%, 38.6%, 6.7%, and 0.6%. This dose-by-block pattern supports a role for shorter-range cross-token organization. High-frequency jitter was noisier across block sizes; block size 2 had a wide interval.

### Dependency restoration

Positive transfer improved MAR1: jitter −0.00340 m (95% CI [−0.00391, −0.00285]); near-floor speed −0.0903 m/s ([−0.1130, −0.0736]); lag-4 −0.01817 m ([−0.02528, −0.01319]); B6 proxy speed −0.08573 m/s ([−0.1161, −0.0638]); cancellation efficiency +0.05638 ([+0.03678, +0.07953]). These effects are statistically supported but recover only 30.5% of the jitter gap (ratio CI 24.6–36.6%), 26.5% of near-floor speed (23.0–30.8%), 25.9% of lag-4 (22.2–30.0%), 31.6% of B6 proxy speed (27.1–36.3%), and 28.1% of cancellation (19.0–38.1%). No primary restoration interval reaches the provisional 50% gate.

The positive transfer did not show global movement suppression. Versus MAR1 it increased root travel by 0.0441 m (CI [+0.0009, +0.0879]) and pose RMS by 0.00248 m ([+0.00171, +0.00347]); MotionCLIP alignment changed −0.00584 (CI [−0.0228, +0.0131], unresolved), and within-caption evaluator diversity increased by 0.0607 ([+0.0360, +0.0869]). B6-weighted swing-support speed fell by 0.0328 m/s ([−0.0402, −0.0261]), about 5% of MAR1's value. This is a modest specific swing-speed trade-off; it does not account for the observed near-ground improvements by broad motion suppression.

### Controls and MAR1 sensitivity

All whole-sequence sham aggregate metrics were exactly invariant across the three seeds. Independent token permutation of MAR1 had essentially zero effect on near-floor speed (+0.00038 m/s, CI [−0.00276, +0.00370]) and lag-4 displacement (+0.00027 m, [−0.00066, +0.00140]); jitter changed by only −0.00021 m despite a narrow interval excluding zero. The B6 proxy rose by 0.0146 m/s ([+0.00168, +0.0260]), around 5.6% of the baseline gap. This is small compared with MAR18 destruction and does not meet the “unexpectedly strong MAR1 permutation response” validity concern.

The negative restoration using a dependency-destroyed MAR18 template did not recover independent near-floor speed or lag-4 displacement (fractions near zero with intervals crossing zero). Its B6 proxy moved in the wrong direction, and the small jitter change was far below the positive restoration effect. This negative-control specificity is broadly consistent with transfer of trajectory-level organization rather than any arbitrary template remapping.

### Semantic quality and movement differences across native MAR

MAR1's matching-caption MotionCLIP cosine exceeded MAR18 by 0.0760 (95% CI [+0.0269, +0.1222]); MAR18's within-caption motion-embedding diversity was higher by 0.188 (CI [+0.131, +0.242]). MAR1 had greater B6-weighted swing speed (+0.214 m/s) while MAR18 had slightly higher root travel (+0.209 m) and pose amplitude (+0.0060 m). The baseline physical advantage is therefore not simply the result of lower global motion, but lower swing speed and different semantic/diversity scores are relevant trade-offs. Positive restoration retained MAR1-level text alignment within uncertainty and slightly increased root travel/pose amplitude, while reducing swing speed modestly.

## 7. Decision gate

**Observed outcome: dependency destruction succeeds for several physical metrics; restoration is real but below the 50% threshold.** The whole-sequence sham passes; the negative control does not reproduce the main geometric restoration; MAR1 itself does not show a strong independent-permutation response. We therefore conclude that cross-token trajectory dependencies contribute substantially to MAR18's physical behavior in this panel, and that part of the advantage can be transferred without altering the MAR1 token marginals. The current assignment mechanism is insufficient to recover most of the gap.

This does **not** justify training or a new primary generation direction. It justifies an offline follow-up focused on restoration fidelity and dependency representation, with a preregistered success criterion of ≥50% reliable gap recovery across independent geometric and B6 metrics while retaining movement and semantic quality. Until that gate is met, the outcome is “dependencies matter, actionable solution not established.”

## 8. Limitations and artifacts

- One independent generated 32-sample ensemble per caption-condition; the three permutation seeds measure assignment randomness, not checkpoint/generation-seed uncertainty.
- Only 16 captions and five broad categories; running includes one explicitly jogging caption and one less-specific rapid-movement caption.
- Generated B6 posterior metrics use a 16-sample geometry posterior and ankle/toe proxy speed; no ground-truth generated contact paths exist.
- MotionCLIP and evaluator diversity are frozen proxies, not a full semantic benchmark. No FID/R-precision is claimed.
- A matching assignment uses unscaled raw latent coordinates. This exactly follows the supplied script's default but may be sensitive to latent channel scales. It was not tuned with physical outcomes.
- Decoded arrays and base latent ensembles are external research artifacts, not in Git. Their exact sizes and SHA-256 hashes are in `results/storage_manifest.json`; the per-motion metrics and assignments are committed.

The checked-in files include the supplied intervention code, generation/decoding/scoring/summarization/verification scripts, exact prompt manifest, assignment maps, all per-motion metric rows, caption-bootstrap summaries, full report, and representative plots.
