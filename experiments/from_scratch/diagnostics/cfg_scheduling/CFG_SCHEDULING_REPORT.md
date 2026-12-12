# PhysMARD — Stage dependent CFG scheduling

## Research status

This branch implements inference only; no training, checkpoint edits, physical projection, contact-state optimization, or test-partition reads were performed. The sampler smoke tests passed, and Arm C is being evaluated on the immutable 64-motion development subset using the two matched seeds from the CFG origin audit. The 256-motion constant-CFG comparison remains in the separate `research/cfg-projected-guidance` process and is not duplicated here.

The validation screen is complete for Arms B and C: 64 motions, two matched seeds, eight schedules plus CFG 1 and CFG 4.5. All 54 generated cells, output hashes, and metric summaries are recorded in `results/`; generated motion arrays remain under `/disk4/jaehoon/MARDM/analysis/cfg_scheduling/phaseB64/` and are not tracked.

## Literature review

The three requested papers were checked against their publication pages and papers.

- Kynkäänniemi et al., “Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models,” NeurIPS 2024. The paper formulates CFG using a denoiser/noise standard deviation `sigma`, with `w(sigma)=w` only for `(sigma_lo, sigma_hi]` and `w=1` outside it. In that convention, `w=1` is ordinary conditional prediction. It reports improvements on ImageNet-512 and tests EDM2, DiT, and SDXL; it does not establish a human-motion result. Our `S2` is specified on discrete reverse progress `q`, as requested, so it is a hypothesis inspired by limited-interval guidance, not a sigma-equivalent reproduction. [NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2024/file/dd540e1c8d26687d56d296e64d35949f-Paper-Conference.pdf)
- Wang et al., “Analysis of Classifier-Free Guidance Weight Schedulers,” arXiv:2404.13040, published in TMLR (December 2024). Their CFG equation uses the additive convention `conditional + omega*(conditional-unconditional)`, so their `omega=0` means ordinary conditional output; this differs by one from this project’s `w=1` convention. They area-normalize schedules for comparisons and report monotonically increasing schedules as a useful heuristic, while tuned parameterized schedules do not generalize reliably across tasks/models. Their experiments are image/class-conditional diffusion, not motion. [TMLR paper](https://openreview.net/pdf?id=SUMtDJqicd)
- Papalampidi et al., “Dynamic Classifier-Free Diffusion Guidance via Online Feedback,” arXiv:2509.16131, published at ICLR 2026. It chooses a per-step CFG scale by greedy search against latent-space evaluators; its equation uses the standard scale `s=1` for conditional output. It reports text-image results, including Imagen 3, and is not a fixed hand-designed schedule or a motion-generation study. [ICLR 2026 paper](https://openreview.net/pdf?id=z9YC9bvfUL)

Additional adjacent evidence appeared in “Improving Classifier-Free Guidance in Masked Diffusion: Low-Dim Theoretical Insights with High-Dim Impact,” ICLR 2026. It analyzes masked diffusion and reports early high guidance can harm generation quality. This supports testing outer MAR timing but is not evidence about PhysMARD’s continuous-latent nested MAR–DDPM sampler. [ICLR 2026 paper](https://openreview.net/pdf/e5eb273325e2cc5595c188356af37462a3429208.pdf)

Comparable motion work exists: MoMADiff applies CFG to its outer latent-condition transformer and explicitly does not apply it to the diffusion head. It uses a MAR-like motion process, but does not report the nested DDPM scale schedules studied here. Thus the report makes no novelty claim for scheduled CFG; the distinct question is its physical–semantic effect in PhysMARD’s two nested sampling axes. [MoMADiff paper](https://storage.googleapis.com/lacuna-pdfs-lunar-airport-385023/pdfs/69/11/6911c96a1dd1adc143ceb6d035516ccac17bba54664937a0a7b18380146a59c8.pdf)

## Definitions and sampler indexing

The helper implements `w(k,t)=1+3.5*s(p,q)`, where `p=mar_index/(K-1)` and `q=reverse_index/(T-1)`. `MARDM.generate` iterates MAR passes from first to last. The Gaussian reverse loop iterates the respaced DDPM indices from highest noise to clean; the reverse-loop index is used for `q`, not the raw training timestep. For the current 50-step cosine sampler, this makes `q` linear in **reverse-sampling progress**. It is not linear in noise standard deviation, SNR, or log-SNR. This distinction is why `S2` is documented as a progress interval and is not described as matching the paper’s sigma interval.

The eight schedules follow the requested definitions: constant, increasing DDPM, limited DDPM (`0.25 <= q <= 0.75` inclusive), increasing MAR, joint increasing, decreasing DDPM, decreasing MAR, and strict early-MAR/high-noise suppression. CFG 1 remains the ordinary conditional baseline; CFG 4.5 remains the strong constant baseline. `budget_matched_constant_scale` uses the mean additional scale over the actual discrete MAR×DDPM grid.

## Implementation and replay

The inference change is limited to `MARDM.forward_with_CFG`, `MARDM.generate`, `DiffMLPs.sample`, `SimpleMLPAdaLN.forward_with_cfg`, and the Gaussian reverse sampler. Scheduled draws keep paired conditional/unconditional branches for every step, including `w=1`, so branch shape and random-number consumption do not switch when a schedule crosses 1. The sampler reuses the same initial and reverse Gaussian tensors; the doubled branch receives duplicated replay noise and only the first generated branch is returned. MAR remasking, token order, timestep respacing, temperature, and non-guided output channels are unchanged. The inner CFG combination operates on the model prediction channels: epsilon is not reinterpreted as direct clean prediction, and fixed-state epsilon-to-clean conversion remains in the existing DDPM code.

A `GuidanceBudgetRecorder` stores the sum of per-token L2 norms of `(w-1)(z_c-z_u)` over valid selected tokens at each `(MAR, reverse-DDPM)` stage. This is a realized displacement proxy, not a physical or semantic score. The schedule’s nominal mean additional scale and the per-stage realized sum are saved with each generation.

## Checkpoints and panel

The generation driver loads EMA weights only:

- Public pretrained MARDM-DDPM-XL, epsilon prediction, checkpoint SHA-256 `142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526`.
- Arm B VLB EMA, direct-`x0`, 101,000 updates, SHA-256 `9eb626d6697d16d602737338d5267185ad015f42b5ded2d051c180d5e3147419`.
- Arm C VLB plus endpoint-velocity EMA, direct-`x0`, 101,000 updates, SHA-256 `f7588cb6ebe1879820527fd429b23c68e4f2435d52d421cd63435f5755eba706`.

The fixed 64-item validation manifest is reused from the previous CFG origin audit. The two seeds are 712046 and 712047. For full-panel jobs the generator checks the official CFG 1 Gaussian-bank hash and token-order hash against the previous audit and requires exact Arm B/C CFG 1 latent parity before proceeding. The smoke subset uses five representative categories and is not compared to full-batch stochastic arrays because changing batch composition changes the random bank.

## Verification already completed

- Five dependency-free schedule, boundary, budget, and synthetic realized-budget tests pass.
- CPU wrapper regression covers selected-token masks, CFG 1, CFG 4.5, and scheduled paired branches.
- GPU 1, NVIDIA RTX A6000: four-step synthetic Gaussian sampler smoke passed over all schedules.
- GPU 1: five-motion real-model smoke passed for CFG 1, CFG 4.5, and all eight schedules, with finite outputs and identical replay-bank and token-order hashes across cells.
- Arm C full-panel seed 712046 CFG 1 reproduced the previous saved latent arrays exactly (`max_abs_delta=0`). Its official noise-bank and token-order hashes also match the previous origin audit exactly.
- Full-panel CFG 1 latent parity is exact for both Arm B and Arm C against the prior generation audit; the Gaussian-bank and token-order hashes also match. CFG 1/4.5 use paired noise across the schedule cells. The constant schedule is bitwise equal to native CFG 4.5 in Arm C.
- Evaluation uses the existing audited per-motion physics and semantic metric functions. Motion-level physical means use 4,000 bootstrap draws clustered by source motion ID, averaging the two seed outcomes within each source cluster. FID and diversity are descriptive two-seed values, not reliable population estimates at this panel size.
- Summary results (lower drift/jitter is favorable; FID is lower-is-better):

| Arm | Setting | FID | Low-frequency drift (cm/s) | High-frequency jitter (cm) | CLIP alignment |
|---|---|---:|---:|---:|---:|
| B | CFG 1 | 3.072 | 21.31 | 0.497 | 0.524 |
| B | CFG 4.5 | 1.434 | 25.47 | 0.620 | 0.618 |
| B | DDPM increasing | 1.382 | 24.56 | 0.587 | 0.589 |
| B | DDPM limited | 1.461 | 22.59 | 0.567 | 0.595 |
| B | MAR increasing | 2.153 | 22.74 | 0.554 | 0.572 |
| B | Joint increasing | 2.237 | 21.68 | 0.551 | 0.560 |
| B | Early suppression | 1.444 | 25.04 | 0.619 | 0.588 |
| C | CFG 1 | 3.110 | 20.89 | 0.472 | 0.521 |
| C | CFG 4.5 | 1.454 | 25.05 | 0.608 | 0.614 |
| C | DDPM increasing | 1.410 | 24.19 | 0.564 | 0.591 |
| C | DDPM limited | 1.582 | 22.32 | 0.534 | 0.596 |
| C | MAR increasing | 2.197 | 22.70 | 0.528 | 0.574 |
| C | Joint increasing | 2.191 | 21.73 | 0.513 | 0.559 |
| C | Early suppression | 1.472 | 24.53 | 0.589 | 0.585 |

The limited DDPM interval is the clearest screen tradeoff in both arms: compared with CFG 4.5, it lowers drift by about 2.9 cm/s and jitter by 0.053 cm in B, and by 2.7 cm/s and 0.073 cm in C; its FID rises by 0.027 and 0.128 respectively. Joint increasing lowers drift more, but FID rises by roughly 0.80 in both arms. DDPM increasing gives the best FID among tested guided settings, but only a small physical improvement over constant 4.5. No schedule dominates across semantic and physical metrics. Treat these as hypotheses for a larger independent validation run, not a selected production setting.

Several evaluator fields are undefined for this setup (for example phase8d coverage and the fixed-mask contact metric); these are stored as null and excluded from interpretation. The run does not claim ground-truth contact correctness for freely generated motions. Full paired per-motion records and bootstrap summaries are in `results/metrics_per_motion.json.gz` and the two arm summary JSON files. No Pareto figure is included because the available physical contact measures are inferred proxies and no single scalar objective was prespecified.

## Interpretation safeguards

High-noise decoded clean estimates are not treated as verified contact failures. Free generations are evaluated using contact inference on each generated motion and B6-independent world-space geometry; recorded framewise contact masks are not applied. Physical improvement is checked alongside root/swing speed, contact coverage, airborne occupancy, joint acceleration, contact fragmentation, semantic alignment, and FID so a reduction caused by near-stationary or rigid motion is not called a success. FID on 64 items is a development diagnostic only.
