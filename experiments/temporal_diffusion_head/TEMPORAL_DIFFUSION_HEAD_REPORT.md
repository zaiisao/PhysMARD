# Temporal Diffusion Head: Final 1,000-Update Report

## Executive result

This experiment tested whether communication among evolving noisy temporal
tokens in MARDM's inner DDPM head reduces its dependence on iterative MAR. It
compared a token-wise residual adapter (T0) against a parameter-matched local
temporal adapter (T1), with the pretrained model and every other network
component frozen.

The experiment does **not** support continuing this same T1 design to +3,000
updates. Both arms learned the denoising task and improved held-out epsilon
MSE, but T1's neighboring-token Jacobian response remained very small, and T1
did not consistently outperform T0 in native generation. Under MAR=1, neither
adapter recovered a meaningful portion of the base model's MAR=1 to MAR=18
physical-quality gap. MAR=18 remained the dominant factor.

This is negative evidence for this adapter and 1,000-update budget, not a
disproof of temporal communication as a general modeling hypothesis.

## Question and experimental controls

The hypothesis was that token-wise DDPM predictions cannot coordinate
stochastic motion changes well, and that neighboring evolving noisy tokens
should communicate inside each inner reverse-diffusion step. The experiment
was deliberately free of physical supervision.

| Arm | Adapter | Bottleneck | Receptive field | Trainable parameters |
|---|---|---:|---:|---:|
| T0 | Token-wise residual | 33 | 1 token | 124,803 |
| T1 | Temporal residual convolution | 32 | 5 tokens (±2) | 125,248 |

Parameter counts differ by 0.36%. The output projection is zero-initialized,
so both arms reproduce the original denoiser at initialization. The adapter
is applied only to currently queried DDPM tokens on the original temporal
grid. Padding, visible positions, masked targets, examples, batch
replications and CFG conditional/unconditional groups cannot become false
neighbors. The frozen MARDM, AE, MAR Transformer and text encoder remain
unchanged. The objective is the original epsilon-prediction DDPM MSE.

The paired training loop resets Python, NumPy, CPU Torch and CUDA RNG states
between arms and verifies stream parity. Each arm used AdamW (LR `1e-4`, betas
`0.9/0.99`, weight decay `1e-5`), batch 64, four-way noisy-token replication,
EMA decay `0.995`, seed `3407`, and exactly 1,000 updates. No 3,000 or 10,000
update training was run.

## Preflight and implementation validity

- T0 and T1 exactly match the pretrained output at initialization: loss and
  generation maximum absolute differences were zero in the tested cases.
- The parity matrix included partial/all masks, variable lengths, MAR 1/18,
  CFG 1/4.5, and multiple diffusion timesteps.
- An adapter-only Jacobian probe confirmed T0 has no cross-token response.
  T1 has direct response only within ±2 positions; neither arm mixes examples.
- A reversible T1 AdamW update was finite and changed output by a small amount.
- Frozen components remained frozen. Training consumed the original MARDM
  loss, noise schedule and mask distribution.
- A necessary CFG=1 batch-shape correction in `MARDM.forward_with_CFG` is
  documented in `IMPLEMENTATION_AUDIT.md`; it has exact zero-adapter parity.

The run used the project Python environment (PyTorch 2.2.0, CUDA 12.1) on an
RTX A6000. The official MARDM-DDPM-XL raw checkpoint SHA-256 is
`142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526`; the AE
SHA-256 is `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`.
The exact provenance, including normalization and panel hashes, is in
`manifests/reproducibility.json`.

## Training and held-out denoising

Both adapters completed all saved milestones (0, 16, 100, 300, 1,000). The
paired RNG parity flag remained true. Training took 221.85 seconds for 1,000
updates on an RTX A6000; peak GPU memory was approximately 2,356 MiB. No
nonfinite values or sustained loss divergence occurred. At +1,000, paired
training losses were approximately 0.02545 (T0) and 0.02550 (T1).

On the same 64 held-out validation motions, mask draws and noise, both arms
substantially reduced mean epsilon MSE. Sixty-two motions had observed query
tokens under the sampled native masks; two had none and were explicitly
marked missing for that condition.

| Weights | Initial MARDM | T0 +1,000 | T1 +1,000 |
|---|---:|---:|---:|
| Raw | 0.038392 | 0.023671 | 0.023792 |
| EMA | 0.038392 | 0.023798 | 0.023976 |

T0 was slightly better than T1 at +1,000. At intermediate EMA milestones,
T0 also had lower held-out MSE than T1 (0.03517 vs 0.03619 at +100; 0.02714
vs 0.02831 at +300). This establishes denoising adaptation, but not better
temporal physical coordination.

## Learned temporal communication

At initialization T1's cross-token derivatives are zero because the adapter
output projection is zero. By +100, it had learned measurable response to
neighboring noisy tokens; response grew through +1,000 and remained exactly
within the intended two-token radius. T0 remained cross-token zero.

At +1,000, the average same-token input-to-epsilon Jacobian response was
about 38.23 L2. Neighbor responses were about 0.020–0.027 L2 at offsets ±1
and ±2 (roughly 0.05–0.07% of the same-token response per offset). Thus T1
did learn the allowed communication path, but it used it weakly. The response
was measured across diffusion indices 0, 4, 9, 24, 40 and 49; exact
per-timestep/per-offset values are in
`results/cross_token_timestep_summary.csv` and
`results/cross_token_jacobian/input_token_to_epsilon.json`.

## Context and noise probes

Held-out probes used partial clean-reference context and all-mask context at
reverse indices 0, 4, 9, 24, 40 and 49. No paired imperfect generated-context
probe was available, so that cell is not claimed. At all-mask index 49, the
clean-latent estimate is highly unstable for every arm: initial-model world
joint RMSE was about 3.49 m, versus 6.21 m for T0 EMA and 7.84 m for T1 EMA,
even though the initial model's epsilon MSE there was very low. This is
terminal-noise amplification in a decoded `x0` probe, not a final generated
motion metric. It warns against reading low epsilon error at the noisiest
step as physical reconstruction quality.

For a same-weight comparison (raw checkpoints), the all-mask factorial also
shows why epsilon MSE is insufficient. At diffusion index 0, T0/T1 reduce
epsilon MSE and world-joint RMSE slightly. At index 24, epsilon MSE decreases
from 0.02272 to 0.02115/0.02113, while world-joint RMSE rises from 0.2312 m
to 0.2418/0.2398 m. At index 49, epsilon MSE is still small but decoded
world-joint RMSE is 3.49 m for the base, 6.39 m for T0 and 9.38 m for T1.
Partial clean context shows the same basic pattern: epsilon error falls, but
decoded error does not consistently improve. This is a representation of
the amplification from recovering clean latents at large noise, not evidence
that generated final motions have multi-meter errors.

## Native generation protocol

Saved generations use the fixed 64-motion development panel, original
captions and requested lengths, temperature 1, native MAR 1 and 18, CFG 1
and 4.5. The +100 screen uses the first 32 panel entries and seed 7011; +300
uses all 64 and seed 7011; +1,000 uses all 64 with seeds 7011 and 7012. Raw
and EMA adapter weights are evaluated separately. Identical seed, caption,
length, token order and stochastic initialization are used within each
paired condition.

The `base_stepNNNN` filenames identify the evaluation grid, not a changed
baseline checkpoint: every base archive uses the same official pretrained
MARDM checkpoint and no adapter. The archives and their SHA-256 values remain
on server storage at `/disk4/jaehoon/MARDM/temporal_diffusion_head/`; compact
per-motion results and grid manifests are in `results/`.

### Final +1,000 primary physical metrics

The table below reports EMA adapter weights (the base has only its pretrained
checkpoint) and averages the two paired generation seeds. Near-floor foot
speed is B6-independent; the ankle/toe support speed and cancellation values
are B6-posterior-weighted proxies. Lower speeds do not by themselves establish
better coordination, so root travel, pose amplitude, jitter and cancellation
are shown alongside them.

| Condition | Near-floor speed (m/s) | HF foot jitter (m RMS) | B6 sticking support speed (m/s) | Root-foot cancellation | Root travel (m) | Pose RMS (m) |
|---|---:|---:|---:|---:|---:|---:|
| Base MAR 1 | 0.5790 | 0.0342 | 0.2967 | 0.4759 | 2.344 | 0.3008 |
| T0 EMA MAR 1 | 0.5771 | 0.0349 | 0.3134 | 0.4531 | 2.386 | 0.3034 |
| T1 EMA MAR 1 | 0.5771 | 0.0350 | 0.3054 | 0.4703 | 2.382 | 0.3033 |
| Base MAR 18 | 0.2522 | 0.0253 | 0.0617 | 0.6888 | 2.719 | 0.3057 |
| T0 EMA MAR 18 | 0.2451 | 0.0227 | 0.0545 | 0.6744 | 2.522 | 0.3075 |
| T1 EMA MAR 18 | 0.2478 | 0.0228 | 0.0543 | 0.6740 | 2.520 | 0.3078 |

For EMA, at MAR 1 the adapter changes to independent near-floor speed are about
0.3%; jitter is slightly higher, and the B6 support speed and cancellation
point estimates do not improve. T1 has a small B6 proxy improvement versus
T0, but no broad physical advantage. At MAR 18, both adapters have slightly
lower foot speeds and jitter than baseline, but root travel is lower by about
7%, while the two arms are effectively tied. These shared adapter effects
cannot be attributed to temporal communication; the reduction could also
reflect altered motion dynamics. The full paired per-motion bootstrap results
are in `results/native_paired_contrasts.csv`.

The paired T1-minus-T0 contrasts at +1,000 (64 source-motion clusters, 128
motion/seed pairs) make the trade-off clearer. Positive foot speed/jitter
means T1 is worse; positive cancellation efficiency means T1 is better.
The reported means were recomputed directly from the paired per-motion rows;
the bootstrap resamples source-motion IDs and keeps both generation seeds
together within each sampled cluster.

| MAR | Metric | T1 − T0 | 95% motion-cluster CI | Reading |
|---:|---|---:|---:|---|
| 1 | Near-floor foot speed (m/s) | +0.00001 | [−0.00469, +0.00384] | No detectable change |
| 1 | HF foot jitter (m RMS) | +0.000112 | [+0.000004, +0.000224] | Tiny worsening |
| 1 | B6 support speed (m/s) | −0.00798 | [−0.02264, +0.00613] | Unresolved decrease |
| 1 | B6 root-foot cancellation | +0.01725 | [+0.00015, +0.03583] | Small proxy improvement |
| 18 | Near-floor foot speed (m/s) | +0.00264 | [−0.00325, +0.00852] | No detectable change |
| 18 | HF foot jitter (m RMS) | +0.000141 | [−0.000264, +0.000536] | No detectable change |
| 18 | B6 support speed (m/s) | −0.00020 | [−0.00212, +0.00141] | No detectable change |
| 18 | B6 root-foot cancellation | −0.00033 | [−0.00828, +0.00731] | No detectable change |

For EMA, the only clear T1-over-T0 physical signals at MAR 1 are a very small
increase in high-frequency jitter and a B6-dependent cancellation-proxy increase.
The B6 support-speed interval includes zero, and the B6-independent
near-floor speed is unchanged. This does not meet the requirement for
consistent improvements across independent physical metrics.

Raw weights show a different T1-versus-T0 pattern and are reported separately.
At MAR=1, T1−T0 near-floor speed is −0.00460 m/s (CI −0.00746 to −0.00172),
jitter is −0.000140 m RMS (CI −0.000249 to −0.000023), and cancellation
efficiency is +0.01898 (CI +0.00037 to +0.03874). However, versus the original
base, T1 raw near-floor speed remains statistically unresolved (−0.00470,
CI −0.01438 to +0.00366) and jitter is significantly worse (+0.00079,
CI +0.00040 to +0.00118). At MAR=18, raw T1−T0 cancellation is lower by
0.00995 (CI −0.01965 to −0.00039), and root travel is lower by 0.069 m
(CI −0.134 to −0.006). Thus the raw MAR=1 T1 advantage is mainly relative to
a somewhat worse T0 update and does not establish improvement over vanilla
MARDM. Raw and EMA effects are not interchangeable.

Against the original baseline, both arms significantly increase MAR=1
high-frequency jitter (T0 +0.00077 m RMS, CI +0.00038 to +0.00114; T1
+0.00088 m RMS, CI +0.00047 to +0.00131), while near-floor speed differences
include zero. At MAR=18 both arms significantly lower jitter by about
0.0025–0.0026 m RMS, but root travel is also lower by about 0.20 m
(approximately 7%, with paired CIs excluding zero). Root-relative pose RMS
slightly increases rather than decreases. This is a metric trade-off, but it
does not show T1-specific coordination: T0 shares it, and the semantic
summaries also decline under MAR=18.

At +300, the full 64-motion single-seed EMA results tell the same story:
under MAR 1, base/T0/T1 near-floor speeds were 0.5649/0.5483/0.5475 m/s and
HF jitter was 0.03375/0.03366/0.03370 m RMS. T0 and T1 were nearly equal.
MAR 18 reduced the physical metrics much more. The +100 32-motion screen is
exploratory only.

The final MAR=1, CFG=1, EMA activity-stratified means are also mixed rather
than showing a uniform T1 effect. The panel has only three stationary
clusters, so those entries are especially descriptive.

| Activity | Motion clusters | Near-floor speed base / T0 / T1 (m/s) | HF jitter base / T0 / T1 (m RMS) |
|---|---:|---:|---:|
| Stationary | 3 | 0.522 / 0.527 / 0.531 | 0.0316 / 0.0325 / 0.0325 |
| Walking | 13 | 0.672 / 0.673 / 0.678 | 0.0369 / 0.0377 / 0.0378 |
| Running | 12 | 0.692 / 0.677 / 0.669 | 0.0400 / 0.0404 / 0.0405 |
| Jumping | 9 | 0.430 / 0.437 / 0.428 | 0.0286 / 0.0306 / 0.0306 |
| Dancing | 10 | 0.604 / 0.616 / 0.626 | 0.0361 / 0.0374 / 0.0378 |

The metric direction differs by activity, and all adapter groups have higher
mean HF jitter than the base for these strata. Full category-level metric
summaries are in `results/native_category_summary.csv`.

### MAR-benefit recovery

For the final +1,000 EMA, CFG=1 condition, the point estimate of MAR benefit
recovered at MAR 1 is about 0.6% for independent near-floor speed in both
T0 and T1. Both adapters recover a negative fraction for HF jitter,
B6-weighted support speed and root-foot cancellation because those MAR=1
metrics are slightly worse than the base. T1 therefore does not recover a material part of the original MAR
benefit. Exact point estimates by milestone and metric are in
`results/mar_benefit_recovery.csv`; they are descriptive ratios, not paired
causal estimates.

![Recovery of baseline MAR benefit](results/plots/mar_benefit_recovery.png)

### Semantic and motion-quality metrics

At +1,000, MAR=1, CFG=1, mean two-seed small-panel FID was 8.23 for the base,
5.06 for T0 EMA and 5.20 for T1 EMA; T0 and T1 both shift the generated feature
distribution, with no T1 advantage. Mean CLIP alignment was 0.614/0.600/0.605
and matching distance 3.74/3.43/3.45 for base/T0/T1. At MAR=18, FID was
2.74/4.19/4.85, CLIP alignment 0.556/0.539/0.535, and matching distance
4.04/4.37/4.46. These 64-motion FID estimates are unstable and should not be
compared to benchmark FID. R-precision and per-motion CLIP/matching contrasts
with motion-cluster bootstrap intervals are saved in
`results/quality_paired_contrasts.csv`.

At MAR 1, paired per-motion CLIP differs by +0.0053 (T1−T0, 95% CI +0.0020
to +0.0087), while R-precision and matching-distance intervals overlap zero.
At MAR 18, T1−T0 CLIP is −0.0044 (CI −0.0157 to +0.0061). The two-seed mean
FID is worse for T1 than T0 in both settings, although these 64-motion FID
estimates are not statistically reliable.

There is no consistent T1 semantic-quality advantage. At MAR 18, both
adapters show worse small-panel FID and matching distance than the original
model. Root travel also decreases. This cautions against calling their small
physical metric changes genuine coordination gains.

## Reverse-diffusion progression

The saved MAR=1 traces contain coherent full-sequence clean estimates at each
of 50 DDPM steps for five representative fixed prompts (stationary, walking,
running, jumping and dancing), using the same seed across base/T0/T1. Metrics
are recomputed on each clean estimate. At the noisiest steps, absolute
decoded speed and penetration are amplified and should be interpreted as
intermediate-state sensitivity. The curves show how these values evolve as
noise is removed; they do not isolate causal effects from stochastic
trajectory divergence. The trace tensor archive is external, and compact
trace metrics are committed at `results/traces/`.

Static paired renderings use the first panel item in each activity class;
poses are root-centered for readability, with root paths shown separately.
This avoids selecting examples based on outcome.

| Activity | Paired pose frames | Root path |
|---|---|---|
| Stationary | ![Stationary base, T0 and T1 poses](results/visualizations/stationary_seed7011_mar1_cfg1.png) | ![Stationary root paths](results/visualizations/stationary_root_trajectory_seed7011.png) |
| Walking | ![Walking base, T0 and T1 poses](results/visualizations/walking_seed7011_mar1_cfg1.png) | ![Walking root paths](results/visualizations/walking_root_trajectory_seed7011.png) |
| Running | ![Running base, T0 and T1 poses](results/visualizations/running_seed7011_mar1_cfg1.png) | ![Running root paths](results/visualizations/running_root_trajectory_seed7011.png) |
| Jumping | ![Jumping base, T0 and T1 poses](results/visualizations/jumping_seed7011_mar1_cfg1.png) | ![Jumping root paths](results/visualizations/jumping_root_trajectory_seed7011.png) |
| Dancing | ![Dancing base, T0 and T1 poses](results/visualizations/dancing_seed7011_mar1_cfg1.png) | ![Dancing root paths](results/visualizations/dancing_root_trajectory_seed7011.png) |

## Computational cost and saved checkpoints

The adapter adds about 0.36% parameter count relative to its matched control.
Training both arms to 1,000 updates took 221.85 seconds total on one RTX
A6000; peak memory was approximately 2.36 GiB. Checkpoints at 0, 16, 100,
300 and 1,000 include raw and EMA adapter states, optimizer, RNG and paired
stream state on server storage. Checkpoints and generated tensors are not in
Git. Per-grid generation latency was not retained in the final grid manifests,
so no exact T0-versus-T1 sampling-latency claim is made.

## Interpretation and decision

1. **Does T1 learn temporal communication?** Yes, within ±2 tokens, but its
   learned neighboring response is tiny relative to same-token response.
2. **Does that communication improve held-out denoising?** Not over T0;
   T0 has marginally lower held-out epsilon MSE at +1,000.
3. **Does T1 improve native physical coherence under MAR 1?** No consistent
   evidence. Independent near-floor speed is essentially unchanged, jitter
   is not improved, and the B6 cancellation/speed proxies do not establish
   better root-foot coordination.
4. **Does T1 recover MAR 18's benefit?** No. The estimated recovery is near
   zero or negative for the primary metrics.
5. **Are shared adapter changes evidence for temporal communication?** No;
   T0 is the capacity control, and both arms sometimes move metrics similarly.
6. **Does motion quality remain competitive?** At MAR 1 semantic results are
   mixed and small-panel; at MAR 18 both adapter arms worsen FID and alignment
   summaries relative to baseline. Some MAR 18 physical changes accompany
   reduced root travel.

**Decision:** Do not extend this T1 adapter unchanged to 3,000 updates. The
result is inconclusive about stronger temporal-head designs, but the present
configuration lacks the T1-over-T0 native-generation effect required to
justify more training.

## Limitations

- The development panel is small; FID is particularly noisy at 64 motions.
- The +100 screen has 32 motions and one seed; +300 has 64 and one seed;
  only +1,000 has two matched seeds.
- B6 is a frozen auxiliary evaluator, not contact ground truth. The independent
  near-floor metric is not conditioned on true contact.
- There was no paired imperfect-generated-context denoising evaluation.
- Trace comparisons share initialization and seed but can diverge
  stochastically; intermediate estimates are not final-generation outcomes.
- Generation latency was not retained in the grid manifest. Training time,
  GPU peak memory and parameter counts are available.
- The experiment tests one adapter family and one 1,000-update budget. It does
  not establish that all temporal communication mechanisms are ineffective.

## Reproduction and data locations

See `README.md`, `config.json`, `manifests/reproducibility.json` and
`results/manifests/`. Run `analyze_results.py` after placing the external
evaluation folders at their configured artifact root to rebuild summaries,
paired bootstrap tables and plots. Motion-generation archives and adapter
checkpoints are stored at
`/disk4/jaehoon/MARDM/temporal_diffusion_head/` with SHA-256 values in the
grid manifests.
