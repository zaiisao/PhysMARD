# PhysMARD — DDPM Schedule Refinement Diagnostic

## Executive result

Finer reverse transitions did **not** produce a consistent reduction in non-CFG physical errors. Native 50-step parity passed for every model. The largest favorable signal was at 500 steps for J0/J2: the fixed-support speed and root–foot cancellation ratio moved in a favorable direction while root travel stayed nearly unchanged and swing support speed rose. However, support-speed paired intervals still included zero, the result did not persist uniformly to 1,000 steps, and text alignment worsened at 500 steps. The official epsilon MARDM model instead became substantially worse in sticking speed and episode drift at 1,000 steps.

The nearest-integer timestep control at 250 steps closely matched fractional interpolation. This small screen therefore gives little evidence that fractional denoiser timestep queries are the main source of the observed differences. Overall, schedule refinement is not supported as a general physical fix.

## Experiment and parity

The supplied diagnostic ran on the eight-source validation panel, with seeds `2026121501` and `2026121502`, MAR=18, CFG=1, temperature=1, and natural fixed P3 geometry/contact conditions for the contact-conditioned models. It tested 50, 100, 250, 500, and 1,000 reverse transitions, plus a 250-transition nearest-integer timestep control. The original pretrained MARDM received text only; its outputs were scored with the same fixed P3 geometry/contact references.

The 50-step custom sampler matched native `p_sample_loop` within the script's `2e-4` tolerance:

| Model | Maximum absolute latent difference |
|---|---:|
| J0 EMA +1,000 | 9.54e-7 |
| J2 EMA +1,000 | 3.58e-7 |
| J3 EMA +1,000 | 7.15e-7 |
| Official MARDM-DDPM-XL EMA | 4.17e-7 |

The scheme models are direct-clean-latent predictors; the official MARDM checkpoint is an epsilon predictor. Their absolute values are descriptive across models. The primary inference is the within-model comparison to its own native DDPM50 result.

The refined sampler interpolates the existing 50-step cosine cumulative-alpha schedule in log space and evaluates the denoiser at corresponding fractional original timesteps. This is not a model trained with a 100-, 250-, 500-, or 1,000-step process. Initial noise was matched by MAR stage; stochastic reverse innovations were deterministic but not Brownian-coupled across resolutions.

## Physical results

Values below are condition means over eight source motions and two seeds. The paired differences and source-cluster bootstrap 95% intervals are in `results/paired_differences.csv`; all per-motion records are in `results/per_case.csv`.

### Fixed support speed across fractional-timestep schedules

| Model | 50 | 100 | 250 | 500 | 1,000 |
|---|---:|---:|---:|---:|---:|
| Official epsilon MARDM | 0.450 | 0.373 | 0.375 | 0.455 | 0.609 |
| J0 | 0.482 | 0.479 | 0.465 | 0.304 | 0.408 |
| J2 | 0.497 | 0.479 | 0.470 | 0.304 | 0.407 |
| J3 | 0.158 | 0.146 | 0.159 | 0.143 | 0.163 |

Speed is in m/s. These curves are non-monotonic. J0/J2 have a favorable 500-step point estimate, but at 1,000 steps the effect weakens. J3 is nearly flat. The original epsilon model improves at 100–250, then regresses, with 1,000-step fixed support speed exceeding its 50-step baseline.

### Paired changes from native 50 steps

Difference is refined minus 50; negative is favorable for the first three physical error measures. Each interval resamples the eight source motions as clusters, averaging the two seeds within source.

| Model / steps | Fixed support speed (m/s) | Episode drift (m) | Root–foot cancellation ratio | Root travel (m) | Swing support speed (m/s) |
|---|---:|---:|---:|---:|---:|
| Official epsilon / 500 | +0.006 [−0.268, +0.201] | +0.017 [−0.183, +0.162] | +0.003 [−0.046, +0.060] | +0.379 [−0.356, +1.262] | −0.018 [−0.214, +0.217] |
| Official epsilon / 1,000 | **+0.159 [+0.032, +0.337]** | **+0.152 [+0.059, +0.266]** | −0.005 [−0.055, +0.047] | **+0.721 [+0.362, +1.066]** | −0.001 [−0.332, +0.360] |
| J0 / 500 | −0.178 [−0.478, +0.027] | −0.097 [−0.347, +0.073] | **−0.046 [−0.072, −0.019]** | +0.003 [−0.306, +0.306] | +0.180 [−0.074, +0.447] |
| J0 / 1,000 | −0.074 [−0.157, +0.000] | −0.030 [−0.090, +0.024] | −0.035 [−0.089, +0.021] | +0.103 [−0.243, +0.458] | +0.215 [−0.115, +0.590] |
| J2 / 500 | −0.193 [−0.530, +0.031] | −0.098 [−0.379, +0.091] | **−0.052 [−0.074, −0.028]** | −0.011 [−0.351, +0.308] | +0.165 [−0.065, +0.422] |
| J2 / 1,000 | **−0.090 [−0.162, −0.023]** | −0.039 [−0.091, +0.007] | −0.043 [−0.094, +0.007] | +0.082 [−0.244, +0.395] | +0.202 [−0.120, +0.583] |
| J3 / 500 | −0.016 [−0.062, +0.019] | −0.007 [−0.040, +0.022] | −0.018 [−0.043, +0.008] | −0.167 [−0.377, +0.040] | −0.146 [−0.377, +0.013] |
| J3 / 1,000 | +0.005 [−0.023, +0.034] | +0.008 [−0.022, +0.037] | −0.024 [−0.053, +0.008] | +0.047 [−0.241, +0.357] | −0.021 [−0.211, +0.178] |

For J0/J2 at 500, the favorable cancellation-ratio change is not accompanied by lower root travel; swing speed increases in the point estimate. That is compatible with improved local coordination rather than global motion suppression, but fixed-support speed and episode-drift intervals include zero, and the result is exploratory. At 1,000, J2’s support-speed decrease is clearer, but episode drift and cancellation remain unresolved. Support-height absolute error decreases at J0/J2 1,000 by about 2 cm, while the support penetration fraction rises by about 0.09–0.10 in point estimates; penetration intervals are broad and cross zero. There is no consistent height/penetration improvement.

The J3 model has much lower absolute movement than J0/J2 at every schedule count (for example, root travel is 0.94 m at 50 steps versus 1.75–1.77 m for J0/J2). This is a checkpoint-level difference and must not be attributed to schedule resolution. Its smaller absolute support speed is therefore not, by itself, evidence that finer sampling improved coordination.

### Nearest-integer control

At 250 transitions, nearest-integer denoiser timesteps produce effects close to fractional timesteps. For fixed support speed, nearest minus fractional was −0.0047 m/s [−0.0148, +0.0008] for J0, +0.0006 [−0.0002, +0.0013] for J2, approximately zero for J3, and +0.0036 [+0.0020, +0.0053] for official MARDM. Episode drift, cancellation, and movement differences were similarly small. This indicates that fractional timestep interpolation is not driving the larger non-monotonic changes in this panel.

## Movement and semantic guardrails

The 500-step J0/J2 point estimates preserve root travel (changes +0.003/−0.011 m) and increase swing support speed (+0.180/+0.165 m/s), while whole-body speed falls by about 0.05–0.06 m/s. This does not look like simple root-travel suppression, but the eight-source sample does not establish a reliable physical gain.

Semantic scores use the existing HumanML3D evaluator; no tiny-panel FID is reported. CLIP alignment generally deteriorates as the sampler is refined:

- Official epsilon MARDM at 1,000 vs 50: −0.203 [−0.376, −0.033].
- J0 at 500 vs 50: −0.157 [−0.304, −0.014]; matching distance increases by 1.57 [0.59, 3.04].
- J2 at 500 vs 50: −0.146 [−0.307, approximately 0]; matching distance increases by 1.53 [0.44, 3.09].
- J3 at 500 vs 50: −0.201 [−0.288, −0.103].

These semantic results reinforce that the favorable J0/J2 500-step physical point estimates are not an unqualified quality improvement. All semantic per-motion scores and paired intervals are included in `results/semantic_scores.csv`, `results/semantic_summary.csv`, and `results/semantic_paired_differences.csv`.

## Runtime

Each saved archive contains eight motions. The approximate interval between the two seed archives for a condition (includes metric evaluation and file I/O) was about 7 s at 50 steps, 15 s at 100, 37 s at 250, 74 s at 500, and 149 s at 1,000. The full generation run occupied two A6000s concurrently (physical GPU 0 for J0/J2/J3, physical GPU 2 for official MARDM) and spanned about 33 minutes from first to last generated archive. These timings are approximate, not isolated sampler-kernel benchmarks.

## Conclusions

1. **Systematic physical improvement with resolution:** not observed.
2. **Movement-preserving coordination:** a promising but uncertain 500-step J0/J2 cancellation signal; it is not consistently supported by support speed or drift and does not persist uniformly at 1,000.
3. **Original pretrained epsilon model:** refinement past 250 does not help; 1,000 steps worsens support speed, episode drift, and root travel.
4. **Physics-trained models:** J0/J2 show a localized 500-step point improvement and J2 a support-speed decrease at 1,000, but uncertainty and semantic degradation prevent a general claim. J3 stays physically flat across resolutions.
5. **Fractional interpolation:** the 250-step nearest control is nearly indistinguishable from fractional-time evaluation.
6. **Decision:** do not adopt finer DDPM transitions as a general physical fix on this evidence. The result is an inference-time sampling diagnostic only, not evidence that training a genuine fine-step DDPM would have the same behavior.

The principal limitations are the eight-source panel, two stochastic seeds, incomplete coupling of reverse innovations across resolutions, and the mismatch between epsilon and direct-xstart prediction across model families. Framewise pose-to-reference RMSE is present in the supplied metric table but is not interpreted as a generation reconstruction error because these are stochastic, unpaired generations.

## Artifacts and reproduction

- [Per-motion physical metrics](results/per_case.csv)
- [Paired physical contrasts and source-cluster intervals](results/paired_differences.csv)
- [Condition means and intervals](results/condition_summary.csv)
- [CLIP/matching results](results/semantic_scores.csv)
- [Run/checkpoint manifest](results/run_manifest.json)
- [Native parity](results/parity.csv)
- [Sliding curve](results/sliding_by_steps.png)
- [Cancellation curve](results/cancellation_by_steps.png)
- [Movement preservation curves](results/movement_preservation_by_steps.png)

Generated motion arrays remain on server storage at `/disk4/jaehoon/physmard_ddpm_refinement` (19 MB, 60 NPZ files) and are not committed.
