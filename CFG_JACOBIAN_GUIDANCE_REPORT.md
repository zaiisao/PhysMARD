# PhysMARD: Jacobian-Aware CFG Causal Sampling Validation

## Current decision gate

| Phase | Status | Result |
|---|---|---|
| G1 local implementation parity | **Pass** | Mobile archive inputs verified, all 48 local examples replayed, omitted sampler tensors reconstructed, and fresh B/C denoiser predictions checked at the captured states. |
| G2 paired single-transition terminal comparison | **Complete** | 60 intervention cells across two historical EMA checkpoints, three stages, and two paired seeds; no consistent terminal gain for equal-norm GN. |
| G3 propagation | **Complete** | All 60 branches traced through 50 reverse steps; the immediate correction largely decays before the terminal motion. |
| G4 repeated application | **Stopped at decision gate** | The primary single-transition result did not establish a credible terminal improvement. |

No training, fine-tuning, or checkpoint modification occurred. G1 replay ran on GPU 2; G2/G3 inference and evaluation ran on GPU 0. Existing VLLM processes on GPUs 1 and 3 were left undisturbed.

## Inputs and provenance

- Branch `research/cfg-jacobian-guidance`, based on `44d8b065528637d4952ebc35a5e8f33723a31e71`.
- The user replaced the earlier archive with `physmard_cfg_G1_mobile.zip`. Every entry in its `SHA256SUMS` passed; the archive and weights are not included in Git. Superseded archive copies were removed from the branch index.
- AE checkpoint SHA-256 verified as `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`.
- Historical B/C direct-z0 EMA checkpoint SHA-256 values: B `9eb626d6697d16d602737338d5267185ad015f42b5ded2d051c180d5e3147419`; C `f7588cb6ebe1879820527fd429b23c68e4f2435d52d421cd63435f5755eba706`. Both are 101k EMA checkpoints. The frozen B6 SHA and full sampler configuration are in `experiment_config.json`.
- The mobile bundle's `probe_eval_mean.npy` and `probe_eval_std.npy` were used for the local physical objective. This follows `ACTUAL_CFG_README.md`; the initial training-normalization run was discarded by the source work.
- Missing sampler tensors were reconstructed using the historical matched-state NPZs, B/C EMA checkpoints, original panel, and the supplied extraction script. All CFG=1/local paired `x_t` tensors matched bitwise (`max_abs=0`). Reconstructed conditional, unconditional, guided clean latents, and posterior coefficients matched the mobile retained arrays exactly.
- The current noisy states and means are from saved matched server states. Fresh denoiser forward passes were then evaluated at those exact states and compared with the reconstructed predictions and means. This is state-level model replay, not a new generation run.
- G2/G3 used 64 development motions, seeds 712046/712047, identical initial and reverse-transition noise, text inputs, lengths, remasking streams, and token order. Noise-bank hashes match the causal-intervention reference. At MAR=1 all valid tokens were selected (2,384 selected tokens over the panel batch).
- `reverse_index` counts sampling-loop order: 0 maps to diffusion timestep 49 (highest noise), and 49 maps to timestep 0 (terminal). Tested indices 8, 24, and 41 therefore correspond to actual diffusion timesteps 41, 25, and 8.

## G1: local parity results

The three supplied CPU probes ran unchanged. A separate verifier measured the JVP/VJP adjoint identity and the full normal-equation residual without changing the prescribed seven-vector Krylov method.

### Decoder, sampler, and masks

Across 48 examples (4 prompts × 2 checkpoints × 2 seeds × 3 reverse indices):

- Fresh conditional clean prediction: maximum absolute error `0.00266`, maximum RMS error `4.62e-5` latent units.
- Fresh unconditional clean prediction: maximum absolute error `9.06e-6`, maximum RMS error `6.06e-7`.
- Fresh CFG 2.75 clean prediction: maximum absolute error `0.00730`, maximum RMS error `1.27e-4`.
- Reconstructed conditional and guided posterior means: maximum absolute errors `1.61e-4` and `4.42e-4` respectively.
- Decoder/world-joint replay maximum absolute error: `4.77e-7 m`, below the source README's `1.342e-6 m` result.
- MAR=1 selected-token masks equal valid-token masks for every example. Per-motion selected-token counts match the saved token groups.

### JVP/VJP and Krylov approximation

- Centered finite-difference JVP relative error: median `0.0117`, maximum `0.0547`; the supplied original reports median `0.00695`, maximum `0.0530`. The maximum is close, while the median differs modestly under this replay environment.
- Random-vector JVP/VJP adjoint identity relative error: median `3.57e-6`, maximum `9.32e-4`. Across the seven Krylov basis products, the per-case maximum has median `7.94e-7` and maximum `4.07e-6`.
- The projected Galerkin residual for relative strength 1 has median `1.76e-4` and maximum `1.08e-3` of the native-direction norm.
- The full-space normal-equation residual at relative strength 1 is much larger: median `1.36`, maximum `5.84` of the native-direction norm. Thus the prescribed seven-dimensional result reproduces as a Krylov approximation, not as a converged solution of the full ridge system. Relative strengths 0.1 and 10 show the same pattern; full-space residuals rise as regularization strength increases.
- Equal-norm GN directions have norm ratio 1 by construction. Mean cosine with native CFG is `0.99941`, `0.99933`, and `0.99952` at reverse indices 8, 24, and 41.

### Local physical response

The sticking metric is the supplied posterior-weighted horizontal support displacement in mm per coordinate. Results are averages over 16 repeated rows per stage and only four source motions.

| Reverse index | Conditional | Native CFG 2.75 | Equal-norm first-order | Equal-norm GN, strength 1 | Native degradation removed: first-order / GN |
|---:|---:|---:|---:|---:|---:|
| 8 | 1.683 mm | 10.376 mm | 9.876 mm | 3.735 mm | 5.8% / 76.4% |
| 24 | 1.809 mm | 9.659 mm | 9.410 mm | 2.989 mm | 3.2% / 85.0% |
| 41 | 4.364 mm | 5.581 mm | 5.480 mm | 4.467 mm | 8.3% / 91.5% |

The GN equal-norm means differ from the uploaded archived rows by at most `0.00084 mm` for sticking, `0.00010 mm` for near-ground displacement, and `0.00053 mm` for root-relative response. These are strong numerical replays of the archived local outputs.

Root-relative response cancellation also changes locally. The weighted cosine between root and relative-support response is −0.276/−0.115/−0.256 for native CFG and −0.891/−0.902/−0.773 for equal-norm GN at indices 8/24/41. This is a local decoded-estimate result, not evidence that final root-foot coordination improves.

### Runtime and memory

- Fresh direct sampler replay of 12 captured states per checkpoint, including checkpoint load and text encoding: 13.14 s for B and 9.28 s for C on RTX A6000 GPU 2; peak allocated memory was about 1.48 GiB.
- CPU operator verification across all local examples and strengths: 36.63 s wall time and 0.64 GiB peak RSS with four Torch threads. This includes the additional operator-residual checks and is not a native-generation overhead ratio.
- End-to-end extra runtime and memory during the future G2 sampler remain to be measured. The local estimate alone does not establish practical sampling cost.

## G2: paired single-transition results

The paired G2 protocol uses B/C 101k EMA checkpoints, seeds 712046/712047, MAR=1, DDPM=50, CFG=2.75, temperature 1, and interventions at reverse indices 8/24/41. The six comparisons are native CFG, no added perturbation at the selected transition, native direction scaled to the unnormalized GN norm, equal-norm first-order projection, equal-norm GN, and unnormalized GN. Each branch replays the common initial noise and all later stochastic draws; callbacks assert the target state and conditional/unconditional predictions equal those cached during baseline preparation.

The actual direct-z0 posterior-mean displacement was recomputed as `a_t * delta`, using the saved `posterior_mean_coef1` and actual intervention direction, then summed by selected token. Coefficients are 0.0605820, 0.0824645, and 0.2041162 at reverse indices 8, 24, and 41. Across both checkpoints and seeds, achieved posterior-mean budgets relative to native CFG were:

| Reverse index | Native-reduced GN norm | First-order equal norm | GN equal norm | Unnormalized GN |
|---:|---:|---:|---:|---:|
| 8 | 0.952–0.962 | 1.0000 | 0.9999–1.0000 | 0.952–0.962 |
| 24 | 0.954–0.958 | 1.0000 | 1.0002–1.0004 | 0.955–0.958 |
| 41 | 0.966–0.978 | 1.0000 | 1.0000–1.0008 | 0.966–0.979 |

No-additional interventions achieved zero local budget. Per-motion budgets, selected-token counts, coefficients, and ratios are in `g2_guidance_budget_per_motion.csv.gz`. These are single-transition budgets, not final propagated displacements or cross-stage matched budgets.

The paired evaluation covers the fixed 64-motion panel (61 source clusters), two seeds per motion, and two B/C EMA checkpoints. There are 30 intervention cells per checkpoint (five interventions × three stages × two seeds), plus two native preparations per checkpoint: 64 G2 cells total. Four matched CFG=1 references were evaluated separately. Every comparison shares the seed and baseline trajectory; source-cluster bootstrap resampling retains seed pairing. The historical run directories are named `arm_B_96500` and `arm_C_96500`, while their manifests identify EMA weights at 101000 updates. These are the CFG investigation checkpoints, not Stage 6 arms.

For the primary equal-norm GN vs native comparison, terminal B6 contact-speed changes (cm/s; negative is favorable) and source-cluster 95% bootstrap intervals were:

| Checkpoint | Reverse index 8 | Reverse index 24 | Reverse index 41 |
|---|---:|---:|---:|
| B | −0.0201 [−0.0680, 0.0166] | −0.00062 [−0.00518, 0.00351] | +0.00412 [−0.00015, 0.00925] |
| C | +0.00587 [−0.0120, 0.0305] | +0.00180 [−0.00508, 0.00787] | +0.00395 [−0.00256, 0.0120] |

There is no consistent terminal physical gain. The lone favorable point estimate at B/reverse 8 has a confidence interval crossing zero and is not reproduced by C. Reverse 41 trends toward worse B6 speed for both checkpoints. Equal-norm first-order projection and norm-reduced native controls also produce small stage-dependent changes, so the result does not establish an advantage beyond attenuation or simple projection. The no-additional intervention has variable effects and is not a substitute for the direction-matched control. Detailed paired physical and semantic differences for all six arms are retained per motion in `g2_terminal_per_motion.csv.gz` and `paired_summary.json`.

Low-frequency drift and high-frequency jitter effects for the same primary comparison are also small and inconsistent (cm/s and cm, respectively):

| Checkpoint | Reverse index | Low-frequency drift change [95% CI] | High-frequency jitter change [95% CI] |
|---|---:|---:|---:|
| B | 8 | +0.0123 [−0.0560, 0.0858] | −0.00093 [−0.00377, 0.00174] |
| B | 24 | +0.0875 [−0.0478, 0.2822] | −0.00098 [−0.00465, 0.00291] |
| B | 41 | +0.0528 [−0.0827, 0.2370] | −0.00158 [−0.00610, 0.00172] |
| C | 8 | +0.0517 [−0.0417, 0.1687] | +0.00028 [−0.00262, 0.00291] |
| C | 24 | −0.0130 [−0.1155, 0.0986] | +0.00144 [−0.00132, 0.00440] |
| C | 41 | −0.0010 [−0.0398, 0.0446] | −0.00050 [−0.00233, 0.00162] |

Direct paired GN-equal versus reduced-native and first-order controls likewise show no consistent improvement in these metrics; a few isolated per-stage intervals exclude zero, with no multiple-comparison correction. The entire contrast table is preserved in `paired_summary.json`.

FID is descriptive only: for B, native CFG is 3.3621 and GN-equal stages are 3.3623/3.3623/3.3619; for C, native CFG is 3.3471 and GN-equal stages are 3.3485/3.3482/3.3469. Each estimate uses a 64-motion panel and two seeds. CLIP alignment, matching distance, and R-precision are included per motion; R-precision is coarse on this panel. No claim of semantic equivalence or population-level quality is made. The paired report also includes root travel, pose amplitude, contact coverage, episode drift, jitter, penetration, root-foot cancellation, and B6-independent geometry so that movement-amplitude reductions are not treated as coordination gains. The CFG=1 reference reduces B6 contact speed and low-frequency drift versus CFG=2.75 but also lowers CLIP alignment; it is a physical reference, not a direction- or budget-matched control.

## G3: propagation

All 60 intervention branches have complete 50-step traces. For equal-norm GN, conditional-reference frozen B6 support geometry and sticking weights show large immediate decoded changes, but only small terminal fixed-contact differences. The frozen support metric below is horizontal displacement in mm per frame (not a per-second speed); generated-motion B6 speed is evaluated separately in G2.

| Intervention reverse index | Immediate decoded-joint RMS, B / C | Terminal decoded-joint RMS, B / C | Latent sample norm retained at terminal, B / C | Frozen sticking-displacement change at target, B / C | Frozen change at terminal, B / C |
|---:|---:|---:|---:|---:|---:|
| 8 | 92.1 / 85.4 mm | 1.14 / 0.84 mm | 0.834 / 0.639 | −8.118 / −8.118 mm/frame | −0.020 / −0.014 mm/frame |
| 24 | 119.4 / 118.4 mm | 2.45 / 2.44 mm | 0.437 / 0.449 | −3.809 / −3.901 mm/frame | −0.0065 / −0.0061 mm/frame |
| 41 | 43.9 / 42.9 mm | 4.12 / 4.01 mm | 0.344 / 0.343 | −1.275 / −1.256 mm/frame | −0.021 / −0.022 mm/frame |

Decoded-joint response drops by about 90–99% between the target transition and terminal step. Some latent norm remains, but it produces little decoded support response. Latent sample, posterior-mean, predicted-clean, decoded-joint, and frozen-contact differences are recorded for every per-motion transition in `g3_propagation_per_motion.csv.gz`.

Thus the local physical correction mostly disappears during subsequent denoising. No repeated-application window or CFG/MAR sweep was run. This follows the requested gate: a repeated intervention was conditional on credible terminal gains, which were not observed.

## Runtime, memory, and limitations

- Sampling and local replay used NVIDIA RTX A6000 GPUs 0 and 2. Other GPU jobs were left undisturbed. No training or checkpoint updates occurred.
- G2 single-transition cells took a median 11.00 s (95th percentile 11.04 s); baseline preparation had a median 42.66 s because it computed local Jacobian directions at all three target stages. G3 traced cells took a median 11.06 s (95th percentile 11.27 s). These timings include generation and callback work; they are not a clean native-versus-modified speed ratio.
- G1 fresh sampler replay used about 1.48 GiB peak allocated GPU memory. A representative traced B/GN branch used 2.05 GiB peak allocated, with a 0.42 GiB incremental peak over already loaded models. This is one representative cell, not a memory distribution over all conditions.
- The full generated-motion arrays and step traces remain in the external `/disk4/jaehoon/MARDM/analysis/cfg_jacobian_guidance/` cache and are not committed. The committed compact archive contains the summaries and figures, not unrestricted generation dumps or multi-gigabyte checkpoints.

## Hypothesis assessment

- **Local direction disrupts sticking coordination:** supported at the decoded clean-estimate transition. At equal posterior-mean displacement budget, GN reduces the immediate fixed-contact sticking displacement by about 75–95% across the three stages and both checkpoints; first-order projection has much smaller local effects. This does not carry through to a reliable terminal improvement.
- **Total guidance amount explains final degradation:** unresolved. Equal-norm GN, first-order, and reduced-native controls have nearly identical achieved budgets within stage, but no consistent terminal advantage. The CFG=1 reference has lower B6 contact speed and drift alongside lower CLIP alignment, so it cannot isolate magnitude from semantics or motion changes.
- **Application stage changes terminal sensitivity:** unresolved. The one-step stage branches have different impulse responses, but terminal effects are small and inconsistent across B/C. This experiment does not equalize budgets across different stages because `a_t` varies by stage; per-motion one-step achieved budgets are reported instead.
- **Subsequent denoising erases local physical corrections:** supported for these interventions. Decoded joint response falls by roughly 90–99% by the terminal transition, and frozen-contact sticking displacement returns close to native even though some latent norm difference remains.
- **Root–foot cancellation is the terminal failure mode:** weakened. Cancellation improves in the local decoded response, but terminal cancellation differences do not show a stable gain.

The result does not identify a single primary cause of CFG-induced slipping in the final motion. It shows that a locally effective Jacobian-aware direction is insufficient when applied once inside the reverse chain. The smallest justified next test is a single-stage, matched-noise estimate of the **downstream chain sensitivity** from the reverse mean to terminal frozen-contact displacement, followed by one equal-budget counterfactual only if that estimate predicts a measurable terminal response. This would directly test the propagation failure without opening a schedule sweep or repeated-application study.

## Decision gate

1. **Local offline results reproduce:** Yes, within the tolerances and qualifications above. Decoder/world-space parity is within 4.77e-7 m; the prescribed seven-dimensional Krylov result reproduces the archived local response. Its full-space normal-equation residual is large, and the finite-difference JVP median differs modestly from the supplied result.
2. **Local correction propagates to final motions:** Mostly no. The fixed-contact correction decays substantially through later DDPM steps, and terminal effects are small.
3. **Improvement exceeds simple attenuation and first-order projection:** Not established. Equal-norm GN has no consistent terminal benefit over native CFG, while controls are small and stage-dependent.
4. **Repeated application improves physical metrics without quality loss:** Not evaluated because the prerequisite single-transition terminal gain failed.
5. **Runtime overhead is practically acceptable:** Single-step inference and memory use are manageable in this setup (about 11 s per 64-motion branch and 0.42 GiB incremental peak in one traced cell). Full-trajectory application overhead remains unmeasured because G4 stopped at the decision gate.

## Reproducibility files

- `experiments/from_scratch/scripts/verify_cfg_jacobian_g1_sampler.py`: fresh direct denoiser and posterior-mean replay at reconstructed saved states.
- `experiments/from_scratch/scripts/verify_cfg_jacobian_g1_operator.py`: supplied seven-dimensional operator with additional adjoint and Krylov-residual diagnostics; requires the mobile bundle via `PHYSMARD_CFG_G1_WORK`.
- `experiments/from_scratch/scripts/summarize_cfg_jacobian_g1.py`: compact parity and local-stage summary from the extracted mobile inputs and replay outputs.
- `experiments/from_scratch/scripts/run_cfg_jacobian_guidance.py`: paired G2 sampler and G3 propagation runner.
- G1 compact numerical results: `experiments/from_scratch/diagnostics/cfg_jacobian_guidance/G1_mobile_reproduction_summary.json`.
- G2/G3 reproducible runner and evaluation: `experiments/from_scratch/scripts/run_cfg_jacobian_guidance.py`, `experiments/from_scratch/scripts/evaluate_cfg_jacobian_g2.py`, and `experiments/from_scratch/scripts/summarize_cfg_jacobian_guidance.py`.
- Configuration/provenance: `experiments/from_scratch/diagnostics/cfg_jacobian_guidance/experiment_config.json`.
- Per-motion results: `g2_terminal_per_motion.csv.gz`, `g2_immediate_per_motion.csv.gz`, `g2_guidance_budget_per_motion.csv.gz`, and `g3_propagation_per_motion.csv.gz` under `experiments/from_scratch/diagnostics/cfg_jacobian_guidance/`.
- Paired statistics and figures: `paired_summary.json`, `terminal_physical_semantic_tradeoff.png`, `local_to_terminal_response.png`, and `propagation_response_by_stage.png` in the same directory.
- Compact numerical archive: `experiments/from_scratch/diagnostics/cfg_jacobian_guidance/cfg_jacobian_guidance_results.zip` contains the config, G1 summary, per-motion G2/G3 tables, paired statistics, and plots.
