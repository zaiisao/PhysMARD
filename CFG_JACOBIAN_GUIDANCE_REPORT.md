# PhysMARD: Jacobian-Aware CFG Causal Sampling Validation

## Current decision gate

| Phase | Status | Result |
|---|---|---|
| G1 local implementation parity | **Pass** | Mobile archive inputs verified, all 48 local examples replayed, omitted sampler tensors reconstructed, and fresh B/C denoiser predictions checked at the captured states. |
| G2 paired single-transition terminal comparison | **Complete** | 60 intervention cells across two historical EMA checkpoints, three stages, and two paired seeds; no consistent terminal gain for equal-norm GN. |
| G3 propagation | **Complete** | All 60 branches traced through 50 reverse steps; the immediate correction largely decays before the terminal motion. |
| G4 repeated application | **Stopped at decision gate** | The primary single-transition result did not establish a credible terminal improvement. |

No training, fine-tuning, or checkpoint modification has occurred. The G1 direct denoiser replay used idle GPU 2. Existing VLLM processes on GPUs 1 and 3 were left undisturbed.

## Inputs and provenance

- Branch `research/cfg-jacobian-guidance`, based on `44d8b065528637d4952ebc35a5e8f33723a31e71`.
- The user-provided `physmard_cfg_gauss_newton_results.zip` was extracted under `/tmp/cfg_gn_work`; archived source and numerical results were replayed. The archive and weights are not included in Git.
- AE checkpoint SHA-256 verified as `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`.
- The mobile bundle's `probe_eval_mean.npy` and `probe_eval_std.npy` were used for the local physical objective. This follows `ACTUAL_CFG_README.md`; the initial training-normalization run was discarded by the source work.
- Missing sampler tensors were reconstructed using the historical matched-state NPZs, B/C EMA checkpoints, original panel, and the supplied extraction script. All CFG=1/local paired `x_t` tensors matched bitwise (`max_abs=0`). Reconstructed conditional, unconditional, guided clean latents, and posterior coefficients matched the mobile retained arrays exactly.
- The current noisy states and means are from saved matched server states. Fresh denoiser forward passes were then evaluated at those exact states and compared with the reconstructed predictions and means. This is state-level model replay, not a new generation run.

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

The direct-z0 posterior-mean coefficient `a_t` was 0.0605820, 0.0824645, and 0.2041162 at reverse indices 8, 24, and 41 (diffusion timesteps 41, 25, and 8). Per-motion native and intervention posterior-mean guidance budgets, their ratios, and coefficients are included in `g2_guidance_budget_per_motion.csv.gz` and `paired_summary.json`; equal-norm clean-latent directions have approximately native posterior-mean budgets by construction, while reduced and unnormalized controls have smaller budgets.

The paired evaluation covers the fixed 64-motion panel (61 source clusters), two seeds per motion, two B/C EMA checkpoints, and the 18 intervention cells for each checkpoint. Every comparison shares the same seed and baseline trajectory; source-cluster bootstrap resampling retains the seed pairing. The historical run directories are named `arm_B_96500` and `arm_C_96500`, while their manifests identify EMA weights at 101000 updates. SHA-256 values and run settings are recorded in the numerical archive and external run manifest. These are the historical B/C arms from the CFG investigations, not Stage 6 arms.

For the primary equal-norm GN vs native comparison, terminal B6 contact-speed changes (cm/s; negative is favorable) and source-cluster 95% bootstrap intervals were:

| Checkpoint | Reverse index 8 | Reverse index 24 | Reverse index 41 |
|---|---:|---:|---:|
| B | −0.0201 [−0.0680, 0.0166] | −0.00062 [−0.00518, 0.00351] | +0.00412 [−0.00015, 0.00925] |
| C | +0.00587 [−0.0120, 0.0305] | +0.00180 [−0.00508, 0.00787] | +0.00395 [−0.00256, 0.0120] |

There is no consistent terminal physical gain. The lone favorable point estimate at B/reverse 8 has a confidence interval crossing zero and is not reproduced by C. Reverse 41 trends toward worse B6 speed for both checkpoints. Equal-norm first-order projection and norm-reduced native controls also produce small stage-dependent changes, so the result does not establish an advantage beyond attenuation or simple projection. The no-additional intervention has variable effects and is not a substitute for the direction-matched control. Detailed paired physical and semantic differences for all six arms are retained per motion in `g2_terminal_per_motion.csv.gz` and `paired_summary.json`.

FID is descriptive only: it was computed from a 64-motion development panel with two seeds. CLIP alignment, matching distance, and R-precision are included per motion; R-precision is coarse on this small panel. No claim of semantic equivalence or population-level quality is made. The paired report also includes root travel, pose amplitude, contact coverage, episode drift, jitter, penetration, root-foot cancellation, and B6-independent geometry so that movement-amplitude reductions are not treated as coordination gains.

## G3: propagation

All 60 intervention branches have complete 50-step traces. For equal-norm GN, conditional-reference frozen B6 support geometry and sticking weights show large immediate decoded changes, but only small terminal fixed-contact differences. For instance, at reverse index 8 the mean fixed sticking-speed difference is about −8.12 mm at the intervention step, versus about −0.02 mm at reverse index 49 for B and −0.014 mm for C. At reverse index 24 the corresponding terminal changes are about −0.006 mm for both checkpoints; at reverse index 41 they are about −0.021 mm (B) and −0.022 mm (C). These fixed-contact trajectory measurements are distinct from generated-motion B6 predictions in G2. Latent sample, posterior-mean, predicted-clean, and decoded-joint deviations are recorded at every downstream step in `g3_propagation_per_motion.csv.gz`.

Thus the local physical correction mostly disappears during subsequent denoising. No repeated-application window or CFG/MAR sweep was run. This follows the requested gate: a repeated intervention was conditional on credible terminal gains, which were not observed.

## Runtime, memory, and limitations

- Sampling and local replay used GPU 2, an NVIDIA RTX A6000. Other GPU jobs were left undisturbed. No training or checkpoint updates occurred.
- The intervention runner recorded 10.90–11.01 s per intervention cell (median 11.01 s), with a 42.74 s maximum for baseline preparation. Intervention timing includes the full generation and per-step propagation instrumentation; there is no clean native-vs-modified timing ablation.
- G1 fresh sampler replay used about 1.48 GiB peak allocated GPU memory. Peak GPU memory was not instrumented for G2/G3, so their memory overhead cannot be reported reliably.
- The full generated-motion arrays and step traces remain in the external `/disk4/jaehoon/MARDM/analysis/cfg_jacobian_guidance/` cache and are not committed. The committed compact archive contains the summaries and figures, not unrestricted generation dumps or multi-gigabyte checkpoints.

## Decision gate

1. **Local offline results reproduce:** Yes, within the tolerances and qualifications above. Decoder/world-space parity is within 4.77e-7 m; the prescribed seven-dimensional Krylov result reproduces the archived local response. Its full-space normal-equation residual is large, and the finite-difference JVP median differs modestly from the supplied result.
2. **Local correction propagates to final motions:** Mostly no. The fixed-contact correction decays substantially through later DDPM steps, and terminal effects are small.
3. **Improvement exceeds simple attenuation and first-order projection:** Not established. Equal-norm GN has no consistent terminal benefit over native CFG, while controls are small and stage-dependent.
4. **Repeated application improves physical metrics without quality loss:** Not evaluated because the prerequisite single-transition terminal gain failed.
5. **Runtime overhead is practically acceptable:** Undetermined. Wall time is recorded, but a paired native timing and G2 peak-memory measurement are unavailable.

## Reproducibility files

- `experiments/from_scratch/scripts/verify_cfg_jacobian_g1_sampler.py`: fresh direct denoiser and posterior-mean replay at reconstructed saved states.
- `experiments/from_scratch/scripts/verify_cfg_jacobian_g1_operator.py`: supplied seven-dimensional operator with additional adjoint and Krylov-residual diagnostics; requires the mobile bundle via `PHYSMARD_CFG_G1_WORK`.
- `experiments/from_scratch/scripts/summarize_cfg_jacobian_g1.py`: compact parity and local-stage summary from the extracted mobile inputs and replay outputs.
- `experiments/from_scratch/scripts/run_cfg_jacobian_guidance.py`: paired G2 sampler driver; detailed per-motion results will be written outside the Git worktree.
- G1 compact numerical results: `experiments/from_scratch/diagnostics/cfg_jacobian_guidance/G1_mobile_reproduction_summary.json`.
- G2/G3 reproducible runner and evaluation: `experiments/from_scratch/scripts/run_cfg_jacobian_guidance.py`, `experiments/from_scratch/scripts/evaluate_cfg_jacobian_g2.py`, and `experiments/from_scratch/scripts/summarize_cfg_jacobian_guidance.py`.
- Compact numerical archive: `experiments/from_scratch/diagnostics/cfg_jacobian_guidance/cfg_jacobian_guidance_results.zip` (per-motion paired G2 results, immediate fixed-contact response, per-step G3 trace, G1 summary, and figures).
