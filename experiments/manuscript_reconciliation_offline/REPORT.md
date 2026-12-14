# PhysMARD final offline reconciliation preflight

## Scope and decision

This package executes a bounded inference/autograd reconciliation only. It does not train, fine-tune, perform optimizer or reversible parameter steps, change checkpoints, alter the AE/B6/posterior, access the test partition, or tune on held-out results. Saved diagnostics were reused first. The only new model computations were the explicitly scoped E1 native-epsilon latent-gradient probe, decoding the saved E2 completion latents, E3 replay of stored substitutions and encoder-collision check, and E4 conditional sampler gradient screen.

**Decision:** stop before proposing a new training package. The evidence supports timestep-dependent physical-gradient scale risk (E1), finite-completion risk above point-estimate risk on the small E2 sample, and information loss from P3 contact-token pooling (E3). It does not establish an effective generator intervention: E1’s successful changes are per-example latent optimization; E2’s exact historical fixed path is unavailable; E3 outputs show little control response; E4’s Monte Carlo reference is noisy and differs from native MAR. These outcomes do not justify another loss, contact encoder, or sampler training change.

## Provenance and execution

- Worktree/branch: `research/manuscript-reconciliation-offline`, created from repository commit `924af828a17e199a5fed169ad368715fb4b6e8a2` in `manuscript_reconciliation_workspace`.
- The supplied CPU kernels were copied unchanged; SHA-256 `e95da7e7a453cb3824adf54cb75e350e6e8cdbfc62436fbd528246dcfca40bb3`. Their seven synthetic checks passed in the project Python environment. This only validates the analysis helpers, not any model result.
- Host sees four RTX A6000s. GPU 0 ran E2; GPU 2 ran E1/E3/E4. GPUs 1 and 3 had other jobs active and were left running. The bounded tasks completed without needing to stack more inference processes.
- E1 used official pretrained MARDM-DDPM-XL EMA, native epsilon prediction, frozen 67D AE and frozen B6: checkpoint hashes are in `manifest.json`. E1’s 16 validation items were stratified by action, deterministically shuffled (seed 20261215), then split 8/8 before measuring outcomes. One common noise tensor was shared across t=0/9/24 and partial/all-mask conditions. The selected reference was the decoded clean encoded recording; raw recording AE floor was not separately decomposed.
- E2/E4 used the historical direct-z0 Arm C EMA checkpoint, not the official epsilon checkpoint. E3 used actual P3-conditioned S2-A/S2-B checkpoints and P3 geometry/paths. These are distinct estimands and were not pooled.
- The handoff specifies `Phys_Informed_Variatioal_MDM.pdf` SHA-256 `f8dc13cf56303b85cc44968836aaa8408bfa51f1b9739ceb212f4dfb4ad6f79d`. That exact file was not located. A similarly named tracked paper exists at `private/Phys_Informed_MDM_contact_aware_MARDM.pdf`, SHA-256 `1052bf191ec4c6bf15a9674de9cf5e5293079907767041cb5020197b3352fc40`, which does not match. Therefore §§2–3, Eq. (11), §§12–16, and Eqs. (74), (101), (108)–(111) were not checked against the requested document.

All motions are HumanML3D 67D RIC, canonical Y-up, world recovery via repository `recover_from_ric`, meters, 20 FPS. Inverse normalization is applied once in each source pipeline. E1 uses its native training normalization; E3 arrays are denormalized physical features and use saved P3 geometry. E2/E4 horizontal velocities are in m/s and risk is m²/s². Valid transition masks exclude padding and are fixed within each case. Empty masks are not zero-filled.

## E1 — Does native latent reconstruction already correct decoded root/limb errors?

### Method

The native epsilon checkpoint was evaluated at zero-based indices 0, 9, and 24, using fixed q-noised inputs, 50% partial and all-mask contexts, and one common noise realization per motion. The predicted clean latent was computed with the repository’s native epsilon conversion. Native epsilon MSE, fixed-reference B6 sticking likelihood, decoded local reconstruction, and decoded world-position reconstruction gradients were compared in selected clean-latent coordinates. The B6 geometry/contact path was fixed per reference motion. One coefficient was calibrated on t=0 partial calibration examples to a nominal 5% physical/native gradient norm ratio; it was not tuned on held-out data. Nonlinear decoded changes were measured at latent trust radii 0.5% and 2.5%.

### Findings

The chosen `lambda=1.0353696e-5` produced 6.2% mean calibration ratio at the calibration condition. At higher noise, the same weighted physical gradient grew relative to the native gradient: calibration ratios 3.06 (t9 partial), 25.85 (t24 partial), and 70.13 (t24 all); held-out ratios 3.56, 28.60, and 99.31. Mean native/physical cosines stayed weakly positive, approximately 0.04–0.09. Thus the scale imbalance is the central result; weak positive cosine does not make a high-noise physical term safe.

At held-out t=0 all-mask, a 0.5% per-example B6 latent descent step changed fixed-path sticking speed by −0.0195 m/s (8 source-motion cluster bootstrap 95% CI [−0.0254, −0.0147]). At t=0 partial the corresponding speed change was −0.0114 m/s (CI [−0.0147, −0.0084]); its decoded world-position reconstruction change was near zero and its interval crossed zero. The gradient was recomputed from each held-out example, so neither result is cross-example learning. Larger latent corrections at nonzero noise also substantially alter decoded reconstruction. Full per-case objective/radius results are in `results/E1_per_case.csv`.

### Limits

The 5% target was a diagnostic reference, not an optimum. The E1 adapter did not independently reproduce the repository’s masked `training_losses()` reduction constants; the denominator comparison is therefore analytic rather than an end-to-end training-loss parity check. It did not run root-only/relative-only synthetic perturbations, a parameter-space VJP/JVP, or a full heading/local/world velocity error decomposition. The raw-recording AE error floor was not separately reported. No model parameters were updated. E1 is partial and does not support training.

## E2 — Cross-sample covariance and physical risk

### Historical result retained as-is

The existing `estimator_uncertainty.json` reports the historical fixed-state, eight-completion B6 velocity residuals for motion IDs 001637 and M009433 at t=24/40. Historical mean completion residuals (m² per transition, not m²/s²) were 0.000511, 0.001704, 0.000186, and 0.001253, respectively. Those values remain the exact published historical summaries; no values were substituted.

### Decoded-velocity extension and discrepancy

The saved `denoising_completion_samples.npz` contains eight float16 latent completions, the point clean latent, and noisy state for those four cases. They were cast to float32 and decoded with the frozen AE. A single B6 coherent path/geometry was re-inferred from the documented seed for each reference motion and held fixed across completions. Root velocity was finite-differenced from recovered root translation; relative support velocity was finite-differenced after subtracting horizontal root from the world-heading-aligned support point; world velocity was directly finite-differenced. `world = root + relative` was asserted by the supplied `covariance_risk` kernel.

The re-inferred valid transition counts were 194 for 001637 and 69 for M009433, while the historical summary says 300 and 99. The historical per-episode geometry and state path were not stored with the latent archive. Consequently this extension is **not** an exact historical-path replay and is kept separate from the historical scalar results. No population inference is made from two motions.

| Motion / t | Reconstructed valid transitions | Mean sample risk | Risk of mean world velocity | Centered twice cross covariance | Variance fraction | One-step point risk | Component-permuted risk |
|---|---:|---:|---:|---:|---:|---:|---:|
| 001637 / 24 | 194 | 0.19495 | 0.06941 | −0.01408 | 0.644 | 0.06532 | 0.20840 |
| 001637 / 40 | 194 | 0.65931 | 0.13801 | −0.02090 | 0.791 | 0.07969 | 0.66099 |
| M009433 / 24 | 69 | 0.07379 | 0.03189 | −0.01185 | 0.568 | 0.03840 | 0.08347 |
| M009433 / 40 | 69 | 0.64630 | 0.37979 | −0.02751 | 0.412 | 0.28518 | 0.68006 |

Risk and covariance are m²/s². Centered cross covariance is negative in all four reconstructed cases, so root/relative sample covariance is protective; nevertheless, summed component variances leave positive residual variance and mean sample risk exceeds risk of the mean velocity. Shuffling relative-velocity sample labels while preserving component marginals increases risk; synchronized whole-sample permutation is invariant. The component permutation is a statistical intervention and does not represent a physically valid skeleton. Risk of decoded mean latent and mean decoded features are separately included in the per-case table and velocity archive; neither replaces the exact mean-world-velocity identity. This analysis is descriptive because the historical mask does not reproduce.

## E3 — Does the conditioned generator use contact information?

### Method

The four saved representative validation cases and natural/flat-stick/flat-slide/toe-tip-stick/bilateral-airborne outputs for initializer, S2-A, and S2-B were reused from `/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3/`. We did not regenerate motions. Direct stick/slide measures use the intersection of saved intervention intervals with one frame removed at each boundary, the same left pad landmark, and identical temporal weights. Each output was cross-scored under each fixed saved contact path. The canonical 22-joint RIC world recovery and stored P3 geometry were used.

### Findings

The S2-B flat-slide minus flat-stick speed difference at the left pad was +0.000218 m/s (four-motion cluster-bootstrap 95% interval [+0.000142, +0.000314]); the corresponding height difference was +0.0000228 m ([+0.00000755, +0.00003796]). S2-A’s speed effect was −0.000023 m/s and its interval included zero. Airborne minus natural height averaged −0.00771 m ([−0.02316, +0.000026]); one case lowered the pad by 0.0309 m. These changes are tiny and not reliable evidence that the generator follows the specified contact plan. The complete output × scoring-plan matrix is in `results/E3_per_case.csv`; aligned joint/support positions and paths are in `results/E3_substitution_world.npz`.

The S2-B contact encoder uses a four-frame mean of state embeddings per latent token and side. With the actual S2-B EMA checkpoint (SHA-256 in `manifest.json`), a within-token frame permutation preserving each four-frame state histogram changed encoded contact tokens by at most 9.31e−10. With identical M006109 caption, geometry, noisy latent and all-mask context, predicted-clean differences were at most 4.17e−7 at t9 and 1.79e−7 at t24; decoded feature differences were at most 6.26e−4 and 3.10e−4. A histogram-changing control changed an encoded token by 0.00276, though the denoiser response remained small. This verifies information loss in the pooling map. It does not show that the pooling collision causes native slipping, nor that an order-sensitive encoder would improve motion.

## E4 — Does the manuscript-inspired sampler improve gradient fidelity?

### Method and checkpoint distinction

This is the historical direct-z0 Arm C EMA checkpoint, not the official native-epsilon checkpoint used in E1. Four validation motions were evaluated at t9/24 with one-step, the exact two-call PIDM helper (`reduced_steps=0`, two predictions), an 8-index strictly decreasing DDIM schedule, full eta=0 DDIM, and four full stochastic DDPM paths with independent innovations. The fixed B6 contact geometry/path was shared within each case. Gradients were calculated sequentially with respect to the noisy state, conditioning, and a documented final output projection weight subset. The latter was checked to remain unchanged. There was no optimizer step.

### Findings and limits

The four-path DDPM MC mean is a finite conditional reference, not a true population gradient and not the native MAR gradient. Its split-half cosine averaged 0.68 at t9 and 0.37 at t24 for the input gradient. Across eight cases, sample-variance share averaged 0.38 at t9 and 0.52 at t24; mean sample physical risk exceeded point risk in every case. Mean input-gradient cosine against this MC reference was 0.82 for the historical two-call estimate versus 0.79 for 8-call and 0.55 for full DDIM at t24; at t9 they were 0.82, 0.79, and 0.79. Longer estimates did not show a reliable fidelity improvement; they also had larger norm ratios at t24 (0.72 two-call, 1.47 8-call, 1.64 full DDIM).

The gradient-aligned directional derivative validated at selected scales with 0.7–3% relative error. A second random-plus-gradient direction remained unstable, with 84% to >1,500% relative error. No claim of full numerical sampler validation is made. The finite-ensemble reference and four-motion panel are insufficient to decide whether DDIM is a more faithful physical estimator. This experiment is conditional reverse completion; it does not establish fidelity to native MAR sampling. See `results/E4_results.json` and `results/E4_per_case.csv`.

## Statistical and implementation limits

- E1’s held-out CIs cluster by source motion (8 held-out motions); the panel is diagnostic, not population-scale.
- E2 uses two source motions and a reconstructed rather than exactly serialized historical B6 path. It is not pooled with historical values.
- E3’s four prompts are representative selected examples, not a generalization set. Its bootstrap intervals describe only those four motions.
- E4 uses four motions, two timesteps, and four stochastic completions; split-half agreement is weak at t24 and one directional derivative fails.
- Cross-checkpoint, cross-representation, and cross-objective results were never pooled. B6 and P3 remain separate estimands.
- No generated-motion or test-set evaluation was added; all source panels were validation/development artifacts.

## Next step

No training is recommended. The earliest useful next step is to recover or regenerate (only if separately authorized) the original serialized E2 B6 geometry/path alongside conditional completions, and to obtain a stable sampler-gradient reference before drawing conclusions about a manuscript estimator. E3 pooling is a concrete representational information loss but the current saved output response is near zero, so it is not sufficient evidence for changing the conditioner. E1 parameter-response and full root/relative decomposition are also still missing. Until those mechanisms are resolved, stop rather than translate these observations into another objective or architecture change.
