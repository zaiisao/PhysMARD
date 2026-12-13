# PhysMARD: Jacobian-Aware CFG Causal Sampling Validation

## Status and decision gate

This branch contains an audit of the user-supplied Gauss–Newton archive and a reproducible reaggregation of its exported rows. The requested causal sampling validation did **not** proceed past G1 preflight. The archive is not a self-contained replay bundle: it omits the offline AE/B6 bundle, the actual 48 CFG direction examples, and the evaluation mean/std arrays loaded by its scripts. Those inputs are absent at the paths named by the scripts and README in the available projected-guidance checkout.

| Gate | Status | Finding |
|---|---|---|
| G1 local parity | **Unresolved; gate not passed** | Exported rows are internally analyzable, but no independent replay or normalization-array verification is possible without the omitted dependencies. |
| G2 terminal single-transition effects | **Not run** | G1 prerequisite failed. |
| G3 propagation | **Not run** | G2 prerequisite failed. |
| G4 repeated application | **Not run** | G4 is conditional on a credible G2 terminal gain. |
| Runtime overhead | **Unresolved** | The archive does not report GPU runtime or memory; no GPU inference was launched. |

No training, fine-tuning, checkpoint modification, or sampling was performed. GPUs 1 and 3 remain occupied by pre-existing VLLM processes; GPU 0 was idle at last elevated inspection. No process was interrupted.

## Inputs and provenance

- Branch: `research/cfg-jacobian-guidance`, based on causal reference `44d8b065528637d4952ebc35a5e8f33723a31e71`.
- Supplied archive: `experiments/from_scratch/diagnostics/cfg_jacobian_guidance/source_archive/`.
- It contains the 7-dimensional Krylov probe and coverage scripts, 48 local result rows, coverage sensitivity rows, aggregate summary, logs, and README.
- The probe imports `offline_bundle/load_bundle.py`, the frozen AE and B6 checkpoint, `recorded_reference_supplement/probe_eval_mean.npy` and `probe_eval_std.npy`, and `cfg_direction_supplement/data/cfg_direction_examples.npz`. None is in the supplied ZIP, and none was found at the adjacent paths referenced in the README/script.
- The README states 4 prompts × 2 checkpoints × 2 seeds × 3 reverse indices (8, 24, 41), MAR=1, fixed conditional-prediction contact weights, and local decoded clean estimates only. It reports a centered finite-difference JVP median relative discrepancy of 0.00695 and maximum 0.0530, while also noting substantial full-step nonlinearization error. These are supplied claims, not independently reproduced results.
- The README describes evaluation normalization as carried over from a previous replay, but the actual arrays and their hashes are absent. Therefore the requested normalization provenance audit cannot be completed from this archive.

## Reanalysis of supplied local results

`experiments/from_scratch/scripts/summarize_cfg_jacobian_archive.py` reaggregates the 48 archived rows, retaining all repeated observations within each source motion during bootstrap resampling. The resulting `archive_reanalysis.json` reports native-relative paired differences by reverse index. The descriptive sticking-metric contrasts (mm, 4 source-motion clusters per stage) are:

| Reverse index | Equal-norm first-order projection | Equal-norm GN, relative strength 1 | Unnormalized GN scaled along native direction to GN norm |
|---:|---:|---:|---:|
| 8 | −0.50 [−1.37, 0.04] | −6.64 [−9.90, −3.63] | −0.25 [−0.49, −0.11] |
| 24 | −0.25 [−0.55, 0.05] | −6.67 [−9.23, −4.11] | −0.09 [−0.12, −0.05] |
| 41 | −0.10 [−0.30, 0.00] | −1.11 [−2.24, −0.50] | −0.03 [−0.05, −0.03] |

Values are mean differences against native CFG with source-motion-cluster bootstrap 95% intervals. There are only four independent source motions; intervals are descriptive and highly coarse. The available rows also repeat those prompts across two arms/checkpoints and two seeds. They must not be read as 48 independent examples or as evidence of final-motion benefit.

The supplied result rows report near-native directions for the equal-norm GN solution (cosine values generally close to one), alongside large local sticking changes. The first-order control makes much smaller changes. This direction-sensitive local signal is interesting, but the archive README warns that the equal-norm rescaled Krylov solution is not the unconstrained ridge minimizer and that nonlinear decode discrepancies can be large. Local decoded clean predictions do not validate what happens after the DDPM transition, subsequent denoising, or MAR remasking.

The broad near-ground and mixed-contact experiments in `cfg_gn_coverage.json` are retained as sensitivity analyses only. Per the supplied README, near-ground weighting can include sliding edges and is not equivalent to a sticking-specific no-slip objective.

## Why sampling was stopped

G1 explicitly requires reproducing the offline implementation and verifying exact decoder normalization, valid-token masking, conditional/unconditional reconstruction, JVP/VJP consistency, linear-system residual, and norm/cancellation metrics before any sampling. Starting G2 without the original latent directions, contact/decoder bundle, and normalization arrays would substitute unverified assets and violate the predeclared gate. Accordingly no terminal-motion claim, semantic comparison, propagation result, or repeated-guidance conclusion is made here.

To resume, provide the omitted `offline_bundle/`, `recorded_reference_supplement/`, and adjacent `cfg_direction_supplement/data/cfg_direction_examples.npz` (or a self-contained archive containing those exact inputs and provenance). Then rerun G1 before considering any G2 branch. If G1 fails its stated numerical parity checks, diagnose that discrepancy and stop without tuning toward favorable results.

## Files

- `experiments/from_scratch/diagnostics/cfg_jacobian_guidance/source_archive/`: supplied archive, unchanged.
- `experiments/from_scratch/diagnostics/cfg_jacobian_guidance/archive_reanalysis.json`: source-cluster paired reaggregation.
- `experiments/from_scratch/scripts/summarize_cfg_jacobian_archive.py`: reaggregation script.
