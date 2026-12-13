# Experimental history reconciliation

## Executive summary

The original Arm E coordinate-level correction implementation and its raw outputs were not located in the checked-out branches, local workspaces, or the recovery-closeout archive search. RD's own report already stated the raw Arm E artifacts were unavailable; Stage 6's decision gate marked Arm E deferred/not trained. We therefore cannot claim an exact Arm E reproduction until its objective, contact weighting, normalization, coordinate subset, solver, and correction magnitude are recovered. Any new 25%-velocity reduction implementation in this branch will be labeled an **Arm-E-style reconstruction**, with its algorithm fully specified.

## Evidence inventory

| Work | Located artifact | Evidence and boundary |
|---|---|---|
| Phase 9 latent correction/anchoring | `physical_gradient_workspace/experiments/from_scratch/diagnostics/phase9_pilot/` and `phase9_anchoring/` | Saved outputs show optimized contact metrics can improve more than independent physical metrics and involve pose/dynamics tradeoffs. Not an Arm E coordinate correction. |
| Phase 10C temporal IK flattening | `physical_gradient_workspace/experiments/from_scratch/diagnostics/phase10c_ik_flattening/phase10c_report.md`, `phase10c_summary.json`, `phase10c_per_motion.json`, animations; implementation at `/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/models/flatten_ik.py` | Direct joint-space vertical IK can preserve about 96% of contact-height reduction after frozen AE round trip in its panel, but has maximum bone-length distortion around 15.8 mm. It solves floor-height constraints, not foot-velocity correction. Its joints-to-HML67 helper is reusable. |
| MAR-free physical supervision | `physical_gradient_workspace/experiments/from_scratch/diagnostics/mar_free_physical_supervision/` | Includes latent optimization tradeoffs and context/trajectory probes. It shows an optimized residual does not guarantee comparable independent-physics gains. Not an exact Arm E algorithm. |
| Noise-dependent physical gradients / temporal coordination | `physical_gradient_workspace/experiments/from_scratch/diagnostics/physical_gradient_coordination/PHYSICAL_GRADIENT_COORDINATION_REPORT.md`, `gradient_rows_B.json`, `gradient_rows_C.json`, `root_foot_coordination.json` | Saved decomposition shows root–relative-foot cancellation degrades from clean endpoint to noisy predictions. These are decoded error/gradient probes, not training interventions. |
| Stage 5/6 trajectory likelihood | `acmdm_foundation_workspace/experiments/from_scratch/diagnostics/probabilistic_trajectory_likelihood/STAGE5_DECISION_GATE.md`, `STAGE6_PILOT_REPORT.md` | Stage 6 arm outcomes are not matched Arm E controls; Arm E is recorded as deferred. |
| E2 optimizer audit | `acmdm_foundation_workspace/experiments/from_scratch/diagnostics/stage6b_optimizer_diagnostics/` | Actual AdamW responses and gradient conditioning show raw gradient size does not predict response alone. Separate checkpoint ancestry and objective. |
| E3 temporal reconstruction training | `research/contact-independent-temporal-training/E3_TEMPORAL_TRAINING_REPORT.md` and compact results | Velocity and acceleration reconstruction provide limited/mixed generation effects; no physical-contact likelihood and no Arm E isolation. |
| ACMDM foundation study | `acmdm_foundation_workspace/research/acmdm_foundation_evaluation/` | Absolute-coordinate representation comparison is confounded by architecture, AE, and generative objective; no Arm E implementation. |
| Contact locality decoder diagnosis | `/home/sogang/jaehoon/MARDM/PHYSMARD_CONTACT_LOCALITY_DECODER_DIAGNOSIS.md` | Saved counterfactual responses show common/root motion and temporally diffuse decoder sensitivity; not a coordinate Arm E correction. |
| Root-detached (RD) training | `experiments/root_detached_physical_supervision/ROOT_DETACHED_SUPERVISION_REPORT.md`, `results/final_10000/` | Native epsilon objective plus t=0 B6 likelihood with four RIC root features detached only in the physical graph. Final generation did not resolve physical gains. |
| Original Arm E | No implementation, configuration, raw tensors, or numerical rows located | Exact correction cannot be reproduced from present local evidence. The prior RD write-up attributes Arm E's claimed result to supplied historical information only. |

## Reproduced RD reconstruction-error decomposition

We independently recomputed the identity from the committed per-motion scalar RMSE files using per-motion squared RMSE before aggregation:

`E_root = RMSE_root²`, `E_rel = RMSE_root-relative-foot²`, `E_world = RMSE_world-foot²`, and `2 E[e_root · e_rel] = E_world − E_root − E_rel`.

At t=0, partial mask, EMA, update zero → +10k (mm²): root `561.1 → 529.7`, root-relative foot `230.4 → 250.0`, cross term `−437.9 → −481.9`, world foot `353.6 → 297.7`. The relative-foot RMSE worsened in 249/256 motions (raw: 252/256).

At t=0, all mask, EMA, update zero → +10k (mm²): root `859.8 → 851.2`, root-relative foot `215.7 → 251.4`, cross term `−366.5 → −451.9`, world foot `709.1 → 650.7`. Relative-foot RMSE worsened in 248/256 motions (raw: 251/256).

At t=24 partial mask, global root and world-foot error energies both decrease; t=24 all-mask has very large absolute errors and small net cross term. This context/noise dependence rules out describing the entire RD result as a single cancellation mechanism.

The CSVs contain scalar RMSEs only. They cannot recover vector-valued velocity residuals, heading residuals, or the heading/local-foot cross term. Their root and world-foot velocity RMSEs do not identify root-relative velocity error. A matched forward pass that saves decoded vectors is required before making the requested velocity decomposition. The reproduced script and all four-condition comparisons are in `reanalyze_rd_errors.py` and `results/rd_error_energy_reanalysis.json`.

## Causal interpretation guardrails

1. Position-error energy cancellation is an algebraic reconstruction decomposition, not physical velocity coordination.
2. RD vs update zero is not a matched training-control contrast: update zero is the pretrained EMA, RD changes the model for 10k updates, and no equally updated vanilla-only arm exists.
3. Root-gradient detachment blocks the direct decoded RIC feature path. Shared denoiser/AE input effects can still alter later root predictions.
4. AE round-trip preservation of a coordinate correction is distinct from representability in latent space, learnability by a denoiser parameter update, and survival through subsequent MAR/DDPM sampling.
5. The exact Arm E target is an artifact gap. New work must not present a chosen reconstruction as an exact reproduction.
