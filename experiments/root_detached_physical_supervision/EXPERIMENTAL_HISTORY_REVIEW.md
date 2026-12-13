# Experimental-history review

This review separates existing saved evidence from the hypotheses motivating
the new root-detached arm. No prior diagnostic was rerun to recreate an already
reported result.

## Directly reviewed artifacts

| Source | Existing finding used here | Scope limit |
|---|---|---|
| `research/endpoint-physical-reconstruction` (`84b8f1b`) — `MAR_FREE_PHYSICAL_SUPERVISION_REPORT.md`, `phase9_sustained_sticking_report.md`, `models/endpoint_reconstruction.py`, and `optimization_preflight/calibrated_variances.json` | The fixed-reference B6 implementation samples geometry and a coherent state/support path, splits episodes on release/slide/landmark/level changes, and uses a sequence-summed Gaussian displacement NLL. The pooled variance fit is `7.743428307878377e-7 m²/frame²` from 1,024 motions / 11,342 episodes. Existing endpoint studies show local contact objectives can improve more than independent physical metrics and may trade against pose/dynamics. | Those training and optimization reports primarily use direct-z0 models; they do not establish an appropriate weight for the original epsilon-prediction model. |
| `research/physical-gradient-coordination` (`2bf76a9`) — `PHYSICAL_GRADIENT_COORDINATION_REPORT.md` and saved `gradient_rows_{B,C}.json` | The 101k EMA probe found that fixed-path t=0 B6 gradients are smaller than data gradients (per-motion ratios about 0.61–0.89 in the report), while candidate physical gradients grow to roughly 51–60× the Monte Carlo-weighted VLB at t=24, 308–471× at t=40, and 6,254–10,044× at t=49. World-space velocity gradients emphasize root rotation over local-joint features. All-mask t=0→t=24 raised world-foot displacement energy about 11× as negative root/foot cancellation weakened. | These are direct-z0, fixed-checkpoint gradient probes, not an epsilon-model training result. High-noise ratios are not used as a training scale. |
| `research/probabilistic-trajectory-likelihood` (`be9b737`) and `research/stage6b-optimizer-diagnostics` (`3982d60`) — `stage6b_optimizer_diagnostics/E2_STAGE6B_OPTIMIZER_AUDIT.md` | E2 reconstructed the first 16 updates closely and found that full AdamW steps could worsen held-out trajectory/position response while attenuated steps improved it. The inherited moments materially altered the update but were not established as the cause. Separate velocity and acceleration likelihood gradients were aligned and did not justify multiplying their marginal likelihoods. | E2 used a direct-z0 101k Stage 6 checkpoint, not the original vanilla MARDM weights. This experiment uses a fresh fine-tuning optimizer and does not claim E2's optimizer state transfers. |
| `research/contact-independent-temporal-training` (`eb59855`) — `E3_TEMPORAL_TRAINING_REPORT.md`, `reconstruction_final_all_milestones.json`, and `native256_final_paired_results.json.gz` | After +10k, velocity supervision improved held-out velocity and acceleration reconstruction, while acceleration supervision improved held-out root-relative acceleration. The native-generation gains were modest; neither arm surpassed original pretrained MARDM on several evaluated physical metrics. | E3 was a direct-z0 continuation and has unresolved complete initializer B6 ancestry; its arms are descriptive references, not matched controls for this study. |
| `research/acmdm-foundation-evaluation` (`ed1a9a2`) — `ACMDM_FOUNDATION_EVALUATION_REPORT.md` | ACMDM's absolute-coordinate flow model did not by itself establish better temporal derivative reconstruction or eliminate retrospective root/limb error cancellation. | Different architecture, AE, and flow objective; this is not a matched representation ablation and is not a control for this arm. |

## User-provided motivation not independently re-established

The prompt cites a recent coordinate-level Arm E result in which detaching
root translation and heading reproduced local correction behavior. I did not
find a raw Arm E manifest or numerical result under the named branches during
this pass. The saved `analysis/geometry_marginalized/diagnostics/floating_contact_case`
report is a separate coordinate-level incentive test; it is not an Arm E
replication and is not substituted for one. This motivation is therefore
treated as user-supplied evidence until its raw artifact can be linked.

## Design consequence

The new arm keeps original pretrained MARDM's native epsilon objective,
architecture, RIC representation, frozen AE, and native sampler. It adds only
the fixed-reference endpoint B6 sticking-displacement NLL. Root feature
detachment is applied at the decoded-feature-to-world-joint boundary, so the
loss has exactly the unrestricted forward value but no direct derivative with
respect to RIC root yaw, horizontal translation increments, or root height.
Shared network parameters remain trainable; their updates can still shift
root predictions, which is measured in the reversible preflight and must be
checked in generation.
