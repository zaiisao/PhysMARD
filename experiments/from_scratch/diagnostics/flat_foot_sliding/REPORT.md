# Flat-foot sliding mask audit

## Decision

**No matched training pilot was run.** The expanded S1 mask is measurably enriched in generated motions, but it selects nontrivial reference movement and adds modest supervision on the exact training fit subset. That fails the assignment’s false-positive/material-signal gate for a “prohibit sliding” constraint. The screen remains diagnostic; geometric grounding is not force or load verification.

## Setup

- Existing 256-motion stratified development panel; recorded reference, frozen AE reconstruction, saved A/B/C and P/Q generations. EMA is primary; raw generations were also included where present. 8 B6 foot-geometry posterior draws per motion; both feet analyzed.
- Contact geometry and support-level inference use the existing frozen B6 machinery. The three-point geometric event requires heel, PAD and toe tip within the same-plane tolerance at both ends of a valid transition; S1’s added residual is PAD velocity. Support planes are fixed within the inferred coherent level path. Canonical y=0 results are retained separately in machine-readable output.
- Tolerances: 5, 10, 20 and 40 mm. Reported 20 mm point estimates below use source-motion clustered bootstrap CIs (3,000 resamples; mirrored/subclip items collapsed to source clusters).
- Training calibration repeats Phase 9’s exact 1,024-source training fit selection (seed 3407), not the validation subset. The gradient comparison uses the matching Arm C 101k raw checkpoint, frozen AE/B6, and a matched 16-sequence batch with 8 endpoint + 8 intermediate timesteps. Executed on GPU 2, NVIDIA RTX A6000, in the MARDM Python environment.

## Evidence

| Source | B6 flat-slide probability given FLAT (95% CI) | Three-point grounding at 20 mm | S0 sticking transitions | S1 transitions | S2 all-contact transitions | S1 added share of unconstrained PAD displacement (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Recorded | 0.186 [0.158, 0.217] | 0.433 | 0.581 | 0.628 | 0.796 | 0.060 [0.042, 0.081] |
| AE_reconstruction | 0.195 [0.166, 0.226] | 0.430 | 0.564 | 0.616 | 0.797 | 0.072 [0.052, 0.095] |
| A_EMA | 0.725 [0.695, 0.753] | 0.382 | 0.119 | 0.372 | 0.704 | 0.184 [0.150, 0.219] |
| B_EMA | 0.715 [0.685, 0.746] | 0.347 | 0.118 | 0.343 | 0.692 | 0.162 [0.131, 0.194] |
| C_EMA | 0.703 [0.672, 0.733] | 0.350 | 0.124 | 0.349 | 0.691 | 0.163 [0.132, 0.195] |
| P_EMA | 0.697 [0.665, 0.730] | 0.337 | 0.132 | 0.341 | 0.694 | 0.155 [0.124, 0.186] |
| Q_EMA | 0.703 [0.670, 0.735] | 0.342 | 0.133 | 0.345 | 0.695 | 0.156 [0.124, 0.187] |

### Training subset and mask behavior

- S1 adds **13.2%** of transitions left unconstrained by S0 (95% CI 12.1%–14.3%); mean added count is **5.82 transitions per foot-motion**. It captures **7.5%** of otherwise unconstrained PAD path displacement (95% CI 6.6%–8.6%). This is not zero, but does not dominate the original S0 mask.
- At 20 mm, the 1,024-subset geometry probability of simultaneous three-point grounding is 50.5%; it falls to 2.8% at 5 mm and rises to 71.6% at 40 mm. Thus the number of mask additions depends materially on tolerance and geometry uncertainty.
- Added transitions in recorded panel motions have mean PAD speed 0.170 m/s; 13.1% exceed 0.25 m/s and 9.5% exceed 0.40 m/s. S1 is therefore not a “no movement” label even in human references. Intentional shuffle examples are retained in per-motion output.
- On the 256 panel, S1 captures 4.2–8.1% of otherwise-unconstrained displacement in recorded clips, versus 13.0–19.5% in generated EMA arms. This is evidence of a generated/reference discrepancy in the selected geometric subset, while showing the rule would also suppress legitimate recorded movement.

### Activity breakdown: B6 flat sliding and S1 captured share

| Activity | Recorded B6 slide given FLAT | Recorded S1 added displacement share | C EMA B6 slide given FLAT | C EMA S1 added displacement share |
|---|---:|---:|---:|---:|
| stationary (n=24) | 0.057 | 0.105 | 0.542 | 0.320 |
| walking (n=48) | 0.223 | 0.031 | 0.677 | 0.062 |
| running (n=40) | 0.269 | 0.016 | 0.767 | 0.032 |
| jumping (n=40) | 0.197 | 0.038 | 0.759 | 0.108 |
| dancing (n=40) | 0.267 | 0.099 | 0.855 | 0.105 |
| deliberate_foot_lift (n=32) | 0.224 | 0.079 | 0.771 | 0.103 |

## Matched gradient preflight

The fixed clean-reference masks share the same data/noise/timestep batch and endpoint objective; the reported physical gradient is total gradient minus the matched B/VLB gradient. No optimizer update or checkpoint write was performed. Values are a single 16-sequence reconstruction batch, not population estimates.

| Arm/mask | Total grad norm | Physical grad norm | VLB norm | Physical/VLB norm | Physical grad cosine with VLB | Physical nats |
|---|---:|---:|---:|---:|---:|---:|
| VLB only | 4.887 | 0.000 | 4.887 | 0.000 | 0.000 | 0.0 |
| sticking | 5.060 | 1.384 | 4.887 | 0.283 | -0.014 | -1173.6 |
| sticking + geometric full-foot | 5.180 | 2.030 | 4.887 | 0.415 | -0.059 | 343.8 |
| sticking + FLAT_SLIDE | 5.494 | 2.883 | 4.887 | 0.590 | -0.071 | 3135.8 |
| all coherent contact | 7.558 | 6.536 | 4.887 | 1.337 | -0.148 | 19030.0 |

S1’s physical gradient norm (2.03) is larger than S0 (1.38), with physical/VLB norm ratio 0.42 and cosine −0.059; the shared total norm remains close to B (5.18 vs 4.89). This batch did not show gradient explosion. S2 is much stronger (physical norm 6.54; ratio 1.34) and more opposed to VLB (cosine −0.148), indicating that broad “all contact” expansion is a substantially different optimization regime. The frozen geometry and episode masks avoid per-frame floor refitting or predicted-state escape. Full optimizer-step magnitude was not computed; pilot gate fails before optimizer/update diagnostics become decision-relevant.

## Answers to the scientific questions

1. **Is simultaneous three-point-grounded sliding rare in recorded motion?** No. B6 FLAT-slide posterior averages 18.6% conditional on FLAT in this panel, and the independent geometry-based S1 union adds measurable movement. This does not prove these are load-bearing contacts; geometry alone cannot verify force.
2. **How much more frequently does it occur in generated motion?** B6 flat-slide probability conditional on FLAT is about 70–73% across A/B/C/P/Q EMA versus 18.6% recorded. S1’s added share of remaining PAD displacement is about 15.5–18.4% for generated EMA versus 6.0% recorded. The selected-mask behavior is clearly enriched, but denominators differ (posterior state exposure versus transition displacement).
3. **Does B6 FLAT identify three-point grounding?** Only partially. At 20 mm, recorded P(geometry | FLAT posterior) is 0.69 and P(FLAT posterior | geometry) is 0.69. For C EMA these are 0.68 and 0.55. The proxy is informative but not equivalent to the geometric criterion.
4. **How much slipping escapes S0?** S1 adds about 13.2% of S0-unconstrained transitions / 7.5% of their PAD displacement on the training calibration subset; in generated panel motions it covers 13–20% of the remaining displacement.
5. **Does the rule capture undesirable slipping without constraining genuine motion?** Not established. About 9.5% of S1-added recorded transitions exceed 0.40 m/s, and examples include deliberate foot shuffle. Full-foot geometric proximity plus inferred plane does not distinguish intended lateral repositioning from unwanted slip.
6. **Is extra reference supervision sufficient to justify training?** No for this experiment: the coverage is modest, tolerance-sensitive, and carries a visible recorded-motion false-positive rate. The gradient preflight is numerically moderate, but healthy gradients do not remedy target ambiguity.
7. **Would training improve native uncorrected generation?** Unknown. The conditional pilot was not run because Phase A/B fail the stated training gate. No inference-time correction was applied, and no result is presented as learned behavior.

## Limitations and recommendation

- B6 is frozen and its posterior/geometry are learned proxies, not ground-truth force plate labels. Eight geometry posterior draws approximate uncertainty. The multilevel support plane comes from coherent B6 inference; canonical y=0 is reported separately.
- S1 treats all three points symmetrically at episode selection but uses the established PAD horizontal displacement for its added likelihood. Heel/toe-tip displacement and threshold sensitivity are available in the per-motion metrics; pivoting can remain underconstrained.
- This screen reports transition and episode geometry, not a causal experiment. It does not show that a learned constraint would improve native generation.
- **Recommendation:** do not run the 500-update pilot under the current “zero sliding during full-foot grounding” rule. First refine the reference target to distinguish intentional translation from support slip (for example, use independent annotated/support-motion evidence already available in the project, if any) and check robustness at 10/20/40 mm. Do not convert the generated-motion diagnostic mask into training supervision.

## Reproducibility artifacts

- Audit: `flat_foot_sliding_audit.json`
- Gradient: `gradient_preflight.json`
- Per-motion records: `panel_per_motion_v3.json.gz`, `train_calibration_per_motion.json.gz`
- Scripts: `run_flat_foot_sliding_audit.py`, `run_flat_foot_gradient_preflight.py`
- Figure: `s1_added_displacement_vs_episode_duration.png`
- Raw outputs are deterministically keyed by motion/source and retain category, captions, mask counts, threshold metrics, support levels, coherent contact episodes and per-region episode displacement.
