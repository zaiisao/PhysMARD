# PhysMARD — Negative Results Registry

**Snapshot:** 2026-12-16; includes the saved-panel correction/fallback results documented in `research/comprehensive-physical-failure-audit` and N24 below. Earlier source-branch audit remains pinned at `2021e1e382e18ff30fb7af05bb25c467fcd2fb58`.
**Purpose:** Prevent duplicated experimental work. This is a decision register, not a claim that every conceivable variant of an unsuccessful approach is impossible. Original reports, configurations and raw paired results remain authoritative.

## Rules for autonomous research agents

1. Before implementing an experiment, match its mechanism, objective, gradient path, parameterization, conditioning regime, and evaluation endpoint against this registry and the linked source branch. Renaming an objective or changing its coefficient does not make it new.
2. `STOP` = do not repeat the tested approach absent a consequential verified defect or genuinely different mechanism. `CONDITIONAL` = reuse existing evidence; revisit only with a falsifiable distinction and a cheap preflight that tests the previously failed transfer. `INVALID` = do not use the affected result as scientific evidence; corrected reruns supersede it. `RETAIN` = preserve as a useful baseline or established positive result, not a solved system.
3. A new proposal must document: closest registry ID, what is mathematically or computationally different, predicted outcome that distinguishes it from the old experiment, smallest test, and decision gate. If there is no substantive difference, skip and cite the existing result.
4. Never compare unrelated raw/EMA weights, direct-z0/epsilon models, B6/P3 contact models, different posterior variance weightings, or MAR/CFG settings as if they were matched causal controls. Fixed prescribed plans and posterior-derived labels are not verified ground truth.
5. Do not equate lower training physical NLL, smaller sticking velocity, positive gradient cosine, or lower proxy B6 score with successful physical generation. Require independent movement-preservation, cancellation, contact, anatomy and semantic measures. Report paired source-cluster uncertainty and practical effect size.
6. Before adding more GPU work, reuse archived motions, latents, optimizer replays and raw tables. Do not repeat historical preflights simply to rediscover the same conclusion. Add new results to this registry and commit them alongside reports.

## A. Objective and physical supervision

### N01 — Full Gaussian contact likelihood / simply increase physics strength — STOP
- Tested: Eq. 51 / staged Eq. 111-style supervision, with state-dependent height, pitch and support velocity; one-step and sampled variants. Higher physical pressure and gradient-budget calibration do not establish improved coordination.
- Evidence: P1 vs P0 native generation reduced fixed-reference sticking speed by about 0.123 m/s but also reduced airborne speed by about 0.186 m/s; movement suppression and increased penetration accompanied some gains. In sampled-likelihood training, B/C reduced sticking speed by 0.178/0.243 m/s while root travel fell 0.963/1.291 m, swing speed fell 0.395/0.603 m/s, airborne occupancy fell about 5.7/8.9 pp, and cancellation improvement was not established.
- Avoid: another coefficient sweep, longer training with the same full objective, or calling lower Eq.51 a success.
- Revisit only with a changed residual or update mechanism that rejects amplitude suppression on fixed-contact GT and matched generated motion.
- Sources: [contact recovery](https://github.com/zaiisao/PhysMARD/tree/d73fa6f8a5e02d381a1ba758a462132763aace31/experiments/contact_conditioning_recovery); [sampled likelihood](https://github.com/zaiisao/PhysMARD/tree/9e85fcb983f5fc97e461d2a95f7fb7cb605c4d99/experiments/manuscript_sampled_likelihood).

### N02 — Normalized root–foot cancellation ratio as a standalone loss — STOP
- Tested: N/D, with N = mean squared world support velocity and D = root plus relative-foot energy, reference stabilizer and epsilon. It can reward inflating opposing component energies rather than reducing absolute slip. Uniform scaling is approximately invariant when the stabilizer is negligible; ratio improvement is not absolute correction.
- Corrected sampled C arm at +300 had normalized residual 0.184 with elevated root/relative energies; eight-motion raw C−A fixed-path sticking speed +1.173 m/s and root travel +5.56 m. EMA results were less resolved. Corrected one-step B +1000 did not establish improved fixed-plan sticking. Earlier invalid runs are not evidence.
- Avoid: repeating the same live-denominator loss or treating a lower ratio alone as success.
- Revisit only with an independently justified amplitude constraint or different parameterization, demonstrated absence of denominator exploitation and real absolute-speed benefit.
- Source: [corrected coordination campaign](https://github.com/zaiisao/PhysMARD/tree/9da511aedec3aa504ea429183b775cf16b017c49/experiments/coordination_sample_based_supervision).

### N03 — Separate root and relative-foot velocity reconstruction — CONDITIONAL
- Tested: E/F separate or hybrid component supervision vs world-foot-only B. At matched 2.5% latent-error budget, E/F improved component reconstruction; F retained ~97.6% of B's world-foot gain. Local decoder mechanism is useful.
- Failure gate: reversible parameter updates improved fixed-path B6 NLL but significantly worsened native epsilon MSE. Held-out independent reconstruction changes mostly unresolved; 33-row/30-source native sampling panel showed near-zero practical physical changes. 1,000-update pilot was not authorized.
- Avoid: rerunning E/F unchanged or interpreting decoder-space success as a training result.
- Revisit only with a mechanism that demonstrably transfers the local benefit through shared parameters while preserving native fit.
- Source: [separated velocity executive summary](https://github.com/zaiisao/PhysMARD/blob/a5af75e60e1f311ad3ea32188c55dcb354cca3e5/experiments/separated_velocity_supervision/EXECUTIVE_SUMMARY.md).

### N04 — Root-detached B6 physical supervision — STOP
- Tested: zero physical gradient into decoded root translation, heading and height, while retaining limb/decoder-to-denoiser gradients and unchanged forward likelihood. 10,000-update RD training completed.
- Evidence: 256-motion/two-seed EMA generation comparison found no resolved improvement in contact speed, jitter, cancellation, travel or near-ground speed. Penetration fraction increased +0.00069 [0.00022, 0.00118]. Movement amplitude was preserved; no coherent physical gain.
- Avoid: simple root detach as the proposed fix. Local limb-only oracle feasibility is a distinct, still conditional question.
- Source: [root detached summary](https://github.com/zaiisao/PhysMARD/blob/6aa4db9542df3cbdeca2e0451e84c00f3fdb71c9/experiments/root_detached_physical_supervision/EXECUTIVE_SUMMARY.md).

### N05 — Arm E / limb-only local latent correction — CONDITIONAL
- Tested: bounded direct latent corrections with root-detached B6 and constrained root/noncontact preservation; original Arm E code unavailable, proxy reproduced. Reference latent correction reduced sticking speed ~10%; G3 root/noncontact-preserving correction ~8.8%. Generated exact sampler latents gave only ~1.4–1.5%; native one-step transfer unresolved or worse.
- Avoid: rerunning the same local projection and claiming a generator solution. Do not equate proxy Arm E with exact historical implementation.
- Revisit: explicit support-point reconstruction with anatomical constraints, fixed root/swing and measured transfer gap; genuinely new feasibility/correction tests are allowed.
- Source: [Arm E transfer](https://github.com/zaiisao/PhysMARD/tree/a18c448745ac5dfe429a57b8c3333b8f68c87d9b/experiments/arm_e_correction_transfer).

### N06 — Movement-constrained parameter steps vs simple attenuation — STOP for tested intervention
- Tested: constrained local parameter displacement, compared at matched root drift to scalar attenuation.
- Evidence: A/B 3 of 10, A/C 4 of 9, P0/B 1 of 3, P0/C 1 of 3 comparisons favored constrained direction for sticking; mean effects only ~10^-5 to 10^-4 m/s. Very few feasible matches; no reliable held-out advantage. Not persistent AdamW training.
- Avoid: repeat the same constrained local update grid.
- Revisit only if the constraint set or update construction changes materially and has a specific transfer hypothesis.
- Source: [movement constrained PIDM](https://github.com/zaiisao/PhysMARD/blob/74715ed371002d089ea86259f734afebec31264b/experiments/manuscript_sampled_likelihood/results/movement_constrained_pidm/EXECUTIVE_SUMMARY.md).

### N07 — Gating likelihood components — CONDITIONAL; do not repeat existing screen
- Tested: full Eq.51 → velocity-gated (remove slide/free velocity equalities) → height-gated (also remove airborne height equality) → constraint-only (also remove non-flat pitch). Eight frozen workers, P0/Arm A, raw/EMA, one-step B/truncated sampled C, two seeds.
- Evidence: removing slide/free velocity improved root and swing preservation in matrix gradient responses, cancellation modestly, sticking speed nearly unchanged. Native reversible responses were less uniform. Removing airborne height added little consistent benefit and sometimes increased penetration. Removing non-flat pitch wholesale had mixed effects; not supported as a universal improvement.
- Avoid: redoing the exact gated ladder, claiming the gates already solved generation, or treating blanket pitch removal as novel.
- Revisit: velocity-gated baseline is promising for preservation; replace non-flat pitch with physically feasible pivot/contact geometry (rather than just deleting it), test real pivot cohorts and independent generation. New pitch-specific intervention must beat existing gating screen.
- Source: [gated likelihood summary](https://github.com/zaiisao/PhysMARD/blob/2da2a6ab243425bd6a130d2ec4982c87b8a248bb/experiments/manuscript_sampled_likelihood/results/gated_likelihood/EXECUTIVE_SUMMARY.md).

### N08 — Switch one-step clean estimate to truncated sampled physical supervision — CONDITIONAL
- Tested: manuscript sampled estimator with K3 differentiated reverse transitions, capped gradient budget; corrected coordination campaign also tested sampled supervision. Full sampled likelihood continued to suppress movement. Gated comparisons showed no established sampled-estimator advantage. B/C estimator weightings differ in some reports, so not a pure estimator-only comparison.
- Avoid: repeating sampled-versus-one-step training without fixing the objective's incentive. More differentiation depth cannot by itself remove a bad optimum.
- Revisit: a demonstrably good output-space corrective objective that loses its benefit specifically through the one-step approximation.
- Sources: [sampled likelihood](https://github.com/zaiisao/PhysMARD/tree/9e85fcb983f5fc97e461d2a95f7fb7cb605c4d99/experiments/manuscript_sampled_likelihood); [gated summary](https://github.com/zaiisao/PhysMARD/blob/2da2a6ab243425bd6a130d2ec4982c87b8a248bb/experiments/manuscript_sampled_likelihood/results/gated_likelihood/EXECUTIVE_SUMMARY.md).

### N09 — Independent absolute horizontal foot anchors, duration weighting, strong normal-height loss — STOP / CONDITIONAL
- Historical independent anchor gradients amplified through cumulative root integration: 53.6× velocity at generator parameters, >99% of anchor norm from long episodes; independent anchor predicted recorded trajectories worse than random-walk velocity. Matched P/Q 2k continuation with inverse-duration weighting did not materially improve sustained sticking/long-episode drift.
- Fixed-zero endpoint height RMS: GT ~16.4 mm, AE ~16.9 mm, C/P/Q ~17 mm. Reference-specific normal height endpoint likelihood was NOT trained; target plane ambiguity remains. Do not represent this untested objective as ruled out.
- Avoid: independent global anchor loss and the same duration weighting. Do not immediately train strong zero-floor height losses on uncertain targets.
- Revisit: constrained kinematic reconstruction of a fixed support point with explicit preservation constraints (distinct from an unconstrained anchor loss); reference-conditioned height only after support-level validation.
- Source: [endpoint audit](https://github.com/zaiisao/PhysMARD/blob/84b8f1b07ffd32af59ac526500ed77ff17b5bc91/CONTACT_REGIME_ENDPOINT_SUPERVISION_AUDIT.md).

### N10 — Probabilistic position/acceleration trajectory likelihood and derivative stacking — STOP for tested training; CONDITIONAL for new covariance
- Stage6 +300: C/D trajectory likelihood did not improve held-out EMA trajectory NLL, worsened endpoint VLB, and raw checkpoints diverged. E2 exact replay found useful small attenuated updates but worse trajectory reconstruction and root overcorrection at full update; derivative gradients highly aligned. Velocity/acceleration are deterministic transforms of the same residual and cannot be treated as independent evidence without covariance modeling.
- Avoid: resuming failed C/D pilot or stacking velocity and acceleration Gaussian terms as independent factors. Do not confuse gradient alignment with complementarity.
- Revisit: calibrated alternative only with genuinely different covariance or demonstrable held-out improvement at justified update sizes. E2 does not establish native generation efficacy.
- Sources: [Stage6 pilot](https://github.com/zaiisao/PhysMARD/blob/be9b7371d0d45ee13b56e0a1924aef0e72d11271/experiments/from_scratch/diagnostics/probabilistic_trajectory_likelihood/STAGE6_PILOT_REPORT.md); [E2 optimizer audit](https://github.com/zaiisao/PhysMARD/blob/3982d60666ccb090b9fff7d897b7ec11584cb2d3/experiments/from_scratch/diagnostics/stage6b_optimizer_diagnostics/E2_STAGE6B_OPTIMIZER_AUDIT.md).

## B. Sampling, temporal dependence and architecture

### N11 — Lower CFG / schedule CFG — CONDITIONAL, not a physics solution
- Matched B/C EMA 256-item, two-seed sweep: C CFG4.5 vs1 contact speed +10.77 cm/s, drift +7.18 cm/s, jitter +0.161 cm, but better CLIP alignment and semantic measures. Intrinsic error remains at CFG1 (C contact speed 17.98 vs recorded 10.34 and AE 11.02 cm/s). Eight stage schedules on 64-item panel: no schedule dominates; limited interval improved drift ~2.7 cm/s in C vs constant 4.5 with FID +0.128 (small panel).
- Avoid: broad CFG/schedule sweeps as a root-cause fix. Retain CFG1 for mechanistic comparison and report semantic trade-offs; keep normal production guidance as a matched evaluation condition.
- Sources: [CFG sweep](https://github.com/zaiisao/PhysMARD/blob/4a46f61cfac7fcc0fae4285a76d65bbd00f94acd/experiments/from_scratch/diagnostics/cfg_projected_guidance/CFG_PROJECTED_GUIDANCE_REPORT.md); [schedule report](https://github.com/zaiisao/PhysMARD/blob/e27489d0cc6eeed9002296f0ac00d634084d7851/experiments/from_scratch/diagnostics/cfg_scheduling/CFG_SCHEDULING_REPORT.md).

### N12 — CFG Jacobian/Gauss–Newton projection and related local guidance — STOP
- G1 parity passed; local equal-norm GN removed ~76–92% of immediate CFG sticking degradation on four-source archive. G2/G3: 60 paired terminal cells and 50-step traces; no consistent terminal gain; local effect decayed. G4 repeated application stopped. Seven-vector Krylov solver had large full-space residual; do not treat as exact full-system solution. Earlier projected guidance also failed its evidence gate because early noisy contact labels were unreliable.
- Avoid: another equal-norm projected guidance sweep or repeated application based on local correction alone.
- Revisit only with demonstrated terminal retention of correction on matched paths, reliable intended contact labels, or a genuinely distinct sampler mechanism.
- Source: [CFG Jacobian report](https://github.com/zaiisao/PhysMARD/blob/494a24737250e4867ece84d9bb18e0f84ad0a41a/CFG_JACOBIAN_GUIDANCE_REPORT.md).

### N13 — Temporal diffusion-head training — STOP
- T0/T1 adapter variants around pretrained epsilon model: epsilon MSE ~0.03839 → 0.0237–0.024, but MAR1 near-floor difference ~+0.00001 m/s unresolved; jitter +0.000112 m; root travel at MAR18 fell ~7% in both. Better native fit did not yield dependable physical gains.
- Avoid: repeat same temporal head or treat better denoising MSE as evidence of better coordination.
- Revisit only with evidence of a materially different temporal-dependence mechanism and terminal physical benefit.
- Source: [temporal head branch](https://github.com/zaiisao/PhysMARD/tree/fb390098a8a99785a341e6b96ff73bc617ca348d).

### N14 — Token shuffling, assignment and cross-arm dependence transplantation — STOP
- MAR18 vs MAR1 gap: near-floor speed ~0.339 m/s, jitter ~0.0123 m, lag4 ~0.0628 m, B6 speed ~0.260 m/s. Shuffling reproduced ~87/60/89/80% of respective gaps; assignment recovered only ~26.5/30.5/25.9/31.6%, below 50% gate. Dependency destruction is diagnostic, not a remedy.
- Cross-arm E3 transplant (53,248 rows): donor effects unresolved at MAR1/MAR18. Same-arm block1 MAR18 artifact ~+0.150 m/s, cross-arm +0.152 m/s, ~36× original E3 gain. Matching low coverage, template swing suppression. Repeated shuffling not needed.
- Avoid: new block permutations, transplant sweeps or generic MAR ablations. MAR is useful and should be retained; turning it off is a diagnostic control, not a fix.
- Sources: [token dependency summary](https://github.com/zaiisao/PhysMARD/blob/4ed789ce248e1376a6aa2494ccbe0a4cc4d8c15c/experiments/token_dependency_intervention/EXECUTIVE_SUMMARY.md); [E3 transplant summary](https://github.com/zaiisao/PhysMARD/blob/2214017f5e08c825d6773e568b2fb681b4c6ca95/experiments/e3_cross_arm_transplant/EXECUTIVE_SUMMARY.md).

### N15 — Contact-independent E3 world-velocity reconstruction — RETAIN modest control, not a complete solution
- Matched native A vs E3 B: MAR18 near-floor speed −0.004223 m/s [-0.007693,-0.000704], B6 sticking/cancellation unresolved; MAR1 gains accompanied root/swing reductions. Shuffling preserved modest near-floor main effect with unresolved interaction. Block1 shuffling increases near-floor speed ~0.296 m/s (~70× E3 improvement).
- Avoid: re-running E3 training or dependency bridge merely to reproduce modest benefit; claiming E3 learns better cross-token dependence. No validated superiority over official pretrained MARDM.
- Sources: [E3 temporal training](https://github.com/zaiisao/PhysMARD/tree/eb59855e33444e7de4bda16906673f751a9ebfa2); [dependency bridge](https://github.com/zaiisao/PhysMARD/tree/c783d2398ec5392406c70f6f539f1b8fefe86956/experiments/e3_dependency_bridge).

### N16 — Foundation replacement / assume AE is sole cause — CONDITIONAL
- ACMDM absolute XYZ representation improved position RMSE vs MARDM RIC AE (4.45 vs11.89 mm) but worsened velocity (~0.091 vs0.030 m/s), acceleration (2.44 vs0.869), contact velocity (0.0757 vs0.0301 m/s). Different foundation/representation: not a matched training intervention.
- On 128 paired PhysMARD validation motions AE adds 21 mm joint RMSE and 9.77 mm/s sticking speed, but objective suppression is present already in physical GT. Synthetic pivot AE adds ~70–90 mm/s; synthetic panel may be out of distribution. No quantitative causal share established.
- Avoid: replacing the foundation solely on position reconstruction, AE retraining without a representability gate, or ignoring AE limitations altogether.
- Revisit: explicit correction feasibility in frozen latent space with anatomically valid constraints; if that fails, isolate the representation's contribution before retraining.
- Sources: [ACMDM evaluation](https://github.com/zaiisao/PhysMARD/tree/ed1a9a23781bcce853e02f5e2f65d159a5792e6d/research/acmdm_foundation_evaluation); [GT reconciliation](https://github.com/zaiisao/PhysMARD/blob/2021e1e382e18ff30fb7af05bb25c467fcd2fb58/experiments/comprehensive_physical_failure_audit/GT_FEASIBILITY_RECONCILIATION.md).

## C. Mechanistic findings — reuse rather than rerun

### N17 — GT proportional attenuation and fixed-path gradient diagnostics — STOP redundant descriptive tests
- 128 sources, two posterior draws, 30,720 cases: joint 0.95 root/relative scaling reduces full Eq.51 by 113.4 and sticking residual 13.24 while root travel drops 0.110 m and cancellation unchanged. Foot-only 0.95 worsens sticking residual +31.69 but full score −44.45; knee–ankle distortion +4.3 mm. All-zero motion reduces full score substantially but destroys motion. Direct foot scaling can distort anatomy; not a plausible alternative motion or full-objective local-minimum proof.
- 192 saved P0 motions: direct Eq.51 velocity root-feature gradient ~177–203k vs foot features ~163–182k; nonfoot local features ~0. Root/heading path is real; magnitude is not actual optimizer displacement.
- 32 GT sources: P3/B6 and Eq.51 fixed-posterior gradients have similar recovery alignment for large rigid drift (~0.82–0.84), jitter (~0.65–0.67), heading (~0.16), vertical (~0.035–0.043). A 10%-norm step recovers ~8% of feature distance for large drift; clean-reference drift derivative unresolved; full gradient poor for vertical correction. Do not infer all GT is nonstationary from these directional tests or confuse recovery distance with independent contact quality.
- Avoid: more proportional-scale grids, root/foot gradient norm tables or rigid drift/jitter recovery reruns. New local unilateral slip, phase perturbations, realistic pivot and constrained corrections are not excluded.
- Source: [audit reports](https://github.com/zaiisao/PhysMARD/tree/2021e1e382e18ff30fb7af05bb25c467fcd2fb58/experiments/comprehensive_physical_failure_audit), especially `GT_FEASIBILITY_RECONCILIATION.md`, `CONTACT_GRADIENT_REPORT.md`, `LOSS_LANDSCAPE_REPORT.md`.

### N18 — Gradient-norm balancing or optimizer changes alone — STOP as standalone remedy
- P0 exact next 16-example training batch, inherited AdamW: unweighted Eq.51 gradient 1.74M× native; capped to 5% gives only 1.55% incremental update norm, native vs combined displacement cosine 0.999886. Native increases residual +44.36; combined +37.60 from initialization. Uniform weighting, not reproduction of inverse-variance Eq.111; one batch only.
- Historical gated held-out eight-source MAR18 reversible update: full B sticking −11.1 mm/s, root travel −31.4 mm, airborne fraction −0.676 pp, cancellation unresolved. C sticking −2.19 mm/s, increased penetration ~0.072 mm. Different weighting, not pure B/C estimator contrast.
- Avoid: repeat gradient caps or optimizer norm calculations alone. Use measured independent effects of actual parameter displacement and matched generation only for substantively new candidates.
- Source: [reversible update report](https://github.com/zaiisao/PhysMARD/blob/2021e1e382e18ff30fb7af05bb25c467fcd2fb58/experiments/comprehensive_physical_failure_audit/REVERSIBLE_UPDATE_REPORT.md).

### N19 — Incorrect whole-foot constraint, contact posterior score substitution — STOP these simplistic hypotheses
- Five synthetic motions: support point stationary to <8e-7 m/s, ankle excursion 5.0–9.3 cm during pivots. Sticking velocity loss and rotation directional derivative ~0; state-to-support map correct. Non-flat pitch gradient opposes increasing pivot angle (P3 cosine 0.966–0.999), a real concern, but blanket pitch deletion already had mixed results (N07).
- Fixed-path B6/P3 measurement and Eq.51 gradients show similar rigid corruption recovery (N17). At fixed g/s/scales, corresponding Gaussian quadratic and squared residual derivatives can be proportional. Do algebraic/gradient equivalence test before proposing score substitution; posterior normalized path probability or marginalized score is distinct and not fully tested.
- 32 paired corruption sources: +0.15 m/s rigid root drift → sticking-transition probability −36.78 pp, sliding +25.62 pp; fixed-reference support speed +125.38 mm/s. Rigid 30 mm lift → airborne +5.82 pp. Correct interpretation of observed motion is not necessarily incorrect classification; it is unsuitable as unqualified corrective intent. Re-inference can hide violations. P3 source ancestry caveat applies.
- Avoid: force entire foot stationary, replace Eq.51 with fixed-path contact measurement score and assume new information, or let generated-state reassignment define success.
- Revisit: preserve intended g/s, pivot-compatible geometry, posterior-conditioned confidence or uncertainty only after distinguishing actual correction from relabeling. Fixed-geometry exact state marginalization has now been tested; geometry-posterior marginalization remains open.
- Source: [audit](https://github.com/zaiisao/PhysMARD/tree/2021e1e382e18ff30fb7af05bb25c467fcd2fb58/experiments/comprehensive_physical_failure_audit), `PIVOT_SUPPORT_AUDIT.md`, `LOSS_LANDSCAPE_REPORT.md`, `results/posterior_corruption/POSTERIOR_CORRUPTION_REPORT.md`.

### N20 — Exact P3 state-marginalized measurement gradient at fixed geometry — CONDITIONAL
- New test: On the same 32 validation motions and corruption directions as N17, compare the P3 measurement NLL under baseline posterior state marginals with the exact seven-state chain log-partition, holding baseline q-mean geometry fixed. The latter allows state reassignment under corruption; it remains a likelihood over derived support measurements, not a full-motion density.
- Result: At the clean reference, directional derivatives agree numerically. Under 0.15 m/s root drift, state marginalization reduces finite measurement-score increase by 179.5 nats [−226.3,−137.3] and recovery cosine by 0.107 [−0.145,−0.074]. For 5 mm, 3 Hz jitter, the recovery-cosine reduction is only 0.0118 [0.0051,0.0198]. Reassignment can absorb sustained slip as sliding and weaken intended-contact correction; this may still be correct observation inference.
- Avoid: repeating fixed-state versus exact-state comparisons on the same perturbations. Geometry marginalization, corrected posterior ancestry, and a distinct intent-conditioned feasible objective remain open.
- Source: current comprehensive audit `CONTACT_GRADIENT_REPORT.md`, `LOSS_LANDSCAPE_REPORT.md`, and `results/p3_marginal_landscape/`.

### N21 — Corrected posterior indexing fit: measurable calibration shift, qualitative reassignment persists — CONDITIONAL
- Closest prior: I02 identifies the cross-batch `path_log_prob` indexing defect; N17/N20 quantify inherited-P3 reassignment. The new mechanism is a matched same-seed, same-data, 64-update corrected refit compared on the same validation observations and common geometry draws. It directly estimates whether the bug changes that inference. It does not test generator response.
- On 32 source-clustered validation motions, corrected fit versus defective source fit reduced the normalized geometry encoder mean norm by 0.216 [0.204, 0.225] and mean diagonal scale by 0.0158 [0.01568, 0.01587] on clean motions. Under +0.15 m/s root drift, corrected indexing retained 2.29 pp more stick occupancy [0.11, 4.66] and assigned 1.31 pp less slide [-2.58, -0.08]. Yet both fits still shift substantial mass from sticking to sliding under drift. The corrected short fit also has sharply compressed geometry uncertainty, so it is not a validated posterior replacement.
- Decision: bug materially affects calibration and modestly affects state marginals, but it does not remove the qualitative reclassification behavior or overturn objective/root-coupling findings. Do not attribute larger P3-vs-source differences to the bug alone because P3 has additional adaptation. A longer posterior refit is not justified without a bounded held-out calibration gate.
- Source: `experiments/comprehensive_physical_failure_audit/CORRECTED_POSTERIOR_FIT_REPORT.md` and `results/corrected_posterior_comparison/`.

## D. Defects and provenance — must not silently mix old and corrected results

| ID | Defect | Required handling |
|---|---|---|
| I01 | Historical coordination supervision double denormalization and positional reverse-chain depth mismatch (only one retained gradient transition). | INVALID affected pre-correction results and coefficients. Use corrected branch N02 only. |
| I02 | Source P3 posterior `path_log_prob` used cross-batch advanced indexing; weak weight 10 for 64 updates. Archived NLL 1085.45 vs corrected reproduction 240.02; comparison marked invalid. P3 subsequent 64 updates used weak weight zero but inherited affected initialization. | INVALID original weak-NLL comparison. All P3-dependent analyses describe that saved system, not an independently clean posterior; downstream causal effect unknown. Bounded fresh corrected fit / matched continuation with proper ancestry controls is justified, not arbitrary large contact retraining. |
| I03 | Historical B6 checkpoint 9-channel vs current loader 5-channel. | Use exact historical implementation `b87b2bdf6af961ac8eec5ed476af36d4842dc161` and documented metadata compatibility. Do not substitute P3 or silently load incompatible parameters. |
| I04 | Early synthetic fixtures and rigid vertical perturbation had geometry/shape errors; changing RIC root-height channel alone does not lift nonroot joints. | Use accepted corrected fixtures only. Assert world-coordinate perturbations and mask/indexing correctness. No accepted results rely on failed fixtures. |

Source: [bug audit](https://github.com/zaiisao/PhysMARD/blob/2021e1e382e18ff30fb7af05bb25c467fcd2fb58/experiments/comprehensive_physical_failure_audit/BUG_AUDIT.md), [posterior provenance](https://github.com/zaiisao/PhysMARD/blob/2021e1e382e18ff30fb7af05bb25c467fcd2fb58/experiments/comprehensive_physical_failure_audit/POSTERIOR_PROVENANCE_AUDIT.md).

## E. Preserve successes and distinguish open questions

- **P0 EMA step 5000:** retain contact-conditioning baseline; aligned local attention/ordered frame states and limited head unfreezing improved plan responsiveness. Fixed-path sticking speed P0 0.529 vs H2 0.599 m/s, paired −0.071 [−0.122,−0.024]; root travel reduction unresolved. Not a complete physical solution. Keep original pretrained MARDM as a separate reference, not a matched causal control. [P0 summary](https://github.com/zaiisao/PhysMARD/blob/d73fa6f8a5e02d381a1ba758a462132763aace31/experiments/contact_conditioning_recovery/EXECUTIVE_SUMMARY.md).
- **g and s:** retain geometry and discrete support-state semantics. Contact inference is useful but neither anatomy nor state labels are independently validated at large scale; no evidence yet warrants removing the two-model framework. Preserve contact intent in evaluation and training.
- **Velocity-gated objective:** promising preservation signal; compare new approaches against this existing baseline, not just full Eq.51. Do not treat as validated training solution.
- **MAR:** dependence/refinement clearly matters. Use matched MAR18 and CFG settings for terminal evaluation; MAR1 for targeted mechanism controls.
- **Still open:** corrected P3 training effect, physically meaningful pitch feasibility versus statistical pitch prior, novel objective preserving legitimate amplitudes, constrained anatomical support reconstruction (not the rejected independent anchor), latent realizability of oracle correction, transfer through shared denoiser and native sampler, and guarded joint training if demonstrated necessary. Joint training in the manuscript is not a cure established by our experiments. Do not authorize long training before a new candidate passes the local and terminal evidence gates.

## F. Overnight experiment intake template

### N22 — Smooth fixed-intent support correction is AE-latent feasible, but one-step denoiser transfer fails — CONDITIONAL
- Closest prior work: N05 (Arm E coordinate correction and transfer failures), N09 (independent anchor objective rejection), N17 (root/foot coupling), N19 (support-point and pivot semantics), and N21 (posterior indexing correction). The new coordinate mechanism fixes `g,s`, imposes support-point velocity equalities only on persistent same-landmark sticking transitions, minimizes correction magnitude with temporal continuity through non-sticking phases, and uses exact two-link IK. It does not impose zero velocity on sliding/air and does not reassign states. This directly addresses the earlier episode-reset discontinuity and whole-foot/pivot concern.
- Synthetic five-case suite verifies flat stance, heel lift, forefoot pivot, toe pivot, and toe-transition push-off. Support speed is ≤`1e-7 m/s` for valid pivots, coordinate change ≤`6.9e-6 m`, and synthetic local slip is repaired without root/unrelated-joint or bone changes.
- On 31 paired GT sources under one fixed inherited-P3 draw, support speed fell `0.02427→0.00019 m/s`; for AE reconstructions `0.03391→0.00082`; for GT with local 3 cm slip `0.03651→0.00029`. These are coordinate oracles, not posterior or generator improvements.
- On 23 generated-motion source clusters, smooth QP `rho=20` reduced fixed-path support speed `0.584→0.305 m/s` (fractional reduction `52.4%`, CI `[44.2%,61.2%]`), with root, unrelated joints, and bone lengths fixed. Free-phase speed changed `0.079 m/s` and p95 correction velocity averaged `0.886 m/s`, with an 8.49 m/s worst case. `rho=200` reduced support speed `42.0%` and free-phase change to `0.021 m/s`. The continuity tradeoff is promising, but correction outliers and whole-motion quality remain unscored.
- On 10 generated examples from eight source IDs, a frozen-AE latent interpolation obeying root/non-contact ≤5 mm and bone-length change ≤10 mm on every sample retained mean 58.8% of encoded teacher strength and reduced fixed support speed by 23.1%. This passes a small latent reachability gate only.
- Two reversible P0 AdamW updates from four calibration IDs were evaluated on four disjoint IDs and a matched 4-motion MAR18/CFG4.5 generation screen. A latent-target teacher and an output-space target were each scaled to 5% Euclidean native-gradient norm. Their incremental AdamW displacements were 2.56% and 1.71% of native updates. Neither improved held-out support speed or generation consistently. The output-space held-out world-joint teacher RMSE was slightly worse than native-only. Restoration was verified. This is the earliest identified loss of the correction: after AE latent feasibility, at shared denoiser parameter update. It does not prove that more than one update cannot learn it.
- Decision: preserve the smooth fixed-intent support projection as a candidate inference mechanism; do not authorize persistent denoiser training from the current teacher. Expand latent projection to a larger existing generated panel and assess independent movement, penetration, anatomy, and semantic guardrails. A future learning pilot needs a multi-example output-space teacher and actual optimizer-displacement evidence. Do not repeat the previous reset-per-episode projector, latent-only MSE update, or unrestricted Eq.51 update as if they were new candidates.
- Source: `experiments/comprehensive_physical_failure_audit/ORACLE_CORRECTION_TRANSFER_REPORT.md`, `results/oracle_support_ik/`, and `results/reversible_oracle_distillation/` / `results/reversible_oracle_output_distillation/`.

### N23 — Trust-region support correction transfers across the saved 32-motion panel as an inference operator — PROMISING, NOT LEARNED
- Closest prior: N22's ten-output latent reachability gate and the rejected unconstrained coordinate/episode-reset variants. The expanded test applies the same smooth fixed-intent coordinate teacher, frozen-AE encode/decode, and output-preserving alpha line search to all 320 already-saved outputs (32 source motions × two seeds × five plans). No generation or training was added.
- All 320 selected outputs obeyed the 5 mm root/non-contact and 10 mm max-bone limits, but 83 selections were alpha-zero no-ops. Nonzero alphas were selected for 237 outputs; 216 reduced support speed by >5%, while 55 were unchanged or worse. Across source-ID bootstrap intervals, the fixed-path support-speed reduction fraction was 27.3% `[18.9%,36.4%]`; speed deltas were negative under natural, shifted, stick, slide, and air plans. Fixed contact paths were used throughout.
- Guardrails: root-travel delta `+0.57 mm` `[+0.14,+1.01]`; airborne swing-speed delta `+0.0169 m/s` `[+0.0087,+0.0255]`; free-phase support-speed delta `+0.0209 m/s` `[+0.0115,+0.0319]`; pose amplitude `−0.00066 m` from `0.0849 m` baseline; leg-link max-delta mean `5.44 mm` `[4.59,6.24]`; penetration-depth change `−0.013 mm` `[-0.032,+0.006]`. Paired source-cluster CLIP delta `−0.00010` `[-0.00214,+0.00222]`; matching-distance delta `−0.0031` `[-0.0176,+0.0129]`. Semantic differences are unresolved. The correction reduces support acceleration but is not isolated to sticking because smoothness carries across phases.
- Interpretation: this is the strongest current remedy candidate for inference-time correction of posterior-conditioned outputs. It does not show that native generation learned contact coordination or that the full probabilistic likelihood is repaired. Keep no-op/worse cases visible and do not start training from the failed one-step teachers. Next gate is a second panel/seed set plus an explicit fallback rule, if deployment is considered.
- Source: `experiments/comprehensive_physical_failure_audit/ORACLE_CORRECTION_TRANSFER_REPORT.md`; per-motion and paired bootstrap tables under `results/oracle_support_ik/latent_trust_region_panel320/`. The corrected joint array is server-side at the path and SHA in `evaluation_manifest.json`.

### N24 — Fail-closed accept-or-fallback replay for AE-latent support correction — PROMISING, POST-HOC
- Closest prior: N23, which reports 83 no-op selections and 55 unchanged/worse support-speed cases. The new operation is a conservative deployment rule over the already computed trust-region output: accept only a feasible nonzero correction with at least 5% fixed-path support-speed reduction; otherwise return the original motion. No model outputs were regenerated and no new correction candidates were evaluated.
- On the 320 saved cases, the rule accepts 216 and falls back on 104. The paired source-cluster policy speed delta is `−0.0938 m/s` (95% CI `[−0.1236,−0.0666]`), with a 27.1% mean reduction fraction `[18.6%,36.1%]`. Root travel and swing speed increase slightly, pose amplitude declines about `0.00063 m`, and penetration, CLIP, and matching-distance changes remain unresolved/small. Full records are under `results/oracle_support_ik/latent_trust_region_panel320/guarded_*`.
- Important qualification: support speed is both the acceptance measure and reported operational outcome. This same-panel policy replay is not independent validation and the 5% threshold is post hoc, using the practical marker already reported in N23. Guardrails are paired but also evaluated on the selected subset. No claim of learned coordination follows.
- Decision: use fallback as a required safety behavior for further validation of the inference candidate, not as evidence to start training. A disjoint-source sampler-boundary screen is now reported in N25; it offers limited supporting evidence but does not meet a broad deployment validation gate.

### N25 — Late MAR-boundary support corrections affect terminal samples, with modest state-independent near-ground benefit — PROMISING, INFERENCE-ONLY
- Closest prior: N23/N24 (completed-motion AE-latent trust-region correction) and N05/N22 (Arm E/teacher transfer failure). New variable: inject a bounded AE-encoded correction at an actual native MAR boundary, modify only tokens that will remain revealed at the next iteration, and continue the unchanged native sampler with identical downstream RNG. Unlike prior completed-output evaluation, this measures transfer through the remaining native sampling trajectory. It does not differentiate through reveal decisions or update weights.
- First screen: 16 validation source motions × two seeds × three stages (4, 9, 14), 96 paired branches; native-vs-instrumented parity max absolute difference 0.0. Guardrails accepted 29/96. All-branch terminal fixed-path support-speed delta was `−0.0113 m/s` (source-cluster CI `[−0.0169,−0.0064]`), strongest at stage 14. Swing speed changed `−0.00628 m/s` `[−0.00973,−0.00336]`; root-travel change was small/unresolved.
- Disjoint-source follow-up: 20 unique canonical validation IDs, four per stationary/walking/running/jumping/dancing, excluded from the previous 32-source N23 panel; two new seeds × three MAR stages (120 branches), exact native parity. One duplicate `M`-prefixed ID in the preliminary panel list was detected and replaced before the final aggregate. The fixed-path support-speed delta was `−0.00590 m/s` `[−0.00910,−0.00296]`. State-independent near-ground support speed, defined for each of six support landmarks when height is ≤5 cm at both transition frames and without discrete contact labels, changed `−0.00274 m/s` `[−0.00515,−0.00060]`; target left interval changed `−0.00487 m/s` `[−0.00759,−0.00237]`. The opposite-foot interval CI crossed zero. Whole-sequence swing speed changed `−0.00258 m/s` `[−0.00461,−0.00090]` (~0.28% of its 0.933 m/s baseline); root travel `+0.00315 m` `[−0.00067,+0.00923]` and pose amplitude were unresolved. Penetration depth improved by only about 0.044 mm.
- Interpretation: a bounded late correction can influence the terminal generated motion, and its target-interval speed reduction is not solely a discrete contact-label artifact. The per-motion fixed-path objective is still used to select the correction; the state-independent metric is an outcome measure on the same outputs. Small swing-speed loss and modest contralateral response leave localization/movement-preservation questions. This is evidence for a guarded inference candidate, not a learned generator improvement or a repair to the probabilistic likelihood.
- Decision: no persistent training. Retain late-stage correction only as a bounded candidate with fail-closed fallback. Larger-panel semantic and geometric confirmation is required before deployment; do not infer sampler-gradient validity or claim native learned coordination.
- Source and records: `experiments/comprehensive_physical_failure_audit/SAMPLER_CORRECTION_SURVIVAL_REPORT.md`, `results/sampler_correction_survival/`, and `results/sampler_correction_survival_disjoint/`. Native motion archives, source selection, paired CSV, cluster intervals, and checkpoint provenance are committed.

### N26 — P3 measurement gradients are stable across posterior geometry draws — CONDITIONAL
- Closest prior: fixed-geometry gradient fields and the two-draw common-random-number corruption analyses. The new variable is eight independent `q(g|x)` samples per source, compared on the identical recorded and frozen-AE motion, to test whether posterior geometry sampling itself randomizes the local physical gradient.
- On 32 validation source motions, GT gradient mean pairwise cosine was `0.99277` (source-bootstrap 95% CI `[0.98942,0.99537]`), split-half cosine `0.99836` `[0.99765,0.99892]`, and gradient norm CV `0.01110`. Frozen-AE reconstruction values were `0.98957` `[0.97902,0.99629]`, `0.99794` `[0.99600,0.99910]`, and `0.01535`.
- Fixed-posterior-marginal and exact state-marginal gradients at the same geometry/base motion had mean cosine above `0.9999999`; float32 relative L2 discrepancy averaged `3.45e-4` (GT) and `3.06e-4` (AE), with maxima `0.00219` and `0.00191`. A focused float64 chain-gradient identity test passes at `1e-10`, supporting finite-precision accumulation as the explanation for residual differences.
- Interpretation: geometry-draw variance is unlikely to be the primary source of local gradient-direction instability in this panel. The measurement target may still be misaligned with contact intent, P3 calibration remains affected by its indexing-bug ancestry, and no denoiser update or generalization is established.
- Avoid: repeating fixed-geometry gradient checks or two-draw variance checks on the same panel. This does not resolve gradients through geometry inference, uncertainty calibration, or shared denoiser transfer.
- Source: `experiments/comprehensive_physical_failure_audit/CONTACT_GRADIENT_REPORT.md`, `CONTACT_ROBUSTNESS_REPORT.md`, and `results/p3_geometry_gradient_reliability/`.

For each proposed candidate record before execution:

- Name and mechanism:
- Closest registry IDs and exact source comparison:
- Substantive novelty (not just coefficient/seed):
- Expected result if hypothesis is true, and competing explanation:
- Smallest paired test and available reused artifacts:
- Gate: improved absolute sticking/cancellation **and** preserved intended root/swing/pivot/anatomy/semantics, with prespecified tolerances and uncertainty:
- Failure interpretation and stop rule:
- If passed: frozen AE latent, reversible actual optimizer, matched native generation; bounded training only after successful preceding gates:
- After execution: results, source commit, config/checkpoint hashes, limitations, decision, new/updated registry ID.

## Coverage note

This register consolidates the major experimental branches and the current comprehensive audit; it is not an exhaustive line-by-line audit of every historical artifact. Source branch heads are pinned as reviewed. Some numerical entries consolidate prior report reviews rather than rerunning experiments. Before claiming equivalence or invalidating a historical result, consult the linked original report/configuration, and extend this registry from additional archived campaigns as necessary. Do not spend the entire overnight budget on registry completion.
