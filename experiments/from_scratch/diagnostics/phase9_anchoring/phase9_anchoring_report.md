# PhysMARD Phase 9 (Contact-Conditioned Foot Anchoring): Report

Inference-only. No training, no checkpoint changes. Input motions: saved Phase 7 `C_101000_ema` generations on the 256-item dev panel, plus Recorded and frozen-AE reconstructions as negative controls. B6 states, levels and geometry are inferred once from the original motion and held fixed during optimization. The "re-inferred" columns re-run B6 after correction.

Scripts: `scripts/run_phase9_anchor_analysis.py`, `scripts/run_phase9_contact_anchoring.py`.
Results: `phase9_anchor_trajectory_analysis.json`, `phase9_anchor_screen.json`, `phase9_anchor_full_summary.json`.
Plots and animations: `traj_{walking_3,stationary_29,jumping_0}.png`, `anim_{walking_3,stationary_29,jumping_0}.gif`.

## 1. B6 audit (read from `original_raw_B6_source/source/model.py`)
- **States:** 7 per foot: AIRBORNE, and {FLAT, FOREFOOT, TOE_TIP} x {STICKING, SLIDING}.
- **Airborne vs grounded:** by the support-point height emission. Contact height ~ N(0, 1.0 cm); airborne height ~ N(14.8 cm, 16.1 cm). The airborne SD is wide, so low swing feet are easily labelled grounded.
- **Sticking vs sliding:** the two states share the same height and angle potentials. They differ only in the horizontal-speed scale of the *transition* factor: stick SD 1.62 cm/s, slide SD 50 cm/s (free SD 135 cm/s). **Horizontal velocity therefore directly drives the stick/slide label.**
- **Consequence 1:** the stick/slide label is not independent of the quantity we penalize. Any velocity penalty applied to the sticking set can be escaped by moving into "sliding". Phase 8D showed generated motions have 55-58% sliding coverage vs 21.7% in Recorded.
- **Consequence 2:** P(grounded) = sum of the six contact-state marginals is a meaningful quantity. It depends mainly on height and angle, and only weakly on speed through the free-motion transition scale. It is not fully speed-independent.
- **Support points:** states map to PAD (flat, forefoot) or TOE_TIP. HEEL is never an active contact point. Heel-to-toe transitions appear as PAD to TOE_TIP landmark changes, which is how I split episodes.
- **Differentiability:** `support_point_positions_torch` is differentiable w.r.t. joints and the 67-d features. The B6 posterior is not differentiated; it is frozen.

## 2. Regime analysis (256 items, all sources; `phase9_anchor_trajectory_analysis.json`)
Mean per-episode horizontal speed in cm/s (airborne / sticking / sliding / all-grounded), and grounded coverage:

| Source | Airborne | Sticking | Sliding | All-grounded | Grounded cov |
|---|---|---|---|---|---|
| Recorded | 214.7 | 3.2 | 40.3 | 20.3 | 0.817 |
| AE | 214.7 | 4.6 | 40.6 | 21.2 | 0.817 |
| A_ema | 200.5 | 3.7 | 35.0 | 38.0 | 0.733 |
| B_ema | 199.5 | 3.7 | 34.9 | 38.0 | 0.727 |
| C_ema | 200.3 | 3.6 | 34.2 | 37.2 | 0.725 |

- **Grounded drift is the problem.** All-grounded net displacement is 9.3-9.9 cm for generated vs 5.5 cm for Recorded, and path length is ~17 cm vs 8.5 cm. Airborne speed is similar to Recorded (~200 vs 215 cm/s), though airborne episodes are longer (0.47 s vs 0.37 s) and have somewhat larger net displacement (55-58 cm vs 53 cm).
- **The excess is not confined to the sticking label.** It shows up in all-grounded and sliding episodes. Sticking-only metrics look nearly unchanged because few frames are labelled sticking (15-18% vs 60%).
- **State-transition frequency** (3-state air/stick/slide): 3.15-3.21 per second for generated vs 2.64 for Recorded.
- **Not attributable to airborne motion.** Airborne trajectories do not show the generated-vs-Recorded excess seen in grounded ones. I did not test airborne drift against a physical reference, only against Recorded.

## 3. Corrections (C_101k_ema, full panel, fixed B6 masks, 80 Adam steps, lr 4e-3)
Frozen-mask metrics, overall:

| Method | Grounded speed (cm/s) | Slow drift (cm/s) | Jitter (cm) | Net disp (cm) | Long-ep net (cm) | Sole pen (mm) | Airborne ankle shift (cm) | Root shift (cm) | MPJPE (cm) | Max bone change (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| P0 | 33.6 | 28.5 | 0.667 | 9.39 | 19.3 | 4.68 | 0 | 0 | 0 | 0 |
| P1 (stick) | 36.8 | 30.9 | 0.788 | 9.83 | 19.8 | 1.76 | 1.12 | 3.82 | 3.66 | 0.79 |
| P2_hard | 12.2 | 11.4 | 0.169 | 6.05 | 17.1 | 1.75 | 0.98 | 3.36 | 3.26 | 0.99 |
| P2_soft | 16.9 | 16.0 | 0.228 | 7.06 | 17.8 | 1.75 | 1.02 | 3.32 | 3.22 | 1.01 |
| P3_init | 14.2 | 11.0 | 0.384 | 2.74 | 5.2 | 1.77 | 1.50 | 5.59 | 5.56 | 3.45 |
| P3_robust | 14.1 | 11.2 | 0.368 | 2.81 | 5.2 | 1.77 | 1.43 | 4.25 | 4.11 | 2.56 |
| P4 | 16.6 | 13.6 | 0.390 | 3.40 | 5.4 | 1.76 | 1.42 | 4.23 | 4.08 | 2.38 |

(Only the penetration term of the preservation losses reduces penetration; the drop from 4.7 to ~1.8 mm is common to all methods, including P1, so it is not specific to anchoring.)

Quality on the 256 panel (FID / R@3 / CLIP): P0 0.831 / 0.965 / 0.632; P1 0.829 / 0.965 / 0.632; P2_hard 0.876 / 0.961 / 0.633; P2_soft 0.853 / 0.961 / 0.633; P3_init 0.962 / 0.961 / 0.633; P3_robust 0.934 / 0.961 / 0.632; P4 0.905 / 0.961 / 0.632.

Re-inferred B6 (after correction), overall sticking coverage: P0 0.163, P1 0.168, P2_hard 0.331, P3_robust 0.446, P4 0.443. These re-inferred numbers should be read cautiously: because the corrected feet move less, B6 labels more of them sticking by construction of its speed factor. That is partly a restatement of the correction, not independent evidence of realism.

Negative controls (256 items, P3_robust vs P0, frozen masks): Recorded grounded speed 16.3 to 7.1 cm/s, net displacement 4.75 to 1.58 cm, root shift 3.71 cm, MPJPE 3.50 cm, max bone change 1.67 mm. AE control behaves the same (root shift 3.73 cm, MPJPE 3.53 cm).

Activity breakdown (frozen, P0 to P3_robust net displacement, cm): walking 7.29 to 2.88, stationary 10.46 to 1.94, jumping 7.46 to 2.02. I did not inspect running P0-P3 rows in detail, only the printed P4 and re-inferred values.

## 4. Answers
1. **Is B6 reliable enough for no-slip enforcement?** Partly. The ground/air boundary is usable but loose (airborne height SD 16 cm). The stick/slide boundary is determined by speed, so it cannot be used as independent evidence of intended slipping. It is good enough for a fixed-mask experiment, not proof that every grounded frame should be static.
2. **Does conditioning on all grounded contact fix the sticking-only limitation?** It helps with local speed: P2_hard cuts grounded speed from 33.6 to 12.2 cm/s while P1 does not reduce it at all (36.8, slightly worse). It does not fix accumulated drift: P2 net displacement only falls 9.4 to 6.1 cm and long episodes 19.3 to 17.1 cm.
3. **Velocity penalty vs persistent anchoring?** Anchoring is necessary for drift. P3 reduces long-episode net displacement 19.3 to 5.2 cm; velocity-only methods barely move it.
4. **Slipping reduced without modifying airborne motion?** Not fully. Airborne ankle shift is 1.4-1.5 cm on average for P3/P4 (0 for P0), with a preservation loss in place. This is small but non-zero, and I did not tune the weights.
5. **Intentional sliding / foot rotation preserved?** Unresolved. P4's exemption rule (mean slide probability above 0.9, directionality above 0.85, speed above 0.4 m/s) is a hand-picked heuristic. P4 gives net displacement 3.40 vs 2.81 for P3_robust, so it keeps some movement, but I have no ground truth for intentional sliding and did not measure foot rotation. Treat this as untested, not as a success.
6. **Quality degradation?** Measurable. FID rises 0.831 to 0.90-0.96 for anchoring methods (P1 is unchanged). R-precision and CLIP are about unchanged. MPJPE vs the original is 4.1-5.6 cm for P3/P4. On a 256-item panel I have no confidence intervals for FID, so the size of this change is uncertain.
7. **Is the contact model the bottleneck?** It is a limitation. The Recorded negative control is also forced toward stillness (grounded speed 16.3 to 7.1 cm/s, MPJPE 3.5 cm), meaning anchoring cannot tell legitimate foot motion during "grounded" frames from slip. Some of that is B6's loose airborne boundary and some is the all-grounded constraint itself being too strong for Recorded motion.
8. **Suitable for diffusion training?** Not as implemented. The correction visibly distorts physically plausible motion (3.5 cm MPJPE on Recorded), and the preservation weights were hand-set. A training objective would need a gentler form (for example, a per-episode likelihood with a learned slack, or restricting anchoring to confident sticking episodes) and an evaluation that includes the Recorded control.

## 5. Failure attribution
- **Contact detection:** moderate contribution (loose airborne boundary, speed-defined sliding).
- **Constraint itself:** main issue. Hard "grounded implies stationary" over-constrains Recorded motion.
- **Optimization representation:** operating on 67-d features keeps bones within 3.5 mm but moves the root 3.8-5.6 cm; root displacement is the main cost.

## 6. Limitations
- One B6 geometry/path sample per motion; no B6 sampling robustness check in this phase.
- Single arm (`C_101k_ema`); A and B arms were only analysed for trajectories, not corrected.
- Hyperparameters (loss weights, steps, lr) were set by hand after one feasibility rerun and not swept. The screen (120 steps) and the full run (80 steps) used different step counts, so their numbers are not interchangeable.
- No bootstrap confidence intervals in this phase.

## 7. Recommendation
Do not move to diffusion training with this objective yet. Next, run a version that (a) anchors only confident sticking or long grounded episodes, (b) keeps root displacement under a tighter bound, and (c) is judged against Recorded and AE controls with bootstrap intervals, before any training use.
