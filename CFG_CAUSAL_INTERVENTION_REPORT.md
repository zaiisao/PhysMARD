# PhysMARD: Causal CFG Intervention and Reverse-Transition Analysis

## Executive result

For direct clean-latent prediction, the corrected local accounting quantity is `Δμ_t = a_t (w−1)(ẑ0c−ẑ0u)`. Independent recalculation reproduces the supplied Arm C schedule ratios. Historical corrected budgets track schedule-level slip metrics more closely than the omitted-coefficient budget, but the historical sample has only eight schedule conditions and trajectories differ, so this is not causal evidence.

Controlled interventions show that equal immediate reverse-mean displacement does **not** imply equal final physical effects. Stage matters: under MAR=1, the middle-third intervention increases contact speed and low-frequency drift more than the constant matched-budget comparator in both checkpoints; the late-third intervention has a distinct root/foot cancellation and travel tradeoff. In one-step branching, high-noise perturbations propagate more strongly to final motion per unit immediate reverse-mean displacement than low-noise perturbations. Applying a late-DDPM window in late MAR iterations also has a larger effect than applying it in early iterations for several outcomes. Evidence supports stage- and MAR-dependent propagation, while direction-specific disruption of coordination remains unresolved.

## Design and provenance

- Isolated worktree branch: `research/cfg-causal-intervention`.
- No training or fine-tuning. Development data only: 64 fixed comparison motions and two matched seeds (712046, 712047). A separate eight-motion calibration subset was selected before evaluation; scales were calibrated to measured reverse-mean budget, not physical outcomes.
- Primary checkpoints were established Arm B direct-z0 VLB-only EMA and Arm C direct-z0 VLB plus endpoint-velocity-likelihood EMA, both 101k-update checkpoints. SHA-256: B `9eb626d6697d16d602737338d5267185ad015f42b5ded2d051c180d5e3147419`; C `f7588cb6ebe1879820527fd429b23c68e4f2435d52d421cd63435f5755eba706`.
- Comparisons reused initial latent noise, DDPM transition noise, text, lengths, and MAR remasking randomness. Conditions were paired by seed and motion. Source-cluster bootstrap intervals are reported for paired physical and semantic contrasts. No physical outcomes were used to calibrate scales.
- Generation/evaluation ran on GPU 1 (A6000) with the project's CUDA-enabled Python environment; no other workload was stopped. Final reanalysis/packaging was CPU-only. Generation arrays and detailed evaluator caches remain in `/disk4/jaehoon/MARDM/analysis/cfg_causal_intervention/` because of their size.

## Phase A: corrected historical budget

For direct x0 prediction, `d_t = ẑ0c−ẑ0u`, `ẑ0(w)=ẑ0c+(w−1)d_t`, and `Δμ_t = a_t(w−1)d_t`, where `a_t` is `posterior_mean_coef1`. Recalculation uses the 50-step cosine schedule and maps reverse index 0 to training-array index 49. It obtains `a49 = 0.03113283632546369` (highest noise) and `a0 = 1.0` (lowest noise).

Relative to constant CFG 2.75 on Arm C scheduling results:

| Schedule | Original realized budget | Corrected reverse-mean budget |
|---|---:|---:|
| Constant 2.75 | 100% | 100% |
| Increasing DDPM | 76.5% | 113.9% |
| Decreasing DDPM | 122.0% | 87.6% |
| Limited DDPM | 90.1% | 79.7% |

Increasing guidance puts about 63.1% of corrected budget in the final third of reverse diffusion; decreasing and limited schedules put about 11.7% and 13.0% there. Across eight schedule-condition means, corrected budget correlations are stronger than old unweighted displacement for contact speed, low-frequency drift and jitter in both arms. Descriptive only: the effective sample is eight conditions (seeds are repeated), and each schedule follows a different trajectory. The local magnitude sum excludes vector cancellation and downstream denoising response.

Reanalysis records nominal grid budget, nominal selected-token exposure, original realized displacement, corrected displacement, selected-token events/resampling multiplier, interval totals and per-MAR totals. Historical stage summaries aggregate selected tokens and do not preserve per-motion selected-token counts, so token exposure cannot be fully adjusted at motion level. Details are in `experiments/from_scratch/diagnostics/cfg_causal_intervention/corrected_budget_reanalysis.json.gz`.

## Phase B: interventions

### B1: MAR=1 stage isolation

CFG=1 is the reference. Comparators include constant CFG 2.75 and 4.5, constant and early/middle/late windows with equal nominal budgets, and constant and stage windows calibrated to approximately equal reverse-mean budget. Fixed-panel achieved stage budgets were within roughly 9–10% of target; achieved values are reported in `causal_intervention_results.json.gz`. Nominal-window scales were capped at 4.5 to avoid extreme equality forcing.

Relative to the equal-nominal constant comparator, the equal-nominal early window reduced high-frequency jitter by 0.0366 cm in B (paired 95% CI −0.0713 to −0.0022) and 0.0407 cm in C (−0.0756 to −0.0071), with no clear contact-speed or near-ground-speed penalty. The middle window raised contact speed by 2.71 cm/s (0.99, 4.70) in B and 2.75 (0.99, 4.78) in C, and low-frequency drift by 1.98 (0.48, 3.48) and 1.71 (0.26, 3.18) cm/s. Under reverse-mean matching, middle versus constant raised contact speed by 2.96 (1.29, 4.96) and 2.99 (1.28, 5.01) cm/s; low-frequency drift increased by 1.56 (0.03, 2.94) in B and 1.57 (−0.03, 3.17) in C. This points to stage-specific effects beyond total local displacement, though matching is approximate and trajectories diverge.

The late window under equal nominal budget increased geometric near-ground speed by 0.0405 m/s (0.0065, 0.0781) in B and 0.0420 (0.0103, 0.0770) in C versus its constant comparator. Root–foot cancellation fell by 0.0257 (−0.0449, −0.0073) and 0.0275 (−0.0463, −0.0096), alongside reduced root travel/speed and semantic alignment. This is consistent with an amplitude/travel tradeoff, not improved physical coordination. Under reverse-mean matching, the cancellation reduction persisted, but contact-speed contrasts were not significant. Results include FID, CLIP alignment, R-precision, diversity, root/swing speed, joint acceleration, penetration and contact coverage; B6 labels are learned proxies.

MAR=1 absolute motion metrics are substantially worse than MAR=18. Interpret paired contrasts only within MAR=1; do not compare absolute values across MAR as a CFG effect.

### B2: one-step counterfactual propagation

At reverse indices 8, 24 and 41, conditional-only and additional-guidance branches share the exact same saved current latent state and all later stochastic draws. Measured immediate mean displacement matches the corrected recorder (ratio about 1.0000000). Final latent RMS response per unit actual mean-budget was 0.00348 at index 8, 0.00223 at 24 and 0.00082 at 41; decoded joint RMS response per unit budget was about 0.0045 m, 0.0042 m and 0.0020 m. Early/high-noise changes propagate more strongly per unit local displacement. Contact jitter increased at index 8 by 0.0296 cm (0.0084, 0.0535) for B and 0.0268 (0.0020, 0.0557) for C. Drift and derived root–foot cancellation effects were small or uncertain. This single-step, one-MAR local branch establishes propagation sensitivity, not a full schedule response.

The root-relative foot response direction was only weakly anti-parallel to root response (cosine around −0.2 to −0.3); the proxy does not show strong coherent destruction of coordination. It does not measure guidance against a validated physical Jacobian, leaving direction unresolved.

### B3: restore MAR=18

A calibrated late-DDPM window was applied in MAR iterations 0–5 or 12–17. Relative to CFG=1, late-MAR application increased contact speed by 0.91 cm/s (0.59, 1.23) in B and 1.01 (0.70, 1.37) in C; jitter increased by 0.0268 cm (0.0126, 0.0419) and 0.0243 (0.0110, 0.0392). Early-MAR effects were smaller and mostly uncertain. Late versus early MAR contact-speed difference was 0.54 (0.07, 1.03) in B and 0.44 (−0.05, 0.99) in C; jitter differences were unresolved. This supports a modest MAR-dependent interaction, not a universal ordering.

## Hypothesis assessment

| Explanation | Assessment | Evidence |
|---|---|---|
| Total reverse-mean displacement magnitude | **Supported as better accounting; weakened as a complete mechanism.** | Corrected budgets reverse the old schedule ranking and correlate better with slip at schedule level, but matched local budgets still produce distinct outcomes. |
| Stage-specific sensitivity | **Supported.** | Middle vs constant matched-budget windows increase contact speed/drift; local branching shows larger final response per unit displacement at high noise. |
| Guidance direction disrupts physical coordination | **Unresolved.** | Weak root/foot response alignment proxy; no validated physical-direction/Jacobian test. |
| Propagation through later denoising | **Supported.** | Same-state branching shows stage-dependent final response despite matched downstream noise. |
| MAR-dependent interactions | **Partially supported.** | Late-MAR guidance raises contact speed more than early-MAR guidance; not consistent across every metric or arm. |

These observations align with prior CFG-origin and projected-guidance audits: CFG degrades physical metrics in original and physics-supervised models; APG direction components were weak/inconsistent; intermediate noisy physical estimates were unreliable. Those findings did not identify a mechanism. Prior scheduling tests found no robust physical gain from dynamic schedules and some FID benefit from limited DDPM guidance. This work introduces no new guidance method.

## Smallest justified next intervention

Run a preregistered paired **single-transition directional decomposition** at one high-noise and one middle-noise state: hold `||Δμ||` fixed while comparing native CFG direction with projections onto root-translation and root-relative-foot response subspaces estimated from finite differences of final decoded motion. Start at MAR=1, then repeat only the best-powered contrast at MAR=18. This directly tests direction/coordination while retaining the supported stage/propagation mechanism. Do not deploy an APG/Jacobian projection before this test.

## Limitations and artifacts

The fixed panel is modest and development-only; intervals are source-cluster paired bootstraps, not independent-frame intervals. Equal-budget stages match aggregate norms approximately while direction and state trajectories differ. One-step branching is local. B6 contact classes are learned proxies; geometry-based near-ground metrics depend on a floor threshold. Phase A has aggregate-only historical statistics. FID is seed-level; per-motion intervals are supplied for alignment and matching. No training was launched.

- Machine-readable reanalysis and paired results: `experiments/from_scratch/diagnostics/cfg_causal_intervention/`
- Figures: `figures/physical_semantic_tradeoffs.png`, `figures/intervention_response_by_stage.png`, `figures/local_counterfactual_propagation.png`
- Scripts: `experiments/from_scratch/scripts/run_cfg_causal_interventions.py`, `evaluate_cfg_causal_interventions.py`, `recalculate_cfg_reverse_mean_budgets.py`
- Generation arrays and detailed evaluator cache: `/disk4/jaehoon/MARDM/analysis/cfg_causal_intervention/` (external result volume, not committed because large).
