# Exact-context fit

The diagnostic completed on CUDA GPU 0 (RTX A6000) with the requested 100 steps. The model parameters were restored afterward. The fixed-context archive remains on server storage beside these CSVs and is excluded from Git. No compatibility changes were needed.

## Findings

- **Exact-context capacity is supported on sources.** Single-first recovery was 0.99999 on its fitted first replica. Shared-exact recovery across all 16 source replicas was 0.98424, or 0.97456 weighted by target energy. The corresponding held-out recovery was −0.49084. Source memorization provides little evidence of generalization.
- **Broadcasting loses useful correction detail on sources.** On the 12 non-first source replicas, shared-exact recovery was 0.9847 versus 0.7681 for shared-broadcast. Speed gains were 0.05014 versus 0.00644 m/s. The recovery difference varied by motion from 0.0025 to 0.7878 and was largest for M_000230. The first-replica target had mean cosine 0.868 to non-first source oracle corrections and 0.676 on validation. Held-out non-first recovery was −0.5054 for exact and −0.3754 for broadcast, so an exact-target generalization advantage is unsupported.
- **Competition with the native objective is supported for this fit.** Shared-exact source recovery was 0.984, versus −23.518 for native plus exact and −39.232 for native only. Source speed gain was 0.04814 m/s for shared exact and 0.04094 for native plus exact. Native plus exact also moved roots 25.8 mm RMS and non-contact coordinates 27.3 mm RMS, compared with 0.90 and 0.98 mm for shared exact. Its mean maximum bone change was 13.77 mm versus 2.40 mm. The native target moves predictions far from the small physical target. The joint fit used weight 0.2917 and plain MSE here. This does not establish an unavoidable conflict at other weights or with other optimizers.
- **Uniform gradient opposition is unsupported.** The four initial native/auxiliary gradient cosines were 0.208, −0.089, −0.007 and 0.058. Weighted auxiliary/native gradient norm ratios ranged from 0.0085 to 0.323. These are per-motion initial gradients on the selected parameters, and do not characterize the full optimization path.

At step 100, parameter L2 displacements were 0.160 for single-first, 0.818 for shared-first, 0.956 for shared-broadcast, 1.139 for shared-exact, 4.582 for native only, 4.113 for native plus broadcast and 4.116 for native plus exact. These AdamW fits have no common displacement cap.

## Scope

Four training motions were selected for feasible first-replica corrections. Four validation motions were unfiltered. Each motion has four independently noised replicas. All 32 targets were feasible in this run. Replicas share a motion and cannot be treated as independent samples. The motion-level range above conveys the limited precision of the broadcast comparison. Validation is a small fixed panel, with no test split or sampler rollout evaluation.

The physical target uses fixed contact intent and the captured context. Recovery compares squared latent error with the frozen prediction's target displacement. Physical gains use fixed-intent support speed. CSV summaries include root and non-contact displacement, bone change and free-phase speed change. Validation native-plus-exact recovery was −9.289 and native-plus-broadcast was −9.234. The physical gains were 0.01223 and 0.01206 m/s against an oracle gain of 0.17988 m/s.

The smallest next test for generalization would evaluate the saved fixed-context setup on more disjoint motions and noise seeds. To isolate native competition, compare matched-displacement source fits at the existing weight and inspect gradient alignment during fitting. Neither follow-up was run.
