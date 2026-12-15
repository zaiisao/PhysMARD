# Oracle correction transfer — interim result

## Decision in brief

A fixed-intent, support-point correction is mechanically effective in coordinate space and partially representable through the frozen AE. On a 10-output latent trust-region screen, a decoded interpolation satisfying root/non-contact RMS ≤5 mm and max bone-length change ≤10 mm reduced fixed-path support speed by 23.1% on average. However, two reversible P0 parameter updates, one using that corrected latent as a target and one using a decoded output-space teacher, did not transfer a useful correction to disjoint motions or matched MAR=18 generation. This is a promising inference-space mechanism and a failed one-step denoiser-transfer gate. No persistent training was launched.

## Closest tested approaches and novelty

The closest registry entries are N05 (Arm E coordinate corrections and failed transfer), N09 (independent support-anchor objective rejected), N17 (component coupling), N19 (support-point/pivot semantics), and N21 (posterior indexing correction). The new mechanism is different from unconstrained coordinate correction and whole-foot stationarity. It fixes the saved geometry `g` and discrete contact path `s`, constrains only persistent transitions sharing the same anatomical support point, solves a minimum-change horizontal correction field with temporal continuity through non-sticking phases, and uses exact two-link IK. It applies no zero-velocity penalty during sliding or airborne motion, performs no state reassignment, and does not alter the likelihood. The smooth field and exact IK make pivot-compatible coordinate corrections possible while maintaining root and unrelated joints. The remaining distinction is whether the model can learn or reproduce that correction.

## Evidence by stage

### Synthetic motions

Five known-geometry controls cover flat stance, heel lift, forefoot pivot, toe pivot, and toe-transition push-off. The intended support point is stationary to at most `1.0e-7 m/s` while non-support landmarks move. The projection changed valid examples by no more than `6.9e-6 m`. After an artificial local slip, mean support speed fell from `0.00802 m/s` to numerical zero. Root and unrelated joints were unchanged and maximum bone-length change was `2.2e-16 m`. This validates the coordinate oracle on constructed cases, not its performance on generated distributions.

### Recorded and corrupted motions

With one fixed P3 `g,s` draw per each of 31 held-out validation sources, coordinate-space correction reduced support speed from `0.02427` to `0.00019 m/s` on GT, from `0.03391` to `0.00082 m/s` after AE round trip, and from `0.03651` to `0.00029 m/s` after a local 3 cm slip corruption. These are oracle results under inherited P3 labels. Root and unrelated joints were fixed, and IK preserved segment lengths. They do not validate posterior-state correctness or remove the need to score AE effects separately.

### Existing generated motions

The initial per-episode re-anchoring solver is rejected. Although its support-speed reduction looked large, restarting the correction at contact exits produced high-frequency discontinuities, with a mean boundary reset of `14.1 cm` and a worst reset of `1.32 m`. It is retained only as a documented failure.

The revised continuity-regularized QP (`rho=20`) was applied to 40 existing P0 EMA outputs representing 23 source IDs, 34 source/seed pairs, and natural, shifted, stick, slide, and air plans. Across 23 source clusters, mean fixed-path support speed fell from `0.584 m/s` (95% cluster-bootstrap CI `[0.443, 0.728]`) to `0.305 m/s` (`[0.217, 0.397]`), a 52.4% reduction (`[44.2%, 61.2%]`). Root, unrelated joints, and bone lengths were unchanged by construction. Free-phase support-point speed changed by `0.079 m/s` (`[0.043, 0.126]`), so this correction is temporally smooth but not isolated to sticking phases. Mean endpoint translation was `4.85 cm`; the mean per-motion 95th percentile correction velocity was `0.89 m/s`, and the largest correction velocity was `8.49 m/s`. These outliers warrant trust limits.

Increasing temporal continuity regularization to `rho=200` reduced free-phase speed change to `0.0214 m/s` (`[0.0113, 0.0339]`) and the p95 correction velocity to `0.531 m/s` (`[0.395, 0.683]`), while still reducing fixed-path support speed by 42.0% (`[31.0%, 53.9%]`). This is a useful smoothness/constraint-strength tradeoff, not a parameter sweep for selection. Neither coordinate variant yet reports full independent quality or semantic outcomes.

### Frozen AE latent feasibility

On 10 existing generated examples from eight source IDs and five plan types, a line search along the AE-encoded `rho=20` teacher selected the largest decoded interpolation obeying root/non-contact RMS ≤5 mm and max bone-length change ≤10 mm. All ten examples had a nonzero feasible interpolation; the source-cluster mean selected fraction of the full encoded teacher was 0.539 (`95% CI [0.281, 0.805]`). Cluster-averaged support-speed reduction was 22.3% (`[8.3%, 42.5%]`), with mean max bone change 7.2 mm (`[4.8, 9.0]`), root RMS 1.19 mm (`[0.68, 1.69]`), and non-contact RMS 1.26 mm (`[0.76, 1.79]`). This is direct evidence that a useful, preservation-bounded correction can exist in the frozen AE latent space for some examples, while the small-panel interval includes modest effects. It is not evidence of a denoiser or sampler response, and only eight source clusters make the interval broad.

### Reversible denoiser update — latent teacher

One actual AdamW update compared native-only and native-plus-correction-distillation from identical P0 raw trainable weights, saved AdamW moments, and RNG. Four generated motion IDs supplied calibration targets and four disjoint IDs were held out. The auxiliary gradient was `0.995×` the native gradient before scaling and was capped at 5%; the resulting incremental AdamW displacement was only 2.56% of the native update. On held-out all-mask high-noise predictions, teacher latent MSE was `0.076583` before update, `0.076439` after native-only, and `0.076436` after the candidate. The auxiliary increment therefore added only `3.5e-6` MSE improvement relative to native-only. Fixed-intent support speed was `0.42250`, `0.42397`, and `0.42397 m/s`, respectively. The matched single-seed, four-motion MAR=18 / CFG=4.5 generation screen had no consistent improvement. Parameters and optimizer state were restored exactly.

### Reversible denoiser update — output-space teacher

The second update directly differentiated decoded world-space joint errors to a feasible latent-teacher motion, with the leg/foot group and root/non-contact group scored separately. The weighted auxiliary gradient was also capped at 5%. Its incremental AdamW displacement was 1.71% of the native update. Held-out decoded world-joint teacher RMSE was `0.30985 m` before update, `0.30845 m` after native-only, and `0.30877 m` after the candidate. Fixed-intent support speed was `0.42250`, `0.42397`, and `0.42391 m/s`. Relative to native-only the auxiliary update changed neither result meaningfully, and the teacher RMSE slightly worsened. The same four-motion MAR=18 / CFG=4.5 screen had mixed per-motion changes and no consistent benefit. This direct output-space teacher also fails the one-step transfer gate. No denoiser weights were saved.

## Interpretation and ranked remedies

1. **Best-supported local mechanism: fixed-intent smooth support-point projection with anatomical reachability and latent trust limits.** It improves the intended support metric in synthetic, GT, generated-coordinate, and a small AE-latent screen while preserving root and unrelated joints by construction. It is not yet validated as a production inference correction because correction magnitudes can be high and whole-motion quality metrics are outstanding.
2. **Next model-learning candidate: do not start training from the current one-step teachers.** Both latent and output-space targets failed to improve held-out/generation behavior beyond a native-only update. The auxiliary AdamW increments were only 1.7–2.6% of native displacement despite 5% Euclidean gradient budgets. This confirms that the measured gradient ratio did not imply a useful optimizer-space response. A matched training pilot is not justified by these reversible results.
3. **Posterior correction: relevant but insufficient.** The corrected short fit changes calibration and slightly attenuates stick-to-slide reassignment, but does not remove it and is not a validated replacement. It cannot explain the failure of the fixed-intent coordinate/latent oracle.

The earliest lost stage is the reversible parameter update: a feasible correction survives AE encoding and decoding under bounded output changes, but a single shared denoiser update does not reproduce it on held-out motions. This points to denoiser parameter coupling, objective/optimizer alignment, and weak cross-example signal as unresolved causes. Because the parameter intervention is only one update and eight source clusters, it cannot distinguish lack of learnability from insufficient update budget.

## Recommended next action

Do not launch persistent training yet. First expand the inference-space latent trust-region test to a broader existing generated panel and score independent movement, penetration, bone geometry, and text metrics. If it retains a useful physical correction under those guardrails, preserve it as an explicit test-time candidate. Separately, if denoiser transfer remains a research requirement, the next decisive test should be a bounded multi-example output-space update with actual-AdamW displacement calibration and a disjoint source panel, starting from a teacher loss that explicitly supervises fixed support-point velocity while anchoring root, swing, upper body, and bone structure. It should not reuse unrestricted Eq.51 or the failed normalized coordination objective. Any training pilot remains gated on that improved reversible test.

## Reproduction and provenance

Run `python experiments/comprehensive_physical_failure_audit/synthetic_local_slip_oracle.py`, `oracle_gt_ae_gate.py`, `oracle_support_ik.py`, `smooth_support_projection.py`, `latent_support_projection.py`, `latent_trust_region.py`, and `reversible_oracle_distillation.py --device cuda:0` in the MARDM environment. Large inputs and checkpoints are on server storage and are recorded in each manifest. Reversible probes ran on an NVIDIA RTX A6000 and restored parameters, optimizer state, and RNG; no persistent training or checkpoint modification occurred. The target-feasibility path uses the saved P0 EMA archive for teacher construction, whereas reversible updates use P0 raw trainable parameters over its EMA backbone initialization, matching the saved optimizer state. This creates a raw/EMA source distinction that limits causal interpretation.
