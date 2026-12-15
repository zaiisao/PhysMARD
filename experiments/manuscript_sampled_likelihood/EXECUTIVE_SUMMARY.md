# Executive summary

**Decision: do not continue Arms B or C. Keep the matched native A/P0 generator.** The original Eq. 51 implementation, per-update gradient cap, and truncated K=3 sampled estimator were implemented and validated. Training remained stable through +1000, but neither estimator produced evidence of better root–foot coordination in actual generation.

All three generation screens used paired 8-motion/two-seed panels with raw and EMA checkpoints. At +1000 posterior-conditioned EMA, B and C reduced fixed sticking speed relative to A by 0.178 and 0.243 m/s. Root travel simultaneously fell by 0.963 and 1.291 m, swing-foot speed fell by 0.395 and 0.603 m/s, and airborne occupancy fell by 5.7 and 8.9 percentage points. The root–foot cancellation-efficiency differences were −0.031 [−0.077, +0.002] for B and −0.018 [−0.104, +0.070] for C. Root, relative-foot, and world-foot movement energies all declined. These outcomes indicate movement suppression rather than improved coordination.

The +300 screen showed an emerging version of the same pattern. The text-prior route showed larger sticking-speed reductions alongside strong decreases in root travel, swing/air-foot speed, and airborne occupancy. CLIP changes were unresolved in the small panel. The +100 effects were smaller and did not show a resolved sticking-speed benefit. C was more suppressive than B at +300/+1000, without a reliable cancellation advantage.

The sampled-motion objective did **not** demonstrate a transfer advantage over the matched one-step objective. C reduced sticking speed further than B, but also reduced root travel and swing motion further. The bounded gradient-budget policy kept weighted physics gradients at or below 10% of native gradients and prevented instability. This controlled gradient scale, yet did not eliminate the physical likelihood's movement-suppression incentive. Velocity was dominant in preflight attribution, though the combined training arms do not isolate the free/sliding velocity terms from height or pitch.

The 32-motion held-out denoising analysis found no gained contact-plan utilization for B or C. Correct plans beat shifted/disabled plans in high-noise all-mask contexts for all arms, but this advantage did not grow under physical training. Partial-mask reconstruction was slightly worse for B/C. No +3000 continuation or larger generation expansion was warranted under the movement-preservation stopping rule. Results are screening evidence from a small generation panel, not a definitive quality or semantic-equivalence claim.

**Answers to the campaign questions**

1. Normalized sticking supervision is not part of this experiment. The original Eq. 51 likelihood lowered its residual but did not improve demonstrated physical coordination.
2. Sampled-trajectory supervision did not outperform one-step supervision in selective final-motion behavior.
3. The generated motions are consistent with zero-centered velocity components contributing to motion suppression, but the campaign did not isolate these components with separate training arms.
4. The capped gradient budget improved optimization stability, not physical selectivity.
5. Velocity dominated the bounded preflight. Component complementarity remains unresolved because Eq. 51 components were not separately trained.
6. The effect persisted under text-prior conditioning as movement reduction, not as a demonstrated coordination benefit.
7. Neither B nor C merits further training.

Training logs, checkpoint hashes, per-motion records, paired intervals, and manifests are in this directory. Checkpoints and generated arrays remain at the external paths recorded in `CONFIG.json` and the manifests.
