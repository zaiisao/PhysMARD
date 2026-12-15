# Experiment report

## Status

Bounded implementation preflight passed on `cuda:0` (NVIDIA RTX A6000). Arms B and C each completed +1000 updates on separate NVIDIA RTX A6000 devices. B took 354 seconds and C took 585 seconds. The +100 and +300 raw/EMA screens and the text-prior screen are complete. Generation used GPUs 0, 1, 2, and 3 in parallel, with GPU 1 shared with an existing workload. No training process remains active.

## Matched native control

The reusable A artifacts are under `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/coordination_sample_based_supervision_20261215/A/`. Its manifest records initializer SHA `7e8ea535…aedfa5`, the same base checkpoint, data split, matched raw P0 deltas and inherited AdamW moments, trainable names, learning rates, seed `2026121601`, batch size 4, and P0 data order/cursor. The +1000 A checkpoint SHA is `7b61d64a7b4d3563d7153025c295db746927f70d47099a8814ee0cce426975f8`. The +0/+100/+300/+1000 checkpoints are referenced rather than copied.

## Preflight results

The two-motion reversible preflight is recorded in `preflight_gpu0.json`. Native gradient norm was 0.03537. Unweighted physical gradient norms were 407.88 for B and 7.56 for C. The per-update policy selected alpha `8.67e-6` for B and `4.68e-4` for C, capping both weighted gradient ratios at 0.10. One-step and sampled gradients had low cosine with the native gradient (0.009 and 0.024). Measured incremental AdamW update norms were 0.00250 for B and 0.00231 for C, against native update norm 0.06510.

The completed-sample estimator differentiated all 41 valid tokens in the short calibration batch. Sampler forward parity error was exactly zero. Exact restoration of model parameters, EMA, optimizer state and RNG passed. The single-update held-out NLL values are recorded for implementation diagnostics and are not interpreted as causal gains.

At this calibration draw, velocity was the largest Eq. 51 component by loss and gradient norm. The free-velocity component had a small gradient in C, while sticking velocity dominated the sampled loss. These terms remain the joint manuscript likelihood. Component attribution was diagnostic only.

## Interpretation limits

This small reversible preflight only detects implementation failures and extreme conflicts. It is not an efficacy test. C differentiates only through the final three reverse transitions, and therefore approximates rather than equals a full sampled-trajectory gradient. The B/C estimator contrast also intentionally differs in timestep weighting: B follows the one-step inverse-variance convention, while C does not transfer that posterior-variance factor to a completed sample. Gradient-budget normalization is the matched optimization control.

Training curves, generation comparisons, and final conclusions will be appended at the authorized milestones.


## B training through +1000

The complete per-update record is `training_B.jsonl`; its compact aggregate is `training_B_summary.json`. The median, 95th percentile, and maximum weighted auxiliary/native gradient ratios were 0.10, 0.10, and 0.10. No batch exceeded 0.10. Median raw physical and native gradient norms were 99.20 and 0.0247, illustrating why per-update scaling was needed. Ten actual inherited-AdamW comparisons produced a median incremental update norm of 8.20e-4. The first-batch SHA matches the saved native A run (`6ff24c98…`), and the final-batch SHA also matches (`782185ba…`). The B+1000 raw/EMA checkpoint remains at the external output path in `CONFIG.json`, with SHA-256 `7f0c3931e21980b7f6c39bbd0ba8531a7aaef167983158a8e8114907403436db`.


## C training through +1000

The complete per-update record is `training_C.jsonl`; its aggregate is `training_C_summary.json`. The weighted physical/native gradient ratio had median 0.10, maximum 0.10, and no violations. Median unweighted physical and native gradient norms were 6.99 and 0.0247. Ten inherited-AdamW comparisons had median incremental displacement norm 5.57e-4. C used 65% more wall-clock time than B at equal update count (585 s versus 354 s). The full sequence of batch hashes matches B exactly, confirming paired data ordering. The C+1000 checkpoint is stored at the output root in `CONFIG.json`, SHA-256 `0b64d79e696ff62ba7d96598660c29f6ed0cb605116ad9cafe0c5766e96e7a3c`.


## +1000 paired generation and 32-motion denoising screen (preliminary)

The +1000 native screen used MAR=18, CFG=4.5, temperature 1, the same two seeds, and the same five natural/shifted/stick/slide/air plans for A, B, and C. It contains eight source motions, so all generation results remain exploratory. The per-motion CSVs and manifests are tracked here. Generated arrays remain under `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/manuscript_sampled_likelihood_20261215/evaluation/` and are linked by those manifests.

The screen shows lower fixed-path sticking speed for B and C, alongside substantial reductions in legitimate motion. For EMA, fixed sticking speed changed by B−A = −0.178 m/s (source-cluster 95% CI [−0.218, −0.129]) and C−A = −0.243 m/s [−0.324, −0.156]. Root travel simultaneously fell by −0.963 m [−1.403, −0.557] for B and −1.291 m [−1.978, −0.723] for C. Swing-foot speed fell by 0.395 m/s [0.254, 0.538] and 0.603 m/s [0.376, 0.785]. Airborne occupancy fell by 5.7 and 8.9 percentage points. The slide-minus-stick speed contrast fell from +0.063 m/s for A (CI [+0.004, +0.130]) to +0.024 for B and +0.008 for C, both with intervals including zero. The airborne-minus-stick clearance contrast remained small and unresolved. This pattern is movement suppression, not evidence of improved selective adherence. C additionally reduced sticking speed relative to B, with a −0.065 m/s difference [−0.116, −0.005], while also reducing root travel and swing.

EMA CLIP differences from A were unresolved for B (+0.015, CI [−0.009, +0.040]) and C (+0.010, [−0.044, +0.053]); matching-distance changes were also unresolved. Raw C had lower CLIP alignment than A by −0.052 [−0.118, +0.009] and worse matching distance by +2.116 [1.140, 3.230]. The eight-motion sample cannot establish semantic equivalence.

On the separate 32-motion held-out fixed-draw denoising screen, correct contact paths beat shifted and contact-disabled inputs in high-noise all-mask contexts for A, B, and C. B/C did not increase this advantage. In ordinary partial-mask contexts, correct-plan MSE was slightly worse than A for both B and C, raw and EMA. High-noise all-mask B/C versus A differences included zero. The machine-readable paired results are in `heldout_reconstruction_summary.json`.

A component decomposition computed from the saved generated trajectories also shows lower movement energy throughout, rather than stronger root–foot cancellation. For EMA natural-plan outputs, mean root-velocity energy was 0.302 for A, 0.133 for B, and 0.086 for C. Relative-foot energy was 0.970, 0.492, and 0.362, respectively, while world-foot energy was 1.151, 0.564, and 0.400. Cancellation efficiency was 0.175 for A, 0.144 for B, and 0.156 for C. Relative to A, the B cancellation-efficiency change was −0.031 [−0.077, +0.002], and C was −0.018 [−0.104, +0.070]. These intervals do not support improved cancellation. Component energies and the error identity are included per motion in the CSVs.

The observed generation reductions are not a basis to continue training. They are associated with lower root travel, swing speed, airborne occupancy, and temporal pose variation. The +300 screen independently shows the same suppression pattern. EMA fixed sticking speed changed by B−A = −0.064 m/s [−0.120, −0.024] and C−A = −0.104 [−0.150, −0.065], while root travel changed by −0.320 m [−0.590, −0.119] and −0.441 m [−0.688, −0.225]. Cancellation-efficiency changes were small and unresolved for B (+0.010, [−0.003, +0.024]) and C (+0.009, [−0.006, +0.024]). Thus the intermediate checkpoint also reduces movement without a demonstrated coordination gain. The text-prior check is complete and summarized below. No +3000 continuation was justified.


## Training plots and checkpoint provenance

`training_curves.png` accompanies the complete update logs and is generated by `plot_training.py`. `checkpoint_manifest.json` records all available P0 and A/B/C milestone checkpoint hashes and sizes. Checkpoints and generated motion arrays remain external under the disk4 paths.


## Final +100 checkpoint and text-prior screens

The matched +100 raw/EMA screen has 8 source motions, 2 seeds, and the same five plans as the +1000 screen. At +100, effects were small. EMA sticking-speed changes were −0.010 m/s for B−A (95% CI [−0.028, +0.007]) and −0.016 for C−A [−0.030, +0.001]. Root travel changed by −0.070 m [−0.110, −0.031] and −0.086 m [−0.163, −0.021]. Contact-speed changes were not resolved, while the root-travel changes were already downward. This milestone provides no evidence for selective contact adherence.

The fitted text-conditioned deployment-prior screen used the same 8-motion/two-seed panel and native MAR=18, CFG=4.5 sampling. With EMA weights, B−A fixed sticking speed was −0.205 m/s [−0.266, −0.134], and C−A was −0.260 [−0.356, −0.159]. These reductions coincided with root-travel decreases of −0.935 m [−1.319, −0.551] and −1.234 m [−1.830, −0.656], air-foot speed decreases of −0.221 [−0.336, −0.113] and −0.287 m/s [−0.454, −0.109], and lower airborne occupancy. CLIP changes were −0.015 for both arms with intervals spanning zero. Root–foot cancellation efficiency did not improve. C−B reduced sticking speed by −0.054 m/s [−0.125, +0.006] while reducing root travel by an additional −0.299 m [−0.553, −0.076]. The text-prior route therefore reproduces the broad movement-suppression pattern and supplies no evidence of a selective physical benefit.

## Final interpretation and decision

1. **Transfer through sampled supervision.** C reduced the optimized physical residual in training, but its generated-motion changes were no more selective than B. At +1000, C reduced fixed sticking speed by 0.065 m/s relative to B while also reducing root travel by 0.327 m and swing-foot speed by 0.208 m/s. The paired intervals support stronger movement reduction, not improved coordination.
2. **Coordination versus suppression.** Neither B nor C improved the root–foot cancellation measure. At +1000 all root, relative-foot, and world-foot velocity energies fell substantially. Cancellation-efficiency changes relative to A included zero. The apparent sticking-speed gains are therefore explained by global and local movement reduction in this panel.
3. **Likelihood incentive.** The physical likelihood's velocity contribution had the largest loss and gradient in the bounded preflight, and both one-step and sampled supervision produced broad reductions in root and limb movement. This is consistent with the manuscript velocity residuals, including zero-centered free/sliding components, contributing to suppression. The campaign did not train component-ablation arms, so it cannot isolate the sliding/free terms as the sole cause.
4. **Gradient budget.** The per-update cap prevented weighted auxiliary gradients from exceeding 10% of native gradients, with no numerical failures. It improved optimization control relative to uncontrolled historical weighting, but did not remove the objective's motion-suppression incentive.
5. **Component interaction.** Height and pitch were retained exactly as specified. Velocity dominated the small preflight attribution. Because components were not separately ablated during training, complementarity or conflict among them remains unidentified.
6. **Conditioning route.** The text-prior outputs retained the same movement-suppression signature. CLIP differences were unresolved in this small panel. This does not establish semantic preservation or a deployment-prior advantage.
7. **Further training.** Stop at +1000. The predeclared movement guardrails fail, with large root travel, swing-speed, and airborne-occupancy decreases at +300 and +1000, and stronger suppression under text-prior sampling. Do not continue B or C or select them as a new baseline. Retain the matched native A/P0 generator.

The +100 and +300 generation samples are screening panels, not confirmation studies. No FID claim is made. Paired per-motion CSVs and source-motion-cluster bootstrap summaries are stored in this directory. Generated motion arrays, manifests, and checkpoint files remain on server storage at the paths documented in `CONFIG.json` and the external evaluation manifests.
