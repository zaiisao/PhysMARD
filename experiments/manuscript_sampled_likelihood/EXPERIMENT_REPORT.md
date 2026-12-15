# Experiment report

## Status

Bounded implementation preflight passed on `cuda:0` (NVIDIA RTX A6000). Arms B and C each completed +1000 updates on separate NVIDIA RTX A6000 devices. B took 354 seconds and C took 585 seconds. The +100 raw/EMA screen is running on GPU 3, while +1000 screening is running on GPUs 0 and 2. No generation conclusion is available yet.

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
