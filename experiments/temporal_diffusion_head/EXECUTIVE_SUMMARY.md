# Executive summary

## Status

The authorized 1,000-update experiment is complete for both matched adapter
arms. No training beyond +1,000 was run. The full +1,000 native-generation
grid (64 motions, two seeds, MAR 1/18, CFG 1/4.5, raw and EMA), semantic
evaluation, B6 scoring and independent geometry scoring are complete.

## Current evidence

- The frozen pretrained model is function-preserving at adapter initialization
  to numerical precision. T0 and T1 have 124,803 and 125,248 parameters,
  respectively (0.36% difference).
- Both adapters reduce held-out epsilon-prediction MSE from 0.03839 at the
  shared initializer to about 0.0237–0.0240 at +1,000. T0 is slightly better
  than T1; the difference is small.
- T1 learns measurable local input-token to output-token dependence by +100,
  increasing through +1,000, with support confined to offsets ±2. Its
  neighboring-token response remains tiny beside same-token response.
- On the completed +300 native panel, T0 and T1 have nearly identical
  B6-independent foot speed, jitter, root travel and pose amplitude. At this
  milestone, MAR 18 provides a much larger physical improvement than either
  learned adapter under MAR 1.
- At +1,000, MAR=1 near-floor speed is 0.5790 m/s for the base and 0.5771 for
  both T0 and T1; HF jitter rises slightly for both. T1 versus T0 changes
  near-floor speed by +0.00001 m/s (95% CI −0.00469 to +0.00384) and jitter
  by +0.000112 m RMS (CI +0.000004 to +0.000224). Its small cancellation
  proxy gain is B6-dependent; the B6 support-speed CI includes zero.
- Raw T1 is better than raw T0 on some MAR=1 metrics, but does not improve
  near-floor speed significantly versus the original base, and its jitter
  remains significantly higher than the base. The raw/EMA pattern differs.
- At MAR=18, both adapters lower jitter but also reduce root travel by about
  7% and have worse small-panel semantic summaries. T0 and T1 are nearly
  indistinguishable.
- The +1,000 small-panel semantic metrics do not show a consistent T1 advantage
  over the parameter-matched T0 control. FID is noisy at 64 motions.

## Decision

The 1,000-update run does not support continuing the same T1 design directly
to 3,000 updates. The adapter is numerically healthy and learns a small local
coupling, but that coupling has not produced a broad native-generation benefit
over T0. This does not disprove temporal communication as a broader hypothesis;
it indicates that this zero-initialized bottleneck adapter and 1,000-update
objective are insufficient evidence for it.

See [the full report](TEMPORAL_DIFFUSION_HEAD_REPORT.md) for the final +1,000
paired physical results, confidence intervals, limitations and reproduction
details.
