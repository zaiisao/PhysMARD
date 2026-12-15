# Reversible P0 AdamW probe

This bounded probe resumed the P0 step-5000 training stream for its next 16-example batch, then compared native-only and native-plus-Eq.51 gradients through the original frozen AE. Both AdamW transitions began from identical saved P0 parameters and moments. Parameters, optimizer state, and RNG were restored after the comparison. No checkpoint was written.

- Device: NVIDIA RTX A6000
- P0 update: 5000
- Native gradient norm: 0.0211424
- Unweighted Eq.51 gradient norm: 36827.5 (1.74e+06x native)
- Auxiliary coefficient for 5% gradient budget: 2.87046e-08
- Realized weighted gradient ratio: 5.000%
- Native AdamW update norm: 0.0632878
- Combined AdamW update norm: 0.0630621
- Incremental auxiliary AdamW displacement: 0.000981618 (1.551% of native update)
- Gradient cosine, Eq.51 vs native: 0.1650
- Native vs combined AdamW update cosine: 0.999886

The 5% cap is an analysis normalization, not a trained likelihood coefficient. The result is limited to one source batch and does not establish held-out or generated-motion benefit.
