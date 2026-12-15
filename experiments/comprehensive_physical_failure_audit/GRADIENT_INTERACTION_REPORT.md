# Native diffusion and physical-gradient interaction

## Scope and evidence

This report consolidates the matched reversible probes already completed. No persistent training was performed. The strongest optimizer-controlled evidence is the P0 raw checkpoint replay on its saved next batch and AdamW state, reported in `REVERSIBLE_UPDATE_REPORT.md`. The separate oracle-teacher interventions are in `ORACLE_CORRECTION_TRANSFER_REPORT.md`.

## Findings

- On the P0 next-batch probe, the unit Eq.51 gradient norm was about **1.74 million times** the native gradient norm. After bounding the Euclidean physical gradient to 5% of the native norm, its incremental AdamW displacement was only **1.55%** of the native update. This is direct evidence that raw gradient magnitude is a poor proxy for the actual parameter displacement under inherited AdamW moments.
- On that same source batch, native-only increased Eq.51 by 44.36 from the initial value. Adding the bounded physical increment reduced that increase to 37.60, but the resulting value remained worse than initialization. The local update therefore had a measurable but insufficient source-batch effect.
- Existing eight-source gated updates show B reducing fixed-path sticking speed by 0.0111 m/s while also reducing root travel by 0.0314 m and airborne occupancy by 0.00676. C changed sticking speed less and increased penetration by about 0.072 mm. B and C used different estimator weightings, so this is not a matched estimator comparison.
- Two correction-teacher AdamW interventions from P0 had 2.56% and 1.71% incremental displacement relative to native-only. Held-out teacher reconstruction changed negligibly or slightly worsened, and the matched small MAR18 generation screen showed no consistent physical improvement.

## Interpretation

The evidence supports **optimizer-conditioned attenuation and weak transfer**. It does not establish that the native diffusion objective is intrinsically insensitive to physics, nor that it consistently opposes amplitude suppression. The bounded P0 step mildly improved the source-batch Eq.51 response, which contradicts a claim that native and physical gradients are always antagonistic. The parameterized update did not generalize usefully in the tested correction-teacher interventions.

The campaign did not perform a fully matched multi-checkpoint gradient decomposition by module, timestep, and motion cluster. This remains incomplete. No causal claim about the native objective alone is warranted from these one-step probes.

## Decision

Do not start persistent training from the tested correction teachers. A subsequent learning pilot would first need a disjoint multi-motion reversible test in which the *actual AdamW increment* improves support speed and independent coordination metrics without suppressing root or swing motion. The current inference-space correction should remain separate from a learned-model claim.
