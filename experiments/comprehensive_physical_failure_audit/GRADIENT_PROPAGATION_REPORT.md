# Corrective-signal propagation localization

## Trace through the system

| Stage | Evidence | Conclusion |
|---|---|---|
| World-space support point | Smooth fixed-intent QP on synthetic, recorded, and saved generated outputs | A locally useful support correction exists when `g,s` are fixed. Synthetic pivots are respected by the velocity term. |
| Root and relative-limb motion | QP fixes root and unrelated joints, uses exact two-link IK; generated-output free-phase speed still changes | Coordinate correction can preserve global motion by construction, but smooth carry changes non-contact phases. |
| Physical feature representation | Root integration and heading make world support velocity depend on root and local RIC channels | Feature-level physical gradients are coupled even when the measured residual is support-local. |
| Frozen AE | 10-output and 320-output latent trust-region tests | Part of the coordinate correction is decoder-realizable under root/noncontact and bone limits. The full target is not always feasible. |
| Denoiser clean prediction | Latent/output teacher one-step AdamW probes | No meaningful held-out transfer was established. This is the earliest measured failure in the learning path. |
| Shared parameters / native generation | Same-step small paired generation screen after reversible updates | No consistent generation benefit. This does not establish impossibility after longer training. |
| Subsequent native sampler steps | Matched-RNG correction injection at complete MAR boundaries, replacing only tokens that remain revealed | Late-stage fixed-path support-speed effects survive native continuation on a 16-source/two-seed screen; early-stage effects are near zero. This is not evidence of learned correction or full-sampler gradients. |

## Quantitative localization

The smooth coordinate-space QP reduced fixed-path support speed from 0.584 to 0.305 m/s on 23 source clusters (52.4%, CI 44.2–61.2%). The AE-latent trust-region result on 320 saved posterior-conditioned outputs reduced speed by 27.3% (CI 18.9–36.4%) while meeting root/noncontact RMS ≤5 mm and max leg-bone change ≤10 mm; 83 selections were no-ops and 55 were unchanged or worse. A guarded fallback replay retains 216/320 cases with at least 5% measured support-speed reduction and returns the rest to baseline. The accepted correction changes swing and free-phase measures slightly, so it is not perfectly localized.

The two reversible shared-denoiser corrections produced incremental AdamW displacements of only 2.56% and 1.71% of native update displacement and did not improve held-out or matched generation results. These results locate a transfer bottleneck at the *tested one-step shared-parameter update*. They do not identify whether the cause is update size, cross-example gradient conflict, parameter coupling, or an insufficiently informative teacher.

## Decision

The frozen AE is not an absolute feasibility barrier, but it attenuates and constrains the oracle target. The strongest supported correction is currently an inference-time operation on completed posterior-conditioned outputs. A learned correction remains unproven. The new MAR-boundary intervention shows that bounded late corrections can affect terminal samples, although the same fixed-path support metric selects and scores the correction and a small swing-speed decrease is present. No full Jacobian construction or long training is justified by the current evidence. See `SAMPLER_CORRECTION_SURVIVAL_REPORT.md`.
