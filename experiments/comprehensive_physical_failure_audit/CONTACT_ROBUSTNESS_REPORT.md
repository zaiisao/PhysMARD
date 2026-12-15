# Contact posterior robustness to motion corruption

## Evidence

The accepted P3 validation probe uses 32 source motions, recorded and frozen-AE routes, two common-random-number geometry draws, and fixed corruption definitions. Under a 0.15 m/s rigid root drift, inferred sticking-transition probability fell by 0.368 and sliding rose by 0.256, while fixed-reference support speed rose by 0.125 m/s. A 30 mm rigid lift increased airborne probability by 0.058. These are observations of the saved P3 posterior, not proof of misclassification: the posterior can rationally reinterpret observed sliding or lift as a different contact state.

The corrected-indexing posterior refit measurably changes geometry encoding and modestly attenuates stick-to-slide reassignment, but the qualitative reassignment persists. The refit is short and has compressed geometry uncertainty, so it is not a validated replacement. P3 descends from a source fit with a confirmed cross-batch path-log-probability indexing defect. The downstream causal effect of that defect remains unresolved.

The exact fixed-geometry P3 state-marginalized score has a weaker gradient toward the clean reference after sustained drift than the same score with baseline state weights held fixed: recovery-cosine difference −0.107 (95% CI −0.145 to −0.074). The finite corruption penalty is 179.5 nats lower under state reassignment for this perturbation. For high-frequency root jitter the cosine difference is small (−0.0118). This supports the concern that state reassignment can absorb part of an intended sticking violation, while not establishing that the inferred states are wrong for the corrupted observations.

## Suitability as corrective supervision

The posterior is informative about how the observed motion changes under corruption, but its state-marginalized likelihood is not automatically an intent-preserving correction target. Corrective use should keep prescribed or reference state paths fixed during evaluation and report re-inferred states separately. No additional posterior retraining is justified until a longer matched corrected fit demonstrates stable calibration and downstream benefit.

## Geometry-draw gradient reliability

The 32-source, eight-draw GT/AE gradient-reliability probe found high alignment across independent samples from the frozen posterior geometry encoder. Mean pairwise cosine was `0.99277` for GT and `0.98957` for AE, with split-half cosines `0.99836` and `0.99794`, respectively. Fixed-posterior-marginal and exact state-marginal gradients at each draw's base point were numerically collinear (mean cosine above `0.9999999`). Their float32 relative L2 difference averaged `0.000345` (GT) and `0.000306` (AE), with maxima below `0.0022`; the focused float64 identity regression passes at `1e-10`.

Thus geometry-sample variation is unlikely to randomize the local measurement-gradient direction in this panel. This does not validate P3 calibration or contact intent, and it does not test gradients through geometry inference. See `results/p3_geometry_gradient_reliability/`.
