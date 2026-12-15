# Reversible P0 native-versus-Eq.51 update

## Protocol

At P0 update 5,000, the saved trainable raw weights and their matching AdamW moments were restored on the EMA S2-B backbone plus the raw conditioner. The probe replayed the exact next 16-example training batch using the saved order/cursor and RNG, including the P3 geometry/contact draw. It computed native and original Eq.51 gradients separately on the same all-mask clean-estimate path. Two one-step AdamW candidates were then applied from identical parameters and optimizer state. The auxiliary gradient was scaled to 5% of the native Euclidean gradient norm for this diagnostic. Parameter values, optimizer moments, and RNG were restored and checked. No persistent update or checkpoint was made.

The physical term used the existing Eq.51 height, pitch, and transition velocity residuals with uniform measurement reduction. The one-step inverse posterior-variance weighting was intentionally omitted because this probe asks for a bounded actual-update response, not a coefficient reproduction of the historical Eq.111 run. The coefficient is an analysis scaling and is not proposed for training.

## Results

The native gradient norm was `0.02114`; the unit-coefficient Eq.51 gradient norm was `36,827`, or `1.742 million` times the native norm. A coefficient of `2.8705e-8` yielded the intended 5.00% weighted gradient norm. With the inherited AdamW moments, the native parameter displacement was `0.06329`; native plus the bounded physics term displaced parameters by `0.06306`. The incremental parameter displacement attributable to adding Eq.51 was `0.000982`, equal to `1.55%` of the native update norm. The combined and native AdamW displacement cosine was `0.999886`, while the physics/native raw gradient cosine was `0.165`.

With the same batch, masks, timesteps, and stochastic draws replayed after each candidate, Eq.51 rose from `7,688.45` at initialization to `7,732.82` after the native update. The combined update yielded `7,726.05`, a `6.77` lower residual than the matched native-only update, but still `37.60` above the initial residual. The combined change relative to native-only was small across height (`−1.14`), pitch (`−0.45`), and velocity (`−5.17`) residual components, compared with their respective baselines around 1,711, 364, and 5,614. Native reconstruction loss changed by less than `4e-5` between candidate updates.

## Interpretation limits

This demonstrates that a very large unweighted measurement gradient does not imply a similarly large incremental AdamW displacement under the saved optimizer state. At this one batch and one 5% Euclidean gradient budget, the physical increment slightly offsets the native update's Eq.51 worsening. It does not return the residual below its starting value, establish held-out generalization, show improved generated motion, or isolate which Eq.51 component is the cause. The P0 state is a contact-conditioned model and this remains a single-step mechanistic probe.

The prior E2 reversible AdamW audit remains the broader optimizer reference, but it used a different direct-z0 checkpoint and objective. Its findings are complementary historical evidence, not a matched control for this P0 probe.

## Existing held-out P0 update evidence

The completed gated-likelihood diagnostics already include a separate P0 raw AdamW update and native MAR=18, CFG=4.5 response on eight disjoint intervention-holdout sources. These results are extracted without rerunning them under `results/gated_update_reconciliation/`. B used inverse posterior-variance weighting, while sampled estimator C used uniform weighting, so their magnitudes are not a clean estimator-only comparison.

Relative to the matched native-only update, B's full Eq.51 candidate reduced fixed-path sticking speed by `0.0111 m/s` (95% source-bootstrap interval `[-0.0295, -0.00016]`) and root travel by `0.0314 m` (`[-0.0855, -0.00125]`). Airborne fraction fell by `0.00676` (`[-0.0134, -0.00142]`). Cancellation change was uncertain (`+0.0148`, interval `[-0.00065, +0.0436]`), and swing-speed change was imprecise (`+0.103`, five measurable sources, interval `[-0.0159, +0.3264]`). This is compatible with movement suppression and does not establish improved coordination.

For C, sticking speed changed by `−0.00219 m/s` (`[-0.00404, -0.00049]`), root travel by `−0.0104 m` (`[-0.0338, +0.00594]`), airborne fraction by `−0.00318` (`[-0.00655, -0.00064]`), and penetration depth increased by `0.0000715 m` (`[0.0000313, 0.0001157]`). Cancellation and swing-speed responses were unresolved. The small panel and unequal estimator weighting prevent a claim that C is superior. The results do show that contact-speed reduction alone is not enough to infer physical improvement.

## Files

- `reversible_p0_adamw_probe.py` reconstructs and runs the bounded probe.
- `results/reversible_p0_adamw/summary.json` contains gradients, update magnitudes, parameter names, stream IDs, and same-draw objective responses.
- `results/reversible_p0_adamw/REPORT.md` gives a concise numerical summary.
- `reconcile_existing_gated_updates.py` extracts existing P0 B/C update outcomes into `results/gated_update_reconciliation/`.
