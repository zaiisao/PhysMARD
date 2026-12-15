# Support-pivot diagnostic — interim result

## Scope

A bounded GPU diagnostic constructs five 64-frame HumanML3D-style RIC trajectories using fixed left/right SMPL support geometry and prescribed B6/P3 states: flat stance, heel lift, forefoot pivot, toe-tip pivot, and toe-transition push-off. It evaluates B6's historical measurement compatibility, the P3 posterior compatibility, and Eq. 51's separate height, pitch, and support-velocity residuals. It repeats scoring after the frozen AE encode/decode round trip. It is an intentionally synthetic semantic test, not a human-motion evaluation.

## Verified result

For the designed sticking intervals, selected-support horizontal speed is below 8e-7 m/s while the ankle moves 5.0 cm in the forefoot pivot, 5.7 cm in heel lift, and 9.3 cm in toe-tip pivot. The toe joint also moves in the toe-tip pivot. The fixed-support velocity likelihood and its direct angle gradient are effectively zero for these pivots. Component likelihood parity is exact to numerical precision, and the historical B6 state-to-support map is pad for states 0–4 and toe tip for 5–6.

The non-flat pitch term does penalize these rotations. In the synthetic input, Eq. 51 pitch residuals are 70.5 (heel-lift sequence), 63.9 (forefoot pivot), and 38.3 (toe pivot), while the B6 direct pitch gradients have norms 29–30 and point against the increasing-angle direction. P3's pitch gradients are also finite and point against the tested pivot-angle direction. Thus the velocity factor itself permits pivoting, while the separate pitch factor can pull the same motion toward its learned non-flat pitch mean. This supports a targeted likelihood-design concern. It does not establish that the calibrated pitch term is wrong for all non-flat contacts or that it explains generated-motion failures.

The frozen AE round trip adds support-point velocity of about 0.07–0.09 m/s in these synthetic sequences and raises several physical residuals. This confirms a measurable representation contribution for this deliberately simple motion. It does not establish that the AE is the dominant source of overall PhysMARD error.

## Artifact and compatibility notes

The saved B6 checkpoint is a historical nine-input-feature artifact. The current inference loader expects a different five-feature model and cannot load it. The diagnostic therefore imports the exact historical implementation at source commit `b87b2bdf6af961ac8eec5ed476af36d4842dc161`, permits only three known obsolete checkpoint metadata keys, and asserts that no model parameters are missing. No production model code or checkpoint was changed.

The synthetic fixture initially used left-foot geometry on both feet and had shape/alignment mistakes. These were corrected before accepting results. Runtime assertions now verify exact factor parity, state/support mapping, selected-point stationarity, and movement of the non-support ankle during pivots.

## Limitations

- Five synthetic motions, one chosen geometry mean per side, and fixed known states. No posterior uncertainty or state reassignment is tested here.
- The AE result uses the same fixed contact paths and geometry, so it measures representation distortion without re-inference.
- No claims yet about gradient transfer into denoiser parameters, real generated motions, optimizer response, or the full campaign hypotheses.
- Eq. 51 reports sums of standardized squared residuals, whereas B6/P3 measurement compatibility reports Gaussian log-density terms including normalization constants. Their magnitudes are not directly comparable.

## Files

- `synthetic_support_pivot_audit.py`
- `results/synthetic_support_pivots/components.csv`
- `results/synthetic_support_pivots/gradients.csv`
- `results/synthetic_support_pivots/manifest.json`
- `results/synthetic_support_pivots/synthetic_motions.npz`
