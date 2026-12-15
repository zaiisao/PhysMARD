# Direct contact-gradient field — interim analysis

## Purpose and boundary

This report extends the synthetic support-pivot study with fixed-geometry, fixed-state measurement gradients on existing P0 EMA generated motions. It reuses the saved posterior-conditioned archive rather than generating motions. Conditions are the 32 saved source IDs, two seeds, and the `stick`, `slide`, and `air` plans (192 examples total). The saved plan states and geometry are prescribed conditioning records, not verified ground-truth contacts. Gradients are through the denormalized 67D physical feature sequence and canonical `recover_from_ric`; B6, P3, and AE/model parameters are frozen. No optimizer step is taken.

The analysis separately evaluates the historical B6 learned Gaussian emission, manuscript P3's fixed-geometry/state Gaussian compatibility, and Eq. 51's squared standardized residual sums. Gaussian log densities include normalization constants, while Eq. 51 here is the residual sum used by the generator and lacks those constants. Their objective values and gradient magnitudes are therefore not directly comparable across formulations.

## Input validity and implementation checks

- The saved `generated_physical` array is already in denormalized physical feature units. Canonical recovery matches stored world joints to maximum absolute error `1.67e-6 m` over valid frames. Padded frames are excluded and replaced by the last valid feature frame before compatibility evaluation because the historical emission forms geometry before applying length masks.
- The root-plus-relative world velocity identity is verified to maximum absolute error `1.43e-6 m/s`.
- Historical B6 weights have a nine-channel geometry-context encoder. The current five-channel loader is incompatible. This audit loads the exact historical model implementation from commit `b87b2bdf6af961ac8eec5ed476af36d4842dc161` and asserts the expected support map `[pad,pad,pad,pad,pad,toe-tip,toe-tip]`.
- Exact enumeration tests pass for the current P3 HMM log partition, node and edge marginals, FFBS sampling frequencies, and paired batch path log probabilities (2 tests, CPU, 1.79 seconds).

## Findings

The fixed-path support-velocity and Eq. 51 velocity gradients are nonzero through the motion representation on generated examples. In the sequence-summed Eq. 51 velocity component, the mean gradient norms across plans were about 2.31e5–2.58e5. The root-horizontal-feature contribution was about 1.77e5–2.03e5 and the two ankle/toe feature groups contributed about 1.63e5–1.82e5 combined. Root-heading features also received appreciable velocity gradients. The non-foot local-joint feature gradient was zero to numerical precision for these coordinate-local compatibility terms. This confirms an important distinction: the likelihood acts only on support geometry in world coordinates, but the native root-integrated RIC recovery creates direct gradient paths into root translation and heading features.

The state-conditioned `stick` plan examples had mean fixed-path sticking speed around `0.548 m/s`; the corresponding `slide` and `air` plan groups were around `0.518` and `0.520 m/s` on transitions still labeled sticking elsewhere in the saved sequence. The source objective's cancellation ratio was about `0.81–0.84` across plan groups, where one indicates little cancellation. These are descriptive properties of this saved conditioned panel, not contact-classifier accuracy or evidence that plan states are true labels.

The height and pitch gradients have near-zero horizontal-root translation gradients, as expected from translation invariance. Pitch gradients flow into root heading and foot-local features. Velocity gradients distribute across integrated root channels and foot-local channels. Raw magnitudes depend on sequence-summed reductions, likelihood scale, feature units, and motion length. They should not be interpreted as cross-model optimization pressure without the corresponding optimizer preconditioning and update measurements.

## Interpretation

The direct contact model does contain a measurable motion-gradient signal, but the velocity component is not intrinsically local to the limb after composition with the root-integrating RIC map. The frozen path comparison cannot determine whether a gradient is corrective for the generated motion because its state path is only the prescribed condition. Nor does it show how a shared denoiser parameter update reallocates that signal. The synthetic pivot result is sharper for one local semantic fact: a fixed support point has effectively zero sticking-speed penalty during rotation, while the separate non-flat pitch factor opposes the tested pivot angles.

The contact model is therefore not shown to be the sole bottleneck. This experiment supports a coupled diagnosis involving contact measurement objectives and the representation's root/limb parameterization. The AE round trip visibly adds error in synthetic inputs, but existing 128-motion target-feasibility results show it is only one contributor and do not support making it the dominant explanation.

## Exact state-marginalized P3 gradient comparison

An additional paired 32-motion analysis evaluates the exact P3 seven-state log-partition likelihood at fixed baseline q-mean geometry, alongside the expected emission NLL under baseline posterior marginals. This is a measurement likelihood over derived support height, pitch, and velocity features, not a density over the full 67D motion. Unlike the fixed-marginal score, the log-partition score allows state reassignment as motion is corrupted. Geometry is held fixed in both, isolating state reassignment without changing geometry.

At the clean reference, directional derivatives agree to numerical precision, as expected from the posterior-marginal gradient identity. At the corrupted point, reassignment weakens descent toward the known reference. For 0.15 m/s root drift, recovery cosine was `0.731` under exact state marginalization versus `0.838` with baseline state weights fixed. The paired difference was `−0.107` with 95% source-bootstrap interval `[-0.145, -0.074]`. The marginal score's finite corruption penalty was lower by `179.5` nats (`[-226.3, -137.3]`) for the same measurement reduction. For 5 mm, 3 Hz root jitter, the recovery-cosine difference was only `−0.0118` (`[-0.0198, -0.0051]`). Thus state reassignment can absorb a meaningful fraction of a large sustained-slip signal, while its effect is small for this high-frequency perturbation.

This does not mean the posterior's reassignment is incorrect for observed motion. It means the exact marginalized likelihood is less useful as an intended-contact correction signal when observed slip can be explained as a slide state. P3's source-fit ancestry issue remains relevant, and geometry-posterior integration is not included here. Results and paired bootstrap contrasts are under `results/p3_marginal_landscape/`.

## Reliability across posterior geometry draws

To distinguish unstable geometry-sampling noise from downstream transfer failures, 32 of the same validation sources were evaluated as recorded GT and frozen-AE reconstructions. For each route, eight independent reparameterized geometry draws were sampled from the frozen P3 `q(g|x)` encoder. The contact prior and physical input were fixed for each draw, and gradients were measured with respect to denormalized RIC features. Both fixed baseline state-marginal and exact state-marginal measurement scores were evaluated. No denoiser or AE parameter gradient was taken.

Across GT geometry draws, mean pairwise gradient cosine was `0.99277` (source-bootstrap 95% CI `[0.98942, 0.99537]`) and split-half cosine was `0.99836` (`[0.99765, 0.99892]`). The gradient-norm coefficient of variation averaged `0.01110`. AE reconstructions were also consistent, with pairwise cosine `0.98957` (`[0.97902, 0.99629]`), split-half cosine `0.99794` (`[0.99600, 0.99910]`), and norm CV `0.01535`. Fixed-marginal and exact-state gradients at the same posterior base point had cosine above `0.9999999`; their float32 relative L2 discrepancy averaged `3.45e-4` for GT and `3.06e-4` for AE. A small number of draws reached about `0.0022` relative L2, consistent with finite-precision accumulation in the long chain. A direct float64 gradient-identity regression passes at `1e-10` tolerance.

This bounded evidence makes posterior geometry-draw variance an unlikely primary explanation for the observed direction on these examples. It does not establish that the gradient is correctly targeted, that q(g|x) is calibrated, that geometry-posterior gradients should be propagated, or that a shared denoiser update generalizes. The high draw-to-draw alignment is compatible with objective mismatch and optimizer/network transfer limitations remaining the main unresolved stages. Per-draw, per-motion and source-bootstrap outputs are in `results/p3_geometry_gradient_reliability/`.

## Remaining work

Posterior state marginalization has now been tested exactly at fixed q-mean geometry. Full geometry-posterior integration, gradients through the live variational geometry encoder, and posterior robustness across additional corruptions remain open. Reversible denoiser updates and native sampler propagation are partly covered by existing gated-likelihood and Arm E artifacts and still need final historical reconciliation.

## Reproduction

```bash
CUDA_VISIBLE_DEVICES=0 /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u experiments/comprehensive_physical_failure_audit/contact_gradient_field.py --device cuda:0
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python experiments/comprehensive_physical_failure_audit/summarize_contact_gradients.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -m pytest -q experiments/comprehensive_physical_failure_audit/tests/test_contact_chain_enumeration.py
CUDA_VISIBLE_DEVICES=0 /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u experiments/comprehensive_physical_failure_audit/p3_geometry_gradient_reliability.py --device cuda:0 --motions 32 --draws 8 --bootstrap 5000
```
