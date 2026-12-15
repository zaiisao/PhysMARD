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

## Remaining work

This is not a substitute for posterior-marginalized gradients, geometry/state robustness under corruption, GT/corrupted-motion paired gradients, a reversible denoiser optimizer comparison, or gradient propagation through the native sampler. Those higher-level effects remain open in the campaign.

## Reproduction

```bash
CUDA_VISIBLE_DEVICES=0 /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u experiments/comprehensive_physical_failure_audit/contact_gradient_field.py --device cuda:0
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python experiments/comprehensive_physical_failure_audit/summarize_contact_gradients.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -m pytest -q experiments/comprehensive_physical_failure_audit/tests/test_contact_chain_enumeration.py
```
