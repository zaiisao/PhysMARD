# Native sampler correction survival

## Question and design

This inference-only intervention asks whether a bounded, fixed-intent support-point correction to a complete MAR clean estimate survives the remaining native MAR/DDPM sampling path. It does not test learning or claim gradients through discrete reveal decisions.

For each validation motion and seed, native MAR=18, CFG=4.5, temperature=1 generation was run with the unchanged `forward_with_CFG`/DDPM path. At MAR boundaries 4, 9, and 14, the current state had an x0 estimate for every valid token. A smooth fixed-intent left flat-stick support correction was AE-encoded and applied only to tokens that remain revealed at the next MAR step. Python, NumPy, CPU Torch, and CUDA RNG states were restored before each continuation, matching downstream stochastic draws to the untouched baseline. The baseline generation and instrumented full forward path agreed exactly (`max abs = 0`).

The correction search used the existing 9-point interpolation grid and rejected candidates exceeding 5 mm root/non-contact RMS, 10 mm maximum leg-bone change, or failing to lower fixed-path support speed by at least 5%. These thresholds define a guarded inference operator. The selected support-speed metric also participates in candidate selection, so the accepted-only effects are selection-conditioned.

The expanded panel comprised 16 validation source motions, stratified across stationary, walking, running, jumping, and dancing, with two seeds and three MAR stages (96 paired branches). The first five-motion one-seed screen is preserved at `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/offline_oracle_support_20261216/sampler_correction_survival/`. Checkpoint, condition, panel, device, and sampler provenance are in `results/sampler_correction_survival/manifest.json`.

## Results

The local guardrails accepted 29 of 96 stage branches (30.2%). Acceptance was concentrated late in MAR: 1/32 at stage 4, 10/32 at stage 9, and 18/32 at stage 14. For accepted branches, immediate fixed-path support speed fell by a mean 14.8% overall, with stage-specific accepted means of 5.9%, 9.6%, and 18.2%.

Terminal support-speed change is intervention minus matched native continuation, so negative values indicate lower measured speed. Averaging all attempted branches, including guardrail no-ops, the mean terminal change was **−0.0113 m/s** with source-motion cluster-bootstrap 95% CI **[−0.0169, −0.0064]**. The source-averaged terminal change was negative for 12/16 motions. By injection stage:

| MAR stage | Accepted | Mean terminal support-speed change | Source-cluster 95% CI |
|---:|---:|---:|---:|
| 4 | 1/32 | +0.00003 m/s | [0.00000, 0.00010] |
| 9 | 10/32 | −0.00771 m/s | [−0.01408, −0.00261] |
| 14 | 18/32 | −0.02612 m/s | [−0.03742, −0.01567] |

The accepted-only median correction-retention ratio was −0.06 at stage 4 (one case), 1.02 at stage 9, and 1.03 at stage 14. Ratios above one mean terminal measured benefit exceeded the immediate measured reduction under the script's ratio definition. This can reflect downstream amplification and differences between an intermediate estimate and final output. It should not be read as an unbiased fraction of physical correction retained.

The two seeds showed the same late-stage direction. Mean terminal speed deltas at stages 9 and 14 were −0.0047 and −0.0216 m/s for seed 2026121618, and −0.0107 and −0.0306 m/s for seed 2026121619. At stage 4 there was one accepted case, and it did not retain its local benefit.

Across all attempted branches, root-travel change was +0.00134 m (95% CI [−0.00135, +0.00406]), while swing-speed change was −0.00628 m/s (95% CI [−0.00973, −0.00336]). Mean penetration-depth change was −0.016 mm. Thus this small screen does not show measurable root-travel change, but it does show a small swing-speed decrease. It does not establish that the correction is free of movement suppression. The full per-case changes in root travel, swing speed, pose amplitude, and penetration are retained in the CSV and motion arrays.

## Interpretation

1. The result closes the prior gap about whether any correction can be inserted at a valid native MAR boundary and propagated through later sampling. It can. Native baseline parity is exact and continuation uses the matched random stream.
2. Corrections at the earliest tested boundary were rarely accepted and showed no average terminal benefit. Mid and late corrections were more often accepted and reduced the terminal fixed-path support-speed proxy on average. The effect is strongest at the last tested boundary, consistent with less remaining sampler opportunity to overwrite the correction.
3. Since accepted candidates were selected using the same fixed-path support-speed measure, this is a mechanistic transfer result, not independent confirmation of physical improvement. Generated motion was not scored against a separate contact annotation, and 16 sources are a screening panel.
4. The modest swing-speed decrease is a guardrail warning. Root travel did not shift detectably, but preservation is not proved by a nonsignificant estimate. Follow-up validation should use a disjoint source panel and independent geometric measures before this is treated as a deployment policy.

No training, checkpoint modification, posterior refitting, sampler change, or test-split access occurred. The experiment branches at a completed clean estimate and applies a bounded inference intervention. It does not show that the denoiser learned the correction or that a differentiable gradient through the full sampler exists.

## Reproduction and files

Run from the repository root with the MARDM environment:

```bash
python experiments/comprehensive_physical_failure_audit/sampler_correction_survival.py \
  --device cuda:0 --motions 16 --seeds 2026121618 2026121619 \
  --stages 3 8 13 --output /disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/offline_oracle_support_20261216/sampler_correction_survival_panel16
python experiments/comprehensive_physical_failure_audit/summarize_sampler_correction_survival.py \
  --input /disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/offline_oracle_support_20261216/sampler_correction_survival_panel16 \
  --output experiments/comprehensive_physical_failure_audit/results/sampler_correction_survival
```

The compact numerical bundle and `motions.npz` are under `results/sampler_correction_survival/`. The full 9.6 MB NPZ is committed with this diagnostic for reproducibility.
