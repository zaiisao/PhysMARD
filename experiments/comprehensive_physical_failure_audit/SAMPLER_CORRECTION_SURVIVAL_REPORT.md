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

## Disjoint-source and independent-geometry follow-up

A second screen used 20 validation source IDs excluded from the earlier 32-source latent-trust-region evaluation, with four sources in each of the five movement categories, two new seeds, and the same three MAR boundaries (120 matched branches). Source exclusion canonicalized optional leading `M` prefixes. A duplicate canonical ID in the initial selection was found and replaced with a new dance source before aggregating results. The final selected source IDs and exclusions are recorded in `results/sampler_correction_survival_disjoint/panel_selection.json`. Native-vs-instrumented parity again had maximum absolute difference zero. The unchanged local correction rule accepted 22/120 branches.

Alongside the fixed-state support metric, the saved world joints were scored by a contact-state-independent geometric measure. For each of the six support landmarks (three per foot), a transition contributes when that landmark is within 5 cm of the floor at both endpoints. P3 geometry is held fixed, but no discrete contact-state labels or B6 probabilities enter this measure. It is reported over the full sequence and separately inside the requested interval for each foot.

Across all branches, mean fixed-path support-speed change was `−0.00590 m/s` (source-cluster 95% CI `[−0.00910, −0.00296]`). State-independent near-ground support speed changed by `−0.00274 m/s` (`[−0.00515, −0.00060]`), about `−0.6%` relative to the 0.464 m/s baseline mean. In the requested left-foot interval it changed by `−0.00487 m/s` (`[−0.00759, −0.00237]`), about `−1.0%` of the 0.497 m/s baseline. The right-foot interval change was `−0.00232 m/s` with CI crossing zero (`[−0.00662, +0.00115]`). The fixed-state score and geometric speed therefore agree directionally on this panel, with the target-interval geometric effect around 1%.

Root travel changed by `+0.00315 m` (`[−0.00067, +0.00923]`) from a 3.29 m mean. Whole-motion swing speed changed by `−0.00258 m/s` (`[−0.00461, −0.00090]`) from 0.933 m/s, about 0.28%. Pose-amplitude change was not resolved. Mean penetration depth decreased by about `0.044 mm` (`[−0.111, −0.0017]` mm), a very small geometric change. The late-stage effects were larger: at MAR stage 14, target-interval near-ground speed changed by `−0.01152 m/s` (`[−0.01859, −0.00564]`), while swing speed changed by `−0.00695 m/s` (`[−0.01125, −0.00322]`) and root travel by `+0.00337 m` (`[−0.00108, +0.00815]`). Both seeds showed lower target fixed-path and near-ground speeds, with swing speed also lower.

This disjoint-source result supports a modest, localized near-ground speed reduction from late corrections, but some response is also visible in the opposite-foot interval and swing speed. It rules against explaining the entire target-foot change as a B6/contact-label artifact, while leaving residual movement-coupling concerns. The screen still uses the per-motion support objective to select an inference correction, and all sources come from the same established validation panel. It is not a test-set result, a fully independent benchmark, or evidence of learned improvement. Full records and generated arrays are in `results/sampler_correction_survival_disjoint/`.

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

The first compact numerical bundle and `motions.npz` are under `results/sampler_correction_survival/`. The disjoint-source archive and geometric scores are under `results/sampler_correction_survival_disjoint/`. The full compressed paired motion archives are committed with this diagnostic for reproducibility.

The final disjoint panel can be regenerated with these exact source indices and seeds:

```bash
python experiments/comprehensive_physical_failure_audit/sampler_correction_survival.py \
  --device cuda:0 --panel-indices 1 4 12 18 35 69 80 88 94 139 149 152 172 176 179 190 225 241 243 247 \
  --seeds 2026121620 2026121621 --stages 3 8 13 \
  --output /disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/offline_oracle_support_20261216/sampler_correction_survival_disjoint
python experiments/comprehensive_physical_failure_audit/summarize_sampler_correction_survival.py \
  --input /disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/offline_oracle_support_20261216/sampler_correction_survival_disjoint \
  --output experiments/comprehensive_physical_failure_audit/results/sampler_correction_survival_disjoint
python experiments/comprehensive_physical_failure_audit/score_sampler_correction_motion_arrays.py \
  --input experiments/comprehensive_physical_failure_audit/results/sampler_correction_survival_disjoint \
  --output experiments/comprehensive_physical_failure_audit/results/sampler_correction_survival_disjoint
```
