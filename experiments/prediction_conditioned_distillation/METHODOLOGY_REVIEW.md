# Methodology review and continuation decision

## Closest completed experiment and unanswered question

The closest completed work is this branch's matched A/B/C 1,000-update campaign, including same-source/new-context recovery and native MAR=18 evaluation. The remaining question is whether a rollout-based or branch-aware continuation is justified after the prediction-conditioned target showed a small relative advantage but negative absolute recovery and no reliable native physical improvement.

The experimental variable for a future on-policy continuation would be whether target recovery is supervised at student-visited sampler states rather than the current teacher-visited one-step denoising contexts. That variable is distinct from the present campaign. However, current fixed-context validation recovery is negative for every arm and the native-generation gate is unresolved or negative, so a rollout objective would add sampler-state complexity before establishing that the correction target is learnable on held-out predictions. It is therefore not run here.

## Literature methods checked

### Correction Training for Diffusion Models

The paper trains a corrector on predictions produced by a frozen base model and supervises against the same clean target. It can apply the corrector repeatedly during sampling, then distill its refinements back into the base model. This supports prediction-conditioned inputs as a way to reduce the training/inference state mismatch. Our Arm C differs in two important ways. It constructs a physical-oracle target with fixed support intent, and it fine-tunes the diffusion generator directly instead of first fitting a separately evaluated corrector. Since this direct student did not show positive absolute fixed-context recovery, the paper's corrector-first pathway is a plausible distinct hypothesis, but adopting it now would introduce an inference-time component and would not satisfy the current native-student success criterion without a later successful distillation stage.

### Integration Matters: Rollout-Based Training for Constrained Diffusion Models

This method differentiates a constraint objective through a fixed numerical denoising rollout so training includes sampler-visited states and integration effects. It is relevant to the reported one-step-to-generation transfer concern. It does not by itself resolve the current failure: the present physical target has not produced positive absolute held-out prediction recovery, and its terminal correction can alter movement in ways that are not physically selective. The necessary gate for adapting rollout training would be evidence that the target is locally learnable and improves held-out corrected predictions under preserved motion constraints. That evidence is not present, so no rollout training is started.

### On Distillation of Guided Diffusion Models

This work distills the composed conditional/unconditional guided prediction into a single model, then optionally performs progressive sampler-step distillation. Its purpose is reducing guidance inference cost. It does not establish a physical correction loss or address our observed oracle-target recovery failure. It is not a direct next method for this campaign.

### Rethinking Classifier-Free Guidance in On-Policy Diffusion Distillation

This work identifies an under-identification risk when matching only CFG-composed predictions and proposes branch-aware matching to preserve the conditional branch and guidance direction. This would matter if the current student were trained against a CFG-composed physical target while its conditional and unconditional branches shifted oppositely. The present campaign has not measured that failure signature, and its negative absolute recovery already occurs in the paired fixed-context objective. A branch-aware intervention is therefore not justified by current evidence.

## Decision

The +1,000 campaign shows a modest relative ordering in favor of Arm C over A/B, but correction recovery remains negative on both seen source IDs under new contexts and disjoint validation IDs. No reliable physical gain appears in posterior-conditioned native generation. Text-only raw changes include reduced root travel and swing speed, consistent with movement attenuation rather than selective correction. The exact training contexts were not archived, so exact in-batch memorization is unresolved. This limitation does not justify simply extending training: a positive fixed-context recovery signal and a native physical effect are both absent.

Do not continue to on-policy rollout, CFG-branch distillation, or another persistent training arm on the present evidence. A future test should first preserve exact training contexts and measure target recovery on those contexts and on held-out sources with fixed motion-preservation diagnostics. Proceed to rollout-based distillation only if source target fitting is demonstrably positive and held-out prediction recovery indicates the correction is compatible across examples. This is a stop decision for this campaign, not proof that rollout-based physical distillation cannot work.

### Follow-up source-fit gate completed

The subsequent `SOURCE_FIT_DIAGNOSTIC.md` repeats two newly generated, immutable training contexts from eight optimizer-history source IDs for 300 updates, with a matched native-only control. This still does not reconstruct the original historical stochastic batches. The native-plus-correction arm's target recovery remains negative and its native and correction gradients become nearly antiparallel. A 100-update auxiliary-only access control shows a small, statistically unresolved positive EMA source-context recovery, but held-out recovery remains negative. This suggests that the target is locally reachable for some seen contexts when native reconstruction is removed, while transfer and objective compatibility remain unsolved. The result strengthens the decision against immediate rollout training because the fixed correction has not demonstrated held-out prediction recovery.

## References

- Ahn et al., [Correction Training for Diffusion Models](https://arxiv.org/abs/2610.14136).
- Liang et al., [Integration Matters: Rollout-Based Training for Constrained Diffusion Models](https://arxiv.org/abs/2607.14398).
- Meng et al., [On Distillation of Guided Diffusion Models](https://arxiv.org/abs/2210.03142).
- Li et al., [Rethinking Classifier-Free Guidance in On-Policy Diffusion Distillation](https://arxiv.org/abs/2607.24731), with the [project page](https://rethinking-cfg-opd.github.io/).
