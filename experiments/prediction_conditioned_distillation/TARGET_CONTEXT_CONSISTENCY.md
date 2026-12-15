# Context consistency of prediction-conditioned correction targets

## Decision question

The nearest prior studies are N27 through N29. They show negative absolute recovery under sustained training, source-only recovery that does not transfer, and native/target gradients that oppose each other after training. This test asks whether one motion's oracle correction direction is stable across distinct MAR masks and diffusion noise contexts. The held-fixed variables are the motion crop, caption, P3 geometry draw, and P3 contact path. If the directions were stable, target averaging could be considered as a training-target denoising method. If averaging failed to retain the physical effect, it should not be used to resolve the measured training conflict.

## Method

The frozen P0 EMA denoiser and AE produced four independent stochastic contexts for each of eight train sources and eight disjoint validation sources. Every context used the existing smooth fixed-intent support-point projection. Diffusion masks, timesteps, noise, and model stochastic draws varied. P3 geometry and contact states remained fixed per source. No model gradients, optimizer steps, checkpoint updates, or test-set access occurred.

Pairwise target cosine was computed only on the intersection of valid latent tokens selected in both contexts. The primary summary keeps pairs with at least four common tokens, then averages within each source motion. Confidence intervals use 20,000 source-motion bootstrap resamples. The secondary transfer test constructed a leave-one-draw-out mean correction for each source and applied it only to the currently selected tokens. Both the individual-context correction and the leave-one-out correction were decoded through the same frozen AE and scored with the same fixed support path.

## Results

The correction direction was only moderately repeatable across stochastic contexts. Mean per-source pairwise cosine was `0.201` on training sources, source-bootstrap 95% CI `[0.044, 0.388]`, and `0.279` on validation sources, CI `[0.103, 0.463]`. This includes 36 training and 44 validation context pairs with at least four overlapping selected tokens. Individual motions ranged from near-zero or negative agreement to roughly `0.7–0.8`. The median per-motion coefficient of variation of correction-target norm was `0.46` on training sources and `0.42` on validation sources.

An individual context's own target reduced decoded fixed-path support speed by `0.0525 m/s` on training sources, CI `[0.0299, 0.0752]`, and `0.0579 m/s` on validation sources, CI `[0.0389, 0.0766]`. In contrast, the leave-one-context-out average increased support speed by `0.0105 m/s` on training sources, CI `[0.0054, 0.0168]`, and `0.0188 m/s` on validation sources, CI `[0.0083, 0.0312]`. The paired difference in speed reduction, averaged per source, was `−0.0629 m/s` on training sources, CI `[−0.0890, −0.0365]`, and `−0.0767 m/s` on validation sources, CI `[−0.1068, −0.0505]`. The leave-one-out average covered at least 94.6% of selected tokens on training sources and 99.6% on validation sources, so low coverage does not explain the failure.

The leave-one-out targets also caused slightly larger root and non-contact decoded responses than the individual-context target. Across this panel those responses remained small, around 1–2 mm RMS. The primary failure is that cross-context averaging loses the fixed-path physical correction, not a large collateral displacement.

## Interpretation

The target is neither wholly random nor sufficiently context-invariant for naive averaging. Some source motions show repeatable directions, while many are weakly aligned across masks and noise draws. A source-specific average from other contexts failed the physical transfer check on every source-level mean in both splits. Therefore, averaging prediction-conditioned targets is not a justified remedy for the native/target optimization conflict.

The individual-context target still has a fixed-path one-step effect after frozen-AE decoding. That fact does not show that a shared student can learn it, that it transfers across contexts, or that it improves native generation. No native generation was run in this gate. Combined with N27–N29, the current target lineage does not justify additional training or rollout distillation. A future candidate needs a materially different way to reconcile the physical target with the native objective and must first pass absolute disjoint-context prediction recovery.

## Reproduction and corrections

Run the target-context extraction and leave-one-context-out decode using the MARDM environment and CUDA:

```bash
python experiments/prediction_conditioned_distillation/measure_target_context_consistency.py \
  --device cuda:0 --draws 4 --output /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216/target_context_consistency_full
python experiments/prediction_conditioned_distillation/evaluate_loo_target_averaging.py \
  --device cuda:0 --input /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216/target_context_consistency_full \
  --output /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216/loo_target_averaging
python experiments/prediction_conditioned_distillation/summarize_target_context_consistency.py \
  --context /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216/target_context_consistency_full \
  --loo /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216/loo_target_averaging \
  --out /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216/loo_target_averaging/summary.json
```

Two implementation corrections were needed before the final run. The extraction logger passed `flush` to `json.dumps` instead of `print`. The transfer evaluator initially confused valid latent-token count with frame count. Both were corrected, and the completed 64-draw output was regenerated. The accepted CSV, JSON, manifest, and 14 MB compressed latent-target archive are under `results/target_context_consistency/`.
