# Reversible per-example conflict gate

## Motivation and exact comparison

N28 and N29 found strong conflict on two repeated four-example contexts. A newer per-motion screen found positive gradient cosine on 6/8 calibration motions and 8/8 validation motions under regenerated contexts. The unresolved question was whether a train-only gate could retain helpful per-motion gradients while avoiding the earlier batch conflict.

From the raw C +300 checkpoint, the diagnostic rebuilt one stochastic context per source while keeping crop, caption, P3 geometry, and contact path fixed. It accumulated native gradients across eight train examples. The unfiltered correction branch included correction gradients from every example. The gated branch included only train examples with positive per-example native/correction cosine. Both auxiliary sums used the full eight-example and full selected-token denominators, so the gate did not rescale its surviving examples upward. Three variants used identical saved C +300 AdamW moments and one actual AdamW step. The gate was chosen only from train sources. All three updates were scored on the same eight disjoint validation sources.

## Results

The train gate retained 6/8 correction gradients. Parameter-update L2 was similar across arms, at `0.06088` for native-only, `0.06169` for unfiltered, and `0.06151` for the gate. The incremental auxiliary displacement was `0.02028` for unfiltered and `0.00407` for the gate. The gated incremental direction had cosine `+0.122` with the native step, while the unfiltered increment had cosine `−0.126`.

On held-out examples, target-recovery change from the pre-update C model was `+0.0021` for native-only, `+0.0423` for unfiltered, and `+0.0103` for the gate. Unfiltered minus gated recovery was `+0.0321`, source-bootstrap 95% CI `[+0.0096,+0.0594]`. This recovery statistic is normalized by the initial target residual, so it should not be treated as physical effect size.

The actual physical response was negligible. Fixed-path support-speed changes averaged `−0.000050 m/s` for native-only, `−0.000070 m/s` for unfiltered, and `−0.000050 m/s` for the gate. Unfiltered minus gated was `−0.000021 m/s`, CI `[−0.000051,+0.000006]`. Root and non-contact response remained below 1 mm RMS in all three variants. The unfiltered update slightly reduced held-out native loss. The gate's native-loss change was close to zero.

The script verified exact restoration to the raw C +300 weights in memory with maximum parameter error `0.0`. Each optimizer branch loaded the same checkpointed moments independently. No checkpoint was written, no persistent update was made, and no native generation was run.

## Interpretation and decision

Positive per-example cosine on regenerated contexts did not yield a useful train-only gating rule. Gating sharply reduced the auxiliary displacement and weakened held-out target recovery. The unfiltered update improved a normalized recovery score slightly more, but its physical support-speed response remained far below a practically meaningful change. This closes the small conflict-gating gate. It does not support training the same objective longer or applying the gate persistently.

The discrepancy between near-opposed gradients on repeated contexts and positive per-example cosines on regenerated contexts remains attributable to stochastic context or target differences. Exact original optimizer contexts are unavailable, so the discrepancy cannot be resolved as an exact replay. The current target and optimizer variants have not improved native generated motion. Do not advance to rollout distillation.

## Reproduction and implementation notes

```bash
python experiments/prediction_conditioned_distillation/reversible_per_example_gate.py \
  --device cuda:0 \
  --output /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216/reversible_per_example_gate_v2
```

Two runs stopped before result files were accepted because the temporary driver omitted a source ID field and then used a non-union CSV field list for update summaries. Both were fixed and the final run completed. The first failed run did not modify any checkpoint. Results and the manifest are under `results/reversible_per_example_gate/`.
