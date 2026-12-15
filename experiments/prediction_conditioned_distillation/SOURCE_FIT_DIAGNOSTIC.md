# Fixed-context source-fit and target-accessibility diagnostic

## Why this gate was run

The completed A/B/C 1,000-update campaign showed negative absolute correction recovery on source IDs under newly sampled contexts and no reliable physical gain in native generation. Its exact optimizer contexts were not archived, so poor same-source/new-context recovery did not establish whether a shared denoiser could fit a fixed correction target. The distinguishing variable here is repeated optimization on two immutable contexts drawn from eight source IDs that appeared in the saved optimizer history, versus evaluation on eight canonically disjoint validation sources. A native-only arm, native-plus-target arm, and a short auxiliary-only access control separate native-objective conflict from target reachability. The auxiliary-only control is diagnostic, not a candidate model.

## Setup

- Initializer: unchanged P0 checkpoint at update 5,000, SHA-256 `7e8ea535cfe99a590c067ef38d442152690488ccd620bf1063040967a3aedfa5`.
- Trainable subset, frozen AE/P3/text infrastructure, and direct-xstart model match the sustained distillation campaign.
- Eight train source IDs were spread over the saved optimizer history. Their exact historical captions/crops and stochastic contexts were unavailable, so the diagnostic generated new fixed captions/crops, P3 geometry/contact states, masked-token patterns, timestep/noise draws, and oracle targets once, then held them fixed.
- Eight validation source IDs were chosen disjoint by canonical motion ID. HumanML3D test data were not accessed.
- All eight selected training targets were feasible corrections; no training no-op was present in this source-accessibility panel. One validation target was a no-op and was excluded from normalized target-recovery statistics, leaving seven paired validation sources.
- Arms A and C each ran 300 updates alternating between two fixed minibatches of four. They used the campaign AdamW settings and original distillation coefficient `0.291686683340165`. A second control ran 100 updates on the same fixed targets with the native loss omitted.
- Metrics are source-paired. The compact bootstrap uses source-motion resampling with 20,000 replicates. Because this is an eight-source diagnostic, intervals are exploratory.
- Execution used GPU 0, NVIDIA RTX A6000, MARDM PyTorch 2.2.0. All training outputs are separate from the completed 1,000-update campaign checkpoints.

## Results

### Native-plus-target training does not recover the fixed target

At initialization, EMA target recovery was effectively zero. By +100, EMA recovery on the eight repeated seen-source contexts was `−3.997` mean (`−1.799` median) for C, while the native-only control A was `−5.832` (`−2.720`). At +300, C remained negative at `−24.338` mean (`−11.525` median), and A was `−40.675` (`−19.527`). The relative ordering favors C, but both objectives move predictions far from the local oracle target. Recovery values can be large and negative when a small target correction is compared with a much larger output change, so medians and absolute motion-response metrics must accompany means.

The same pattern persisted on held-out sources. At +100, EMA recovery was `−0.373` for C and `−0.465` for A. At +300 it was `−3.335` for C and `−4.225` for A. These relative differences do not count as positive correction recovery.

### Native and correction gradients become strongly opposed

The initial frozen target gradient was not opposed to the native objective on these contexts. At P0, native/auxiliary cosine was `+0.381` on context group 0 and `+0.453` on group 1. After native-plus-target fitting, raw C cosine was `−0.959` and `−0.955` at +100, then `−0.9997` and `−0.9993` at +300. The weighted auxiliary/native gradient-norm ratio rose from `0.113–0.228` at P0 to `0.923` at +100 and approximately `1.00` at +300. The fixed target MSE increased on group 0 from `0.01059` at P0 to `0.01742` at +100 and `0.01913` at +300, while native loss fell sharply. This is direct evidence of objective conflict on these repeated contexts. It does not by itself establish whether the conflict comes from target geometry, the native reconstruction requirement, or nonlinear parameterization.

### Removing native loss exposes limited source accessibility but not held-out recovery

The 100-update auxiliary-only EMA control reached `+0.130` mean (`+0.211` median) recovery on seen contexts, with 5/8 sources positive. The paired gain over its step-zero initialization was `+0.130` with source-bootstrap 95% CI `[−0.096,+0.349]`, so the small source improvement is unresolved. On disjoint validation, recovery was `−0.249` mean and `−0.065` median, with no positive examples; its paired change from step zero was `−0.249` `[−0.492,−0.061]`.

At +100, auxiliary-only EMA recovery exceeded native-plus-target C by `+4.128` `[+1.514,+7.249]` on seen contexts, and by `+0.124` `[+0.027,+0.215]` on disjoint validation. The seen-source mean contrast is amplified by the denominator-normalized recovery statistic and does not imply useful absolute recovery. The held-out advantage is also relative: both methods remain below zero.

For seen contexts, auxiliary-only EMA output changes were smaller than C's native-plus-auxiliary changes: root response RMSE `5.9 mm` versus `23.3 mm`, and non-contact-joint response RMSE `6.2 mm` versus `26.0 mm`. The fixed-path support-speed change was `−0.0183 m/s` for auxiliary-only and `−0.0293 m/s` for C. These small-panel fixed-context measures do not establish preserved native generation quality or rule out movement suppression.

## Interpretation and decision

The shared parameterization can move modestly toward the fixed correction target when its auxiliary loss is optimized alone, but this does not generalize to the disjoint validation contexts. With the native objective retained, source recovery remains negative and the two gradients become nearly antiparallel on the fixed contexts. The evidence therefore localizes an important failure to native/physical objective conflict during optimization, together with weak cross-context transfer. It does not prove that the target is unreachable or that the observed source fit can improve free generation.

Do not continue the current distillation recipe, increase its coefficient, or advance to on-policy rollout training. That would escalate optimization pressure before resolving the measured conflict and held-out failure. The present objective does not meet the success criterion of improving uncorrected native generation. Any future candidate first needs fixed-context source recovery that is positive without large root/non-contact changes, followed by disjoint prediction recovery and matched native generation.

## Reproduction and artifacts

Two initial source-fit launches stopped before training because optimizer-history keys with caption prefixes did not literally match dataset keys. The final script maps by canonical source ID and records the mapping. The first auxiliary-only attempt also stopped before step zero on duplicate evaluator metadata; that field merge was corrected before the successful run. No incomplete run modified existing checkpoints or contributed to the accepted results.

```bash
python experiments/prediction_conditioned_distillation/fixed_context_source_fit.py \
  --device cuda:0 --source-count 8 \
  --output /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216_rerun
python experiments/prediction_conditioned_distillation/analyze_source_fit_gradients.py \
  --device cuda:0 \
  --root /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216_rerun \
  --out /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216_rerun/gradient_interaction.csv
python experiments/prediction_conditioned_distillation/fit_fixed_targets_without_native.py \
  --device cuda:0 --updates 100 \
  --root /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216_rerun \
  --out /disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216_rerun/aux_only_access
python experiments/prediction_conditioned_distillation/summarize_source_fit.py
```

Compact per-motion rows, training curves, gradient interactions, manifests, and paired source-bootstrap contrasts are under `results/fixed_context_source_fit/`. Full fixed-context tensors and 300-update checkpoints remain on `/disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216/`; paths, sizes, and hashes are recorded in `checkpoint_manifest.json`. Large checkpoints are not tracked in Git.
