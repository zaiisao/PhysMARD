# Prediction-conditioned physical distillation report

## Question and decision gate

This campaign tested whether the existing smooth fixed-intent support-point
oracle can be distilled into the native MARDM student using diverse
training-split contexts. The key distinction is between reducing a training
loss and recovering the oracle correction on fixed contexts and uncorrected
native generations.

The closest completed result is the eight-step prediction-conditioned target
fit, which improved source fit more than archived targets but generalized
poorly. The new variable was sustained shared-parameter optimization for
1,000 updates with matched native-only and uncorrected-teacher controls. This
campaign did not repeat the bounded fitting comparison.

## Initialization and training

All arms used the specified P0 checkpoint, SHA-256
`7e8ea535cfe99a590c067ef38d442152690488ccd620bf1063040967a3aedfa5`, with the
P0 EMA contact weights over the S2-B EMA backbone and raw conditioner base.
Fresh matched AdamW states were used because the inherited optimizer state
did not cover the expanded trainable subset. Trainable parameters were the
DiffMLPs network plus the supported contact pathway and conditioning head.
The AE, P3 posterior, geometry calibration, text encoder, and physical
parameters remained frozen.

All three arms used the same training split, data order, crops, contact draws,
masks, diffusion noise, and random seeds. Validation contexts were held out
from training. No test split was opened. Arm A used native direct-xstart
training. Arm B added uncorrected-teacher x0 distillation. Arm C added
prediction-conditioned smooth fixed-intent support-oracle distillation with
selected-token-only corrections and no-op targets retained.

The shared distillation coefficient was `0.291686683340165`, calibrated on a
single training batch to yield a weighted auxiliary-to-native gradient norm
ratio of 5% at initialization. It was not retuned per arm. This initial
calibration does not prove the ratio remained constant later. The run used
AdamW at `1e-5`, a 50-update warmup, betas `(0.9,0.99)`, weight decay `1e-5`,
and EMA decay `0.99`.

All arms reached +100, +300, and +1,000. Native loss at +1,000 was A `0.011786`,
B `0.011733`, and C `0.011735`. Cumulative parameter displacement was A
`4.184`, B `4.130`, and C `4.133` in the logged L2 measure. These summaries
show similar overall update scale and no gross training divergence. The
logged C distillation loss decreased from `0.000618` in the sampled updates
101–300 to `0.000512` in updates 301–1,000, a 17% decrease. B's uncorrected
teacher loss rose from `0.000141` to `0.000167` over those sampled windows.
These sampled training losses do not establish transfer to fixed targets.

One stochastic mask draw produced no selected valid tokens. The driver was
updated to retry that mask draw once and record retries. The arms resumed from
their saved +100 states. This did not alter the objective, model, data order,
or checkpoint weights. No retries were needed to interpret the reported
fixed-context results.

## Fixed-context correction recovery

The same eight train-split calibration IDs and eight disjoint validation IDs
were evaluated at each milestone using fixed latent inputs, masks, targets,
P3 geometry and contact states. Recovery is the fraction of the initial
oracle-target residual removed by the updated prediction. Zero denotes no
movement toward the target. Negative values denote a prediction farther from
the target than the initialization.

At step zero, recovery was approximately zero. At +1,000, the mean raw-weight
recovery on the train-split calibration panel was A `−0.911`, B `−0.753`, C
`−0.754`; on validation it was A `−1.549`, B `−1.363`, C `−1.336`. EMA means
were train-split A `−0.674`, B `−0.536`, C `−0.540`; validation A `−1.042`, B
`−0.803`, C `−0.780`. Across arms, target recovery became negative after
training rather than positive.

Paired source-cluster bootstrap contrasts on EMA validation at +1,000 were
C−A `+0.262` `[+0.091,+0.540]` and C−B `+0.023` `[+0.003,+0.048]`. The relative
C advantage over B is small compared with the negative absolute recovery.
Raw-weight B−A was `+0.186` `[+0.109,+0.267]`, C−A `+0.213`
`[+0.123,+0.312]`, and C−B `+0.027` `[+0.006,+0.056]`. These eight-source
intervals are exploratory.

The train-split calibration panel is not a source-fit panel. Inspection of
Arm A's saved training history found only one of its eight IDs in optimization,
once. The logs suggest the C auxiliary objective can decrease on sampled
training batches, but the actual training examples were not preserved as
fixed diagnostic contexts. Consequently, the campaign establishes poor
cross-context recovery, while exact memorized-source fitting remains
unmeasured. This is an important limit on distinguishing optimization failure
from target generalization failure.

## Optimizer-history source replay

The original eight-motion training calibration panel had poor overlap with
the actual optimizer stream. To test source exposure without repeating
training, a fixed-context replay was added using 16 unique canonical motion
IDs selected at evenly spaced positions from Arm A's saved optimizer history.
All 16 selected IDs exactly matched source keys recorded in that history.
Sixteen validation IDs were selected disjointly by canonical source ID. The
same frozen targets, contexts, masks, geometry, states and noise were scored
for all arms and milestones. The replay uses a fixed seed (`2026121623`).

This is a **same-source, new-context** test. The training history records
source IDs but does not retain the exact caption choice, crop, P3 draw, mask,
timestep, noise, or model input for each update. The current evaluation
dataset may therefore select a different caption segment and crop. It tests
whether changes learned from exposed motions transfer to newly sampled
contexts of those source motions. It does not measure exact training-batch
memorization.

At +1,000, target recovery remained negative for all arms and both splits.
Means were:

| Weights | Split | A | B | C |
|---|---|---:|---:|---:|
| Raw | Seen source IDs | −0.731 | −0.599 | −0.585 |
| Raw | Disjoint validation | −0.681 | −0.555 | −0.546 |
| EMA | Seen source IDs | −0.409 | −0.326 | −0.314 |
| EMA | Disjoint validation | −0.480 | −0.386 | −0.378 |

Paired source-bootstrap contrasts show a consistent ordering. For EMA at
+1,000, C−B was `+0.0117` `[+0.0065,+0.0175]` on seen source IDs and `+0.0078`
`[+0.0017,+0.0153]` on held-out IDs. C−A was `+0.0947` `[+0.0646,+0.1303]`
and `+0.1021` `[+0.0720,+0.1416]`, respectively. C−B was positive on 14/16
seen sources and 11/16 held-out sources. Raw C−B was `+0.0145`
`[+0.0096,+0.0196]` on seen sources and `+0.0089` `[+0.0020,+0.0164]` on
held-out sources. These relative advantages appear at +100 and +300 as well.
They show that corrected-target distillation changes the model in a direction
that is modestly more target-aligned than the matched controls, including on
source IDs it encountered during optimization. The prediction still moves
away from the oracle target in absolute terms, so this is not successful
correction recovery.

The source replay updates the earlier conclusion as follows. Source-ID
coverage is no longer wholly untested. However, the exact source-batch fit is
still unknown because training examples were not saved. The evidence does not
justify more updates or on-policy rollout distillation: absolute recovery
remains negative and the completed native-generation screen found no
corresponding physical benefit.

Per-motion records, source selection, checkpoint hashes, fixed contexts and
paired contrasts are in `results/seen_source_fixed_context/`. The accompanying
`recovery_curves.png` plots raw and EMA curves with motion-bootstrap
intervals. `plot_seen_source_curves.py` reproduces it.

## Native generation

The held-out screen used 32 validation captions and durations, two matched
seeds, native MAR=18, CFG=4.5, temperature 1, with correction code disabled.
Raw and EMA weights were scored separately. Posterior-conditioned runs used
the same frozen P3 conditions across arms. Text-only runs used no explicit
contact plan. Generated arrays retain 67D physical features and recovered
world joints, with full sample-to-motion metadata.

### Posterior-conditioned raw weights

For C−A, fixed-plan sticking speed changed by `+0.0007 m/s`
`[-0.0102,+0.0111]`. Independent near-ground speed changed by
`+0.0071 m/s` `[-0.0091,+0.0321]`. Root travel changed by `+0.0028 m`
`[-0.0737,+0.0862]` and swing-foot speed by `−0.0011 m/s`
`[-0.0110,+0.0092]`. These results show no reliable physical correction.

### Text-only raw weights

For C−A, independent near-ground speed changed by `−0.0151 m/s`
`[-0.0261,−0.0046]`, root travel by `−0.128 m` `[-0.250,−0.023]`, and swing
speed by `−0.0204 m/s` `[-0.0402,−0.0034]`. B−A showed reductions in the same
metrics. C−B intervals included zero. The raw changes are consistent with
movement suppression shared by distillation, rather than a selective
prediction-conditioned physical correction.

### EMA weights and semantics

EMA posterior-conditioned fixed-plan sticking speed for C−A changed by
`+0.0061 m/s` `[-0.0097,+0.0234]`; independent near-ground speed was
`−0.0006 m/s` `[-0.0199,+0.0198]`. Neither establishes improvement.
EMA text-only C−A had near-ground speed `+0.0004 m/s`
`[-0.0167,+0.0183]`, root travel `−0.0329 m` `[-0.0961,+0.0300]`, swing speed
`−0.0111 m/s` `[-0.0264,+0.0023]`, and CLIP cosine `−0.0011`
`[-0.0102,+0.0091]`. Matching distance increased by `+0.112`
`[+0.012,+0.231]`, a possible quality concern that needs confirmation beyond
this panel.

Per-motion semantic results were remapped from evaluator motion-length order
to panel order before paired analysis. Bootstrap units are source clusters,
with mirrored and caption-prefix variants sharing the trailing numeric source
identifier. Seed pairs remain within source clusters.

R-precision, matching distance, CLIP alignment, and diversity varied modestly
between arms and seeds. There is no consistent semantic advantage for C.
Panel FID values are included only as exploratory summaries because 32 samples
are insufficient for stable benchmark conclusions.

## Interpretation

The prediction-conditioned student did not recover the oracle correction on
fixed contexts and did not improve fixed-plan physical metrics in native
posterior-conditioned generation. Raw text-only movement reductions appeared
for both teacher-distillation arms, including B, and were accompanied by
reductions in root travel and swing speed. They do not satisfy the physical
success criterion.

The available evidence is consistent with a transfer/generalization problem,
but cannot prove that the optimizer cannot fit exact training examples. Only
one train-panel ID appeared in the saved Arm A optimization history, and
fixed per-update training contexts were not retained. The lower C sampled
auxiliary loss is evidence of training-objective movement, not evidence of
useful cross-context or generation transfer.

No further training was launched. In particular, the current evidence does
not justify on-policy rollout distillation because the prediction-conditioned
target itself has not transferred to fixed-context recovery or native
generation. The most informative next step would be a small, separately
authorized measurement of target recovery on exact saved training batches,
followed by reconsideration only if that source fit is positive and stable.

## Artifacts and reproduction

- Config and initialization provenance are in `CONFIG.json`.
- Training scripts are `campaign.py` and the fixed-context/native evaluators.
- Paired fixed-context results are under `results/fixed_context_evaluation/`.
- Per-motion generation records and bootstrap contrasts are under
  `results/native_generation/`.
- Full model checkpoints and 24 MB generated-motion NPZs remain under
  `/disk4/jaehoon/physmard_prediction_conditioned_distillation_20261216/`.
  Their SHA-256 hashes are in the native-generation manifest.
- Reproduction and current status are in `README.md` and `PROGRESS.md`.
