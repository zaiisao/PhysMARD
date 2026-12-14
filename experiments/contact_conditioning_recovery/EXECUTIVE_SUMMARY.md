# PhysMARD Contact-Conditioning Recovery — Executive Summary

## Decision

Continue from **P0 EMA, absolute update 5,000** (the +1,000 matched continuation from the L head-unfreeze checkpoint at update 4,000). Do **not** promote P1 as the default: its lower sticking speed is accompanied by large, paired losses in root travel, swing speed, and airborne occupancy. The campaign established useful contact-plan responsiveness for P0, but not selective control confined to the instructed foot and interval. No further training is started.

The selected checkpoint is `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt`, SHA-256 `7e8ea535cfe99a590c067ef38d442152690488ccd620bf1063040967a3aedfa5`. It contains the raw and EMA trainable deltas, optimizer state, RNG state, and 5,000-step history. Load its `ema_contact` state over the H2 base using `evaluate_trained_generation.py --arm P0 --variant ema`.

## What the campaign established

- The repaired aligned-local attention and ordered four-frame state representation, followed by conditioning-head unfreezing, produced held-out contact use in high-noise/all-mask denoising. At +5k, P0 EMA correct-plan latent MSE was 0.04533; shifted-minus-correct was +0.001865 (32-motion 95% CI [+0.000661, +0.003345]) and disabled-minus-correct was +0.002133 (CI [+0.001233, +0.003138]). Ordinary partial-mask contrasts remained close to zero.
- Correctly timed conditioning beat the matched whole-token-shuffled training control on high-noise/all-mask denoising at +4k. In native generation, the +4k L-versus-S airborne-clearance contrast favored L for both raw and EMA; the slide-minus-stick advantage over S was unresolved. This supported the bounded +1k head continuation and the P0/P1 comparison, not a claim of broad adherence.
- On the +5k P0 EMA posterior-conditioned panel, slide-versus-stick plans changed the fixed natural-path interval ball speed by +0.103 m/s (95% CI [+0.039, +0.175]); air-versus-stick interval clearance changed by +0.034 m (CI [+0.014, +0.062]). Under fitted text-prior conditions, these contrasts were +0.100 m/s (CI [+0.047, +0.160]) and +0.027 m (CI [+0.011, +0.050]). This directional response transferred to prior-driven generation on the screening panel.
- The output response was not localized. For P0 EMA, switching the same interval from stick to slide changed left-foot root-relative position by 0.090 m RMS inside the interval, while root-world response was 0.169 m, right-foot world response 0.191 m, and upper-body response 0.185 m. Responses outside the interval were also substantial. These are paired output differences, not reconstruction errors. Contact conditioning affects the intended interval, but it also propagates broadly through the body and root.

## Why P1 is not selected

The calibrated Eq. (111) physics term did not improve held-out denoising over P0. At +5k, P0−P1 EMA correct MSE was −7.7e-6 (95% CI [−2.74e-5, +1.15e-5]); utilization-advantage difference was −7.7e-6 (CI [−1.81e-5, +2.30e-6]). P0/P1 batch hashes matched at every step and both runs were stable.

P1 did lower fixed-path sticking speed and contact-height error, but also reduced legitimate movement. In posterior-conditioned EMA generation, relative to P0, P1 reduced root path by 0.711 m (CI [0.485, 0.961]), fixed swing/air speed by 0.186 m/s (CI [0.120, 0.252]), and airborne occupancy by 7.4 percentage points (CI [5.7, 9.1]). Under the text prior, root path fell by 0.664 m (CI [0.457, 0.890]), swing/air speed by 0.098 m/s (CI [0.024, 0.161]), and airborne occupancy by 7.7 points (CI [5.9, 9.5]). P1 also weakened the stick/slide and air/stick plan contrasts under text-prior generation. Raw P1 showed still larger movement suppression and a CLIP-alignment decrease of 0.023 versus P0 (95% CI [0.001, 0.045]). The lower physical proxy scores therefore do not establish improved coordination.

## Checkpoint and quality comparison

On the posterior-conditioned EMA screen, P0 versus H2 had fixed sticking speed 0.529 versus 0.599 m/s, fixed contact-height absolute error 0.0359 versus 0.0461 m, and root path 2.786 versus 3.038 m. The paired P0−H2 sticking-speed difference was −0.071 m/s (95% CI [−0.122, −0.024]); matching distance improved by 0.335 (lower is better; CI [−0.630, −0.029]). Root-path and contact-height paired intervals included zero. P0 preserved swing speed and pose amplitude on this panel; its root-path point reduction is about 8%, below the provisional 10% warning, but deserves monitoring. CLIP alignment differences were unresolved. The 32-motion panel is exploratory; FID was omitted because this sample size would not provide a meaningful benchmark estimate.

P0 EMA is preferred over raw for continuation because it preserves semantic alignment while retaining the measured contact response. Raw and EMA results, per-motion values, source-motion-cluster bootstrap intervals, and exact arrays/manifests are included in the results tree.

## Answers to the ten campaign questions

1. **Did the student learn to exploit contact features?** Yes, for high-noise/all-mask denoising and paired plan-directed generation; ordinary partial-mask use remains weak.
2. **Which modification mattered?** Aligned local contact attention plus order-preserving four-frame state features; then a small conditioning-facing head unfreeze. P1 physics supervision was not needed for responsiveness.
3. **Did correct timing beat shuffled training?** Yes for high-noise/all-mask held-out reconstruction and airborne response; the native slide-control advantage remained less consistent.
4. **Did instructions affect the intended foot and time?** They changed the fixed target-foot interval metrics in the requested direction. Output differences were broad, including root, contralateral foot, upper body, and frames outside the interval; selective control is not established.
5. **Did absolute physical adherence improve?** P0 modestly improved fixed sticking speed versus H2 without a resolved movement-quality loss. P1's larger proxy gains are confounded by substantial movement suppression.
6. **Was pretrained quality preserved?** For P0, root travel, swing speed, pose amplitude, and CLIP stayed broadly comparable to H2 on this screening panel; no broad semantic gain is established. P1 raw crossed the provisional CLIP warning.
7. **Did differential EMA solve raw/EMA behavior?** P0 EMA offers the safer checkpoint. Differential EMA did not resolve P1's raw/EMA movement trade-off.
8. **Did physics supervision add value after conditioner repair?** No validated incremental benefit. It produced lower absolute sticking proxies with reduced motion and weaker plan contrasts.
9. **Did response survive text-only prior generation?** P0's directional slide and airborne contrasts remained positive under the saved fitted prior. Effects were somewhat smaller, and contact adherence remains a screening result rather than a broad deployment guarantee.
10. **Which checkpoint should continue?** P0 EMA at absolute update 5,000, with the current H2/S2-B base and P3/AE frozen.

## Reproducibility and limitations

Training ran on GPUs 0 and 2; evaluation used GPUs 0–3, including authorized stacking on occupied GPUs 1 and 3. No unrelated process was stopped. The P0/P1 continuation used 1,000 additional updates, matched data/noise/masks/dropout/optimizer/RNG, retained inherited AdamW moments, and had identical batch hashes through all 5,000 history entries. The calibration selected `c_PIDM=2.6145414873273006e-09` from eight training-split examples; this is a compact calibration, not a global optimum.

Final native generation covers 32 validation source-motion clusters, two paired seeds, five plans, raw and EMA P0/P1, and the H2 reference. Text-prior generation covers the same 32 identities and two paired seeds for EMA P0/P1 and H2, using the existing saved fitted-prior condition arrays. Test data were not accessed. Generated motion arrays and checkpoints are stored under `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/`; compact CSVs, summaries, hashes, and scripts are committed in this branch. No FID or unrestricted 256-motion follow-up was run.
