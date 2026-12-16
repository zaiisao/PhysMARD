# Independent text/contact guidance screen

All results are frozen-model inference on fixed P3 validation plans.
The contact-off branch is an attention bypass, not a trained null score.
No best cell is selected automatically; inspect paired CIs and quality guardrails.

| Model | Scales | Natural stick speed (m/s) ↓ | Slide−stick speed (m/s) ↑ | Air−stick clearance (m) ↑ | Root travel (m) | Pose temporal RMS (m) | Matching distance ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| P0:ema | text4.5_contact1 | 0.6382 | 0.0765 | 0.0130 | 2.8650 | 0.1016 | 2.9644 |
| P0:ema | text1_contact1 | 0.4291 | 0.0619 | 0.0125 | 2.2752 | 0.0769 | 3.0662 |
| P0:ema | text2_contact1 | 0.5618 | 0.0913 | 0.0170 | 2.6302 | 0.0872 | 2.9064 |
| P0:ema | text4.5_contact2 | 0.6094 | 0.1409 | 0.0341 | 2.7943 | 0.1016 | 2.7897 |
| P0:ema | text4.5_contact3 | 0.5975 | 0.1287 | 0.0549 | 2.7411 | 0.1006 | 2.9149 |
| P0:ema | text2_contact2 | 0.5038 | 0.1636 | 0.0391 | 2.5471 | 0.0865 | 2.7372 |
| P0:ema | text1_contact2 | 0.4008 | 0.1747 | 0.0550 | 2.2219 | 0.0780 | 3.1475 |
| P0:ema | text1_contact0 | 0.5566 | 0.0000 | 0.0000 | 2.2553 | 0.0724 | 4.0022 |
| J3:raw | text4.5_contact1 | 0.7864 | 0.0735 | 0.0048 | 2.7791 | 0.1242 | 3.3762 |
| J3:raw | text1_contact1 | 0.1812 | 0.0691 | 0.0145 | 1.0437 | 0.0518 | 5.6138 |
| J3:raw | text2_contact1 | 0.2717 | 0.0536 | 0.0224 | 1.3664 | 0.0621 | 4.9526 |
| J3:raw | text4.5_contact2 | 0.7747 | 0.0800 | -0.0317 | 2.7629 | 0.1214 | 3.3375 |
| J3:raw | text4.5_contact3 | 0.7385 | 0.1636 | 0.0219 | 2.6964 | 0.1190 | 3.3559 |
| J3:raw | text2_contact2 | 0.2760 | 0.1038 | 0.0377 | 1.4848 | 0.0668 | 3.9397 |
| J3:raw | text1_contact2 | 0.1913 | 0.1051 | 0.0313 | 1.1294 | 0.0550 | 5.1486 |
| J3:raw | text1_contact0 | 0.2861 | 0.0000 | 0.0000 | 1.1346 | 0.0520 | 5.8787 |
| J3:ema | text4.5_contact1 | 0.8653 | -0.0298 | 0.0248 | 2.8584 | 0.1269 | 3.3162 |
| J3:ema | text1_contact1 | 0.1916 | 0.0362 | 0.0170 | 1.1676 | 0.0533 | 5.3569 |
| J3:ema | text2_contact1 | 0.3528 | 0.0678 | 0.0072 | 1.6860 | 0.0673 | 4.0614 |
| J3:ema | text4.5_contact2 | 0.8511 | -0.0584 | -0.0225 | 2.7522 | 0.1217 | 3.5166 |
| J3:ema | text4.5_contact3 | 0.8734 | -0.1928 | -0.0211 | 2.9301 | 0.1244 | 3.7182 |
| J3:ema | text2_contact2 | 0.2803 | 0.1219 | 0.0138 | 1.6225 | 0.0684 | 4.0547 |
| J3:ema | text1_contact2 | 0.2171 | 0.0955 | 0.0287 | 1.3234 | 0.0556 | 5.1749 |
| J3:ema | text1_contact0 | 0.2747 | 0.0000 | 0.0000 | 1.1511 | 0.0529 | 6.0524 |

See summary.json for paired motion-cluster bootstrap 95% intervals,
text-matched contact effects, penetration, near-floor velocity, swing,
jitter, and plan difference-in-differences. Tiny-panel FID is not reported.
The diagnostic cannot establish that amplification will help beyond these checkpoints.
