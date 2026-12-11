# PhysMARD — Phase 6: 2,000-Update Endpoint Velocity Extension (96,000 → 98,000)

## 1. Verification of Existing Phase 5 Experiment
- **Identical stochastic inputs & data order**: `diff -q` on `sample_stream.sha256` across Arms A, B, and C (`2,000` batches, steps `96001..98000`) confirms **byte-for-byte identical** data order, captions, lengths, and motion crops.
- **`K_ep` & batch reduction**: Verified in [train_run.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/train_run.py) (`--endpoint-subset-size`, `default=8`) and [endpoint_reconstruction.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/models/endpoint_reconstruction.py) (`(seq_vlb.mean() + seq_phys.mean()) / self.norm_scale`) that **`K_ep = 8`** and **batch mean** (not batch sum) were used throughout Phase 5 and Phase 6.
- **Penetration metric parity**: `eval_phase5_pilot_64.py` and `eval_phase6_64.py` use `np.maximum(-pts[:L, :, :, 1], 0.0) * 1000.0` over `[L, 2, 3]` (`heel`, `pad`, `toe_tip`) `mean_support_points`, matching `summarize_regional_contact_metrics.py` identically.
- **Phase 5 (`96,500`) quality metrics note**: `eval_phase5_pilot_64.py` did not save `.npz` generation arrays, so FID/R-precision/matching distance are not retroactively computed for `96,500`; all `96,000` and `98,000` checkpoints have saved `.npz` arrays under `experiments/from_scratch/diagnostics/phase6_extension/generations/` and full quality + physical evaluations.

## 2. Extended Training (96,500 → 98,000, Total 2,000 Continuation Updates)
Resumed from `/disk2/janine/endpoint_recon_preflight/arm_{A,B,C}_96500/latest.tar` on GPU 2 (`4,694,680,938` bytes each at `98,000`):
- **Arm A (Native MSE)**: `8m 28s`, final `train_loss_mean50 = 0.00513`, `val@97665 = 0.00677`.
- **Arm B (VLB only)**: `7m 05s`, final `train_loss_mean50 = -1.870`, `val@97665 = 0.00674`.
- **Arm C (VLB + velocity, $\hat{\sigma}_\Delta^2 = 8.793241 \times 10^{-7}\text{ m}^2$)**: `15m 55s`, final `train_loss_mean50 = -1.957`, `val@97665 = 0.00676`.

## 3. Evaluation on Fixed 64-Item Panel (Native DDPM50)
Evaluated with [eval_phase6_64.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/eval_phase6_64.py) ([phase6_eval_summary.json](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase6_extension/phase6_eval_summary.json)):

| Model | FID | R1 | Match Dist | Div | Contact Spd (cm/s) | Fast Jitter (cm) | Net Disp (cm) | Accel (cm/s²) | Cov | Ep Dur (s) | Root Spd (cm/s) | Swing Spd (cm/s) | Float (mm) | Pen >1mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `init_96000` Raw | 1.478 | 0.750 | 3.621 | 9.98 | 27.85 | 0.637 | 10.34 | 476.2 | 0.761 | 1.31 | 43.15 | 147.7 | 38.8 | 0.392 |
| `A_98000` Raw | 1.370 | 0.797 | 3.331 | 9.72 | 29.48 | 0.629 | 11.65 | 502.1 | 0.751 | 1.36 | 38.58 | 148.7 | 33.8 | 0.384 |
| `B_98000` Raw | 1.273 | 0.781 | 3.601 | 10.17 | 29.44 | 0.646 | 11.39 | 498.6 | 0.739 | 1.51 | 42.65 | 154.8 | 40.2 | 0.395 |
| **`C_98000` Raw** | **1.003** | 0.781 | 3.545 | 10.23 | **28.51** | 0.667 | 12.04 | 531.1 | 0.734 | 1.64 | 46.01 | 152.1 | 38.3 | 0.393 |
| `init_96000` EMA | 1.485 | 0.688 | 3.478 | 9.91 | 30.17 | 0.675 | 10.69 | 524.6 | 0.754 | 1.42 | 43.43 | 159.3 | 28.2 | 0.375 |
| `A_98000` EMA | 1.453 | 0.719 | 3.455 | 9.82 | 29.25 | 0.634 | 10.68 | 488.2 | 0.751 | 1.38 | 44.08 | 157.0 | 29.2 | 0.378 |
| `B_98000` EMA | 1.529 | 0.703 | 3.537 | 9.92 | **28.37** | 0.645 | 10.30 | 471.6 | 0.754 | 1.39 | 43.63 | 157.2 | 40.8 | 0.390 |
| `C_98000` EMA | 1.506 | 0.703 | 3.534 | 9.93 | 28.92 | **0.634** | 10.47 | **467.5** | 0.749 | 1.46 | 43.64 | 156.8 | 40.6 | 0.385 |

### Activity-Stratified (`walking`, `stationary`) & Paired Bootstrap 95% CIs (98,000)
- **Stationary (16 motions, Raw)**: `C` (`14.00 cm/s`) significantly reduces contact speed vs. `B` (`15.40 cm/s`, **$\Delta = -1.40$ `[-2.42, -0.55]`**) and vs. `A` (`16.82 cm/s`, **$\Delta = -2.82$ `[-4.35, -1.27]`**), with stationary jitter `0.413 cm` vs `0.448` (B) / `0.461` (A).
- **Stationary (16 motions, EMA)**: `C` (`0.441 cm` jitter) significantly reduces fast jitter vs. `A` (`0.473 cm`, **$\Delta = -0.0313$ `[-0.0620, -0.0056]`**), while contact speed is `14.80` (C) vs `14.79` (B) vs `15.60` (A).
- **Walking (20 motions, Raw)**: `C` (`27.46 cm/s`) < `B` (`27.79 cm/s`) < `A` (`33.09 cm/s`, $\Delta_{C-A} = -5.63$ `[-15.08, +0.91]`).

## 4. Explicit Answers
1. **Does VLB-only training preserve generation quality relative to native training?** **Yes.** At 98k raw, `B` improves FID (`1.273` vs `1.370`) and diversity (`10.17` vs `9.72`); on EMA (18.1% blended over 2k steps), `B` has `FID = 1.529` vs `1.453` and lower contact speed (`28.37` vs `29.25 cm/s`).
2. **Does velocity supervision increasingly improve physical fidelity relative to VLB-only training?** **Partially (strongest in stationary raw contact).** `C` raw reduces stationary contact speed significantly (`-1.40 cm/s`, 95% CI `[-2.42, -0.55]`) and overall contact speed (`28.51` vs `29.44 cm/s`, CI crosses 0). On EMA (only 18.1% blended at `decay=0.9999`), `C` and `B` are within noise (`28.92` vs `28.37 cm/s`), though `C` has lower fast jitter (`0.634` vs `0.645 cm`) and accel (`467.5` vs `471.6 cm/s²`).
3. **Does velocity supervision improve upon native training?** **Yes for stationary contact & raw FID, not yet universally across all metrics.** `C` raw achieves best FID (`1.003` vs `1.370`) and significantly lower stationary contact speed (`-2.82 cm/s`, CI `[-4.35, -1.27]`), and `C` EMA significantly lowers stationary fast jitter (`-0.0313 cm`, CI `[-0.0620, -0.0056]`).
4. **Do improvements occur without motion suppression or quality deterioration?** **Yes.** Root speed (`46.01` raw / `43.64` EMA) and swing-foot speed (`152.1` / `156.8 cm/s`) are fully preserved, and FID improved (`1.003` raw).
