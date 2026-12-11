# PhysMARD — Phase 10B: Explicit Ground-Contact Projection

## 1. Setup & Verification

Using the saved Phase 9 256-item development-panel generations ([`Q_103000_ema_mardm_256.npz`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase9_pilot/generations/Q_103000_ema_mardm_256.npz)), we inferred and froze original B6 geometry `geom_A` and coherent `(st_A, lv_A)` paths before comparing:

- **A — Original**: Unmodified generated motion.
- **B — Unconditional grounding**: Vertical skeleton translation $\Delta y_t = -\min_{s, \text{lm}} p_{t,s,\text{lm},y}$ at every frame so the lowest B6 sole support point (`HEEL`, `PAD`, or `TOE_TIP`) touches the target floor $y = 0.0$ (distinct from inferred B6 support levels `lv_A`).
- **C — Contact-conditioned grounding**: Same vertical shift only at frames with $\ge 1$ contacting foot (`states 1–6`); airborne frames (`state 0` on both feet) keep $\Delta y_t = 0$.
- **AE round-trip (`B_AE`, `C_AE`)**: Frozen AE `D(E(X))` applied to projected 67-dim HumanML3D features (`data[..., 3]` and `data[..., 5:67:3]` shifted by $\Delta y_t$).

### Condition B Numerical Verification (256 Motions)
- Lowest sole support point max $|y|$ (`max_low_flt_mm`): `0.000127 mm`
- Evaluated sole support-point max penetration (`max_all_pen_mm`): `0.000127 mm`
- Max bone-length difference vs. A (`max_bone_diff_m`): `2.53e-7 m`
- Max relative joint position difference vs. A (`max_rel_joint_diff_m`): `2.38e-7 m`
- Max horizontal `(X, Z)` trajectory difference (`max_xz_diff_m`): `9.54e-7 m`

Script & outputs: [`run_phase10b_ground_projection.py`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_phase10b_ground_projection.py), [`phase10b_results.json`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase10b_ground_projection/phase10b_results.json).

---

## 2. Overall Results (Frozen Original B6 States, Re-Inferred B6 States & Quality)

### 2.1 Frozen Original B6 States + Vertical Kinematics + Quality

| Cond | $|\Delta y|$ Mean / Max (mm) | Root $|v_y|$ (cm/s) | Root $|a_y|$ ($\text{cm/s}^2$) | Root $|j_y|$ ($\text{cm/s}^3$) | Low Pen (mm) | Low Flt (mm) | Contact Flt / Pen (mm) | All Sole Pen (mm) | FID | R@1 / R@3 | CLIP |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| `A_orig` | `0.00 / 0.00` | `23.51` | `312.8` | `6223.8` | `12.87` | `25.99` | `16.48 / 10.83` | `4.67` | `0.828` | `0.727 / 0.965` | `0.6399` |
| `B_uncond` | `38.87 / 139.81` | `22.79` | `431.3` | `11791.2` | `0.00` | `0.00` | `5.43 / 0.00` | `0.00` | `1.068` | `0.699 / 0.957` | `0.6236` |
| `C_contact` | `22.79 / 72.38` | `25.13` | `435.8` | `11869.6` | `0.38` | `15.70` | `5.43 / 0.00` | `0.09` | `0.971` | `0.719 / 0.957` | `0.6380` |
| `B_AE` | `38.87 / 139.81` | `22.32` | `407.4` | `10753.1` | `0.45` | `0.80` | `6.00 / 0.27` | `0.08` | `1.045` | `0.695 / 0.953` | `0.6235` |
| `C_AE` | `22.79 / 72.38` | `24.91` | `423.6` | `11195.2` | `0.66` | `16.31` | `6.04 / 0.28` | `0.14` | `0.964` | `0.715 / 0.957` | `0.6381` |

### 2.2 Re-Inferred B6 States After Projection

| Cond | Sticking Cov | Sustained $\ge 1.5\text{ s}$ | Sliding Cov | Airborne Cov | Low Pen (mm) | Low Flt (mm) | Contact Flt (mm) | All Sole Pen (mm) | Stick Net Disp (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_orig` | `0.1712` | `0.0135` | `0.5388` | `0.2900` | `12.87` | `25.99` | `16.48` | `4.67` | `0.340` |
| `B_uncond` | `0.1675` | `0.0133` | `0.5937` | `0.2388` | `5.86` | `0.03` | `2.57` | `1.36` | `0.332` |
| `C_contact` | `0.1630` | `0.0133` | `0.5380` | `0.2990` | `5.59` | `15.49` | `2.82` | `1.33` | `0.345` |
| `B_AE` | `0.1724` | `0.0158` | `0.5891` | `0.2385` | `5.77` | `0.23` | `2.74` | `1.33` | `0.336` |
| `C_AE` | `0.1669` | `0.0158` | `0.5356` | `0.2975` | `5.43` | `15.61` | `3.12` | `1.29` | `0.351` |

---

## 3. Activity Breakdown (Frozen States + Re-Inferred Airborne Coverage)

| Activity | Cond | $|\Delta y|$ Mean / Max (mm) | Root $|j_y|$ ($\text{cm/s}^3$) | Low Pen (mm) | Low Flt (mm) | All Sole Pen (mm) | Re-Inferred Air Cov |
|---|---|---:|---:|---:|---:|---:|---:|
| `stationary` (`24`) | `A / B / C` | `0.0 / 37.4 / 36.1` (`max 73.0 / 72.1`) | `1738 / 3336 / 4033` | `18.27 / 0.00 / 0.05` | `19.15 / 0.00 / 1.27` | `7.99 / 0.00 / 0.01` | `0.068 / 0.075 / 0.076` |
| `walking` (`48`) | `A / B / C` | `0.0 / 38.0 / 23.2` (`max 118.0 / 81.1`) | `2171 / 5386 / 8269` | `11.73 / 0.00 / 0.06` | `26.29 / 0.00 / 14.75` | `4.38 / 0.00 / 0.02` | `0.309 / 0.295 / 0.332` |
| `running` (`40`) | `A / B / C` | `0.0 / 36.2 / 10.5` (`max 181.1 / 39.6`) | `11445 / 21599 / 18084` | `8.29 / 0.00 / 0.65` | `27.93 / 0.00 / 25.11` | `2.09 / 0.00 / 0.14` | `0.496 / 0.388 / 0.497` |
| `jumping` (`40`) | `A / B / C` | `0.0 / 57.7 / 20.2` (`max 291.3 / 86.7`) | `14712 / 22430 / 20449` | `10.91 / 0.00 / 0.69` | `46.76 / 0.00 / 36.74` | `3.94 / 0.00 / 0.16` | `0.342 / 0.176 / 0.333` |

---

## 4. Representative Before/After Animations

- **Invisible stairs (walking)**: [`anim_invisible_stairs_walking_125.gif`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase10b_ground_projection/anim_invisible_stairs_walking_125.gif) (`panel_index=125`, `M012901`)
- **Floating feet (stationary)**: [`anim_floating_feet_stationary_204.gif`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase10b_ground_projection/anim_floating_feet_stationary_204.gif) (`panel_index=204`, `007867`)
- **Legitimate airborne movement (jumping)**: [`anim_airborne_jumping_159.gif`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase10b_ground_projection/anim_airborne_jumping_159.gif) (`panel_index=159`, `M002059`)

---

## 5. Conclusions

1. **Unconditional vs. Contact-Conditioned Projection**: Unconditional grounding (`B`) eliminates all sole penetration/floating (`0.00 mm`) while preserving bone lengths and `(X, Z)` trajectories, **but** pulls legitimate airborne jumps to the floor (`jumping` airborne coverage drops `34.2% -> 17.6%`, `FID 0.828 -> 1.068`, `CLIP 0.6399 -> 0.6236`). Contact-conditioned grounding (`C`) eliminates contact-frame penetration (`10.83 -> 0.00 mm`) and preserves airborne motion (`jumping` airborne `33.3%`, `CLIP 0.6380`).
2. **Unsmoothed Vertical Jerk**: Without temporal smoothing, contact-state transitions nearly double root vertical jerk (`6,224 -> 11,870 cm/s^3`), and vertical projection alone does not fix horizontal sliding (`sticking_coverage ~0.163–0.171`).
3. **AE Round-Trip Feasibility**: **~97–98% of the vertical ground-contact correction survives frozen AE encode-decode** (`B_AE` `lowest_pen = 0.45 mm`, `lowest_flt = 0.80 mm`, `all_sole_pen = 0.08 mm`; `C_AE` `contact_sole_pen = 0.28 mm`, `all_sole_pen = 0.14 mm`), confirming that applying contact-conditioned vertical projection to predicted clean latents during reverse diffusion is numerically feasible.
