# PhysMARD — Phase 10C: Temporal IK Flattening on Real Motion

## 1. Pipeline Integration & Tests

- Solver integrated into [`models/flatten_ik.py`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/models/flatten_ik.py) (preserving `flatten`, `two_bone`, `solve_qp`, `support_points`, `interpolate_levels`, `synthetic_stairs`, `metrics`, `demo` verbatim) plus `joints_to_hml67_from_reference(orig_67, joints)` for exact conversion back to HumanML3D 67-dim features.
- Unit & integration tests in [`test_endpoint_objective.py`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/tests/test_endpoint_objective.py) (`test_22_flatten_ik_and_hml67_roundtrip`): **`ALL 22 VERIFICATION CHECKS PASSED`** (covering synthetic ascent/descent/flat/raised-flat, `support_points` parity with `support_point_positions_torch`, 67-dim round-trip with non-zero yaw and knee rotation, and explicit `ValueError` on infeasible horizontal reach).
- Script & outputs: [`run_phase10c_ik_flattening.py`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_phase10c_ik_flattening.py), [`phase10c_summary.json`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase10c_ik_flattening/phase10c_summary.json), [`phase10c_per_motion.json`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase10c_ik_flattening/phase10c_per_motion.json).

---

## 2. Real-Motion Verification Results

**Feasibility**: `2/2` recorded staircases (`009035`, `005285`) and **`256/256` dev-panel motions (`Q_103000_ema`)** were IK-feasible (`0` infeasible).

### 2.1 Recorded Staircases (`009035` Ascent & `005285` Descent) — Frozen Original B6 Geometry

| Motion (`obs_h_range`) | Cond | Contact Abs Mean / Max (mm) | Sole Max Pen (mm) | Bone Diff (mm) | Root $|v_y|$ / $|a_y|$ / $|j_y|$ | Stick Net (cm) | MPJPE (leg / upper, cm) | Air Cov / Max Air (cm) |
|---|---|---:|---:|---:|---|---:|---|---|
| `009035` (`77.3 cm`) | `A_orig` | `455.1 / 802.7` | `25.4` | `0.00` | `13.7 / 87.8 / 1266` | `0.710` | `0.00 (0.00 / 0.00)` | `0.313 / 82.9` |
| `009035` (`77.3 cm`) | `B_global` | `17.1 / 197.9` | `0.0` | `0.00` | `13.2 / 271.3 / 6168` | `0.710` | `41.25 (41.25 / 41.25)` | `0.313 / 24.0` |
| `009035` (`77.3 cm`) | `C_ik` | `0.00 / 0.0` | `0.0` | `0.00` | `11.1 / 97.0 / 1294` | `0.710` | `43.31 (43.36 / 43.29)` | `0.313 / 20.5` |
| `009035` (`77.3 cm`) | `D_ik_ae` | `1.35 / 3.1` | `3.1` | `41.77` | `11.1 / 97.2 / 1346` | `0.795` | `43.47 (43.42 / 43.50)` | `0.313 / 20.5` |
| `009035` (`77.3 cm`) | `E_ae_ctrl` | `454.6 / 799.5` | `28.0` | `46.55` | `13.7 / 88.1 / 1195` | `1.150` | `1.13 (0.92 / 1.25)` | `0.313 / 82.6` |
| `005285` (`86.5 cm`) | `A_orig` | `455.9 / 857.6` | `26.7` | `0.00` | `17.5 / 129.2 / 1585` | `0.445` | `0.00 (0.00 / 0.00)` | `0.323 / 80.5` |
| `005285` (`86.5 cm`) | `B_global` | `23.7 / 218.7` | `0.0` | `0.00` | `13.0 / 218.0 / 5902` | `0.445` | `40.05 (40.05 / 40.05)` | `0.323 / 20.6` |
| `005285` (`86.5 cm`) | `C_ik` | `0.00 / 0.0` | `0.0` | `0.00` | `14.9 / 136.4 / 1595` | `0.445` | `43.93 (43.28 / 44.30)` | `0.323 / 15.6` |
| `005285` (`86.5 cm`) | `D_ik_ae` | `1.16 / 4.0` | `5.1` | `42.26` | `14.9 / 138.6 / 1634` | `0.429` | `44.10 (43.36 / 44.52)` | `0.323 / 15.5` |
| `005285` (`86.5 cm`) | `E_ae_ctrl` | `454.7 / 854.1` | `28.5` | `48.03` | `17.5 / 131.8 / 1599` | `0.784` | `2.64 (2.52 / 2.71)` | `0.323 / 80.4` |

### 2.2 Generated 256-Item Dev Panel (`Q_103000_ema`) — Frozen vs. Re-Inferred Geometry

| Subset (`n`) | Cond | Frozen Contact Abs (mm) | Frozen Sole Pen (mm) | Re-Inferred Contact Abs (mm) | Re-Inferred Sole Pen (mm) | Root $|j_y|$ ($\text{cm/s}^3$) | Bone Diff (mm) | Air Cov (Re-Inf) / Max Air (cm) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Overall (256)` | `A_orig` | `27.31` | `4.67` | `27.31` | `4.67` | `6224` | `0.00` | `0.290 / 34.2` |
| `Overall (256)` | `B_global` | `5.43` | `0.00` | `6.65` | `1.36` | `11791` | `0.00` | `0.239 / 27.4` |
| `Overall (256)` | `C_ik` | `0.00` | `0.00` | `4.73` | `1.36` | `6204` | `0.00` | `0.248 / 29.6` |
| `Overall (256)` | `D_ik_ae` | `1.10` | `0.09` | `4.90` | `1.33` | `5947` | `15.78` | `0.247 / 29.6` |
| `Overall (256)` | `E_ae_ctrl` | `27.15` | `4.57` | `27.53` | `4.58` | `5941` | `14.31` | `0.288 / 34.0` |
| `Inv Stairs Top20` | `A / B / C / D` | `73.6 / 8.2 / 0.0 / 0.7` | `3.6 / 0.0 / 0.0 / 0.1` | `73.6 / 5.4 / 4.5 / 4.5` | `3.6 / 1.0 / 1.0 / 1.0` | `2244 / 5685 / 2246 / 2128` | `0 / 0 / 0 / 19.2` | `0.37 / 0.32 / 0.31 / 0.30` |
| `Stationary (24)` | `A / B / C / D` | `37.8 / 6.3 / 0.0 / 0.6` | `8.0 / 0.0 / 0.0 / 0.1` | `37.8 / 9.5 / 7.0 / 6.8` | `8.0 / 2.5 / 2.9 / 2.8` | `1738 / 3336 / 1737 / 1485` | `0 / 0 / 0 / 11.3` | `0.07 / 0.08 / 0.06 / 0.06` |
| `Walking (48)` | `A / B / C / D` | `31.1 / 5.5 / 0.0 / 0.7` | `4.4 / 0.0 / 0.0 / 0.1` | `31.1 / 5.8 / 4.2 / 4.2` | `4.4 / 1.2 / 1.2 / 1.1` | `2171 / 5386 / 2167 / 2074` | `0 / 0 / 0 / 14.9` | `0.31 / 0.30 / 0.27 / 0.27` |
| `Running (40)` | `A / B / C / D` | `13.6 / 3.8 / 0.0 / 1.6` | `2.1 / 0.0 / 0.0 / 0.1` | `13.6 / 4.9 / 3.5 / 4.2` | `2.1 / 0.5 / 0.5 / 0.5` | `11445 / 21599 / 11392 / 11167` | `0 / 0 / 0 / 16.5` | `0.50 / 0.39 / 0.44 / 0.44` |
| `Jumping (40)` | `A / B / C / D` | `25.8 / 5.9 / 0.0 / 1.6` | `3.9 / 0.0 / 0.0 / 0.1` | `25.8 / 6.9 / 4.2 / 4.6` | `3.9 / 1.3 / 0.9 / 0.9` | `14711 / 22430 / 14650 / 14066` | `0 / 0 / 0 / 17.5` | `0.34 / 0.18 / 0.29 / 0.29` |

- **AE round-trip**: `D_vs_C_mpjpe = 0.53 cm` overall (`1.26 cm` on `009035`, `1.07 cm` on `005285`), matching the unmodified AE control `E_vs_A_mpjpe = 0.53 cm`. `D_ik_ae` retains `96%` of the contact-height reduction (`27.31 -> 1.10 mm`) and `98%` of the penetration reduction (`4.67 -> 0.09 mm`), while AE decoding introduces `~15.8 mm` max bone-length distortion (`14.3 mm` in `E_ae_ctrl`).

---

## 3. Synchronized Before/After Animations

- Recorded staircase ascent (`009035`): [`anim_recorded_009035.gif`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase10c_ik_flattening/anim_recorded_009035.gif)
- Recorded staircase descent (`005285`): [`anim_recorded_005285.gif`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase10c_ik_flattening/anim_recorded_005285.gif)
- Generated invisible stairs (`panel_idx=91`): [`anim_gen_invisible_stairs_91.gif`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase10c_ik_flattening/anim_gen_invisible_stairs_91.gif)
- Generated jumping (`panel_idx=230`): [`anim_gen_jumping_230.gif`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase10c_ik_flattening/anim_gen_jumping_230.gif)

---

## 4. Sampler Integration Proposal (Do Not Activate Yet)

In [`MARDM.generate`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/models/MARDM.py#L210-L254), an outer MAR loop unmasks tokens across `timesteps` (18 steps), calling `forward_with_CFG` and [`DiffMLPs.sample`](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/models/DiffMLPs.py#L39-L56) on `is_mask` tokens. Because intermediate outer steps contain `mask_latent` placeholders and token-wise predictions are conditionally independent rather than a coherent complete motion, **temporal IK flattening cannot be applied to partially masked latents**.

**Smallest necessary modification (after `MARDM.generate` returns `latents` at `steps_until_x0 == 0`, or as an optional post-unmasking hook):**
1. Decode the complete unmasked sequence `phys = ae.decode(latents) * train_std + train_mean` and `joints = recover_from_ric_torch(phys)`.
2. Run unrestricted coherent B6 inference (`infer_b6_with_levels`) on each valid sequence `joints[bi, :T_m]` to obtain `(st_path, obs_heights, geom)`.
3. Apply `j_flat, _, _ = flatten(joints[bi, :T_m], st_path, geom, levels=obs_heights, floor=0.0)` with explicit `try/except (ValueError, RuntimeError)` fallback to `joints` if infeasible.
4. Convert back via `joints_to_hml67_from_reference(phys, j_flat)` (returning `phys_flat` directly avoids the `~15.8 mm` AE bone-length distortion; re-encoding via `ae.encode` is optional if downstream steps require latents).
