# PhysMARD — Phase 8A: Anchor Gradient Source Audit

## 1. Summary Conclusion: Both Implementation Errors and Mathematical Amplification
1. **Implementation error (12.5× scale inflation in Phase 4/5 single-batch diagnostics only)**:
   - `run_optimization_diagnostic.py` and `run_phase5_d_tempered_preflight.py` supplied stratified `t_seq` ($K_{\text{ep}} = 8$ out of $B = 32$) without `timestep_probs`, causing `EndpointPhysicalObjective.forward` to fall back to uniform `mc_weight = 50.0` instead of $B / K_{\text{ep}} = 4.0$ on $t=0$ (a **12.5×** inflation of endpoint gradients). `train_run.py` always passed `t_probs`, so training runs were unaffected.
2. **Mathematical amplification (53.6× at generator parameters, 72.2× across cumulative root integration)**:
   - Even with `timestep_probs` corrected, untempered anchor generator gradients (`65.94`) remain **53.6× larger** than velocity (`1.23`) and **44.9× larger** than VLB (`1.68`).
   - Stage decomposition and analytical constant-drift proofs show that **cumulative root integration (`cumsum(root)`)** amplifies anchor gradients from $O(n^{3/2})$ at world positions to $O(n^{5/2})$ at root velocity channels (vs. $O(n^{1/2})$ for velocity), concentrating **>99% of anchor gradient norm in long episodes ($\ge 1.5\text{ s}$)**.

## 2. Exact Code Changes & Parity Verification
- [models/endpoint_reconstruction.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/models/endpoint_reconstruction.py):
  - Fixed `recover_from_ric_torch` slicing from `4:64` (21 joints) to `4:67` (all 22 HumanML3D joints).
  - Fixed `infer_coherent_b6_supervision` so `geom` is sampled with a dedicated `geom_gen` seeded identically to `ui_module.foot_potentials(..., samples=1, seed=seed)`, guaranteeing the exact same geometry draw is used for contact-path inference and physical residuals (using `seed + 1` for `path_gen`).
- [run_optimization_diagnostic.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_optimization_diagnostic.py) & [run_phase5_d_tempered_preflight.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_phase5_d_tempered_preflight.py):
  - Passed explicit `timestep_probs` matching `t_seq` ($p(0) = 8/B$, $p(t \ge 1) = (B - 8)/(49 B)$).
- [tests/test_endpoint_objective.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/tests/test_endpoint_objective.py):
  - Added `test_13_recover_from_ric_forward_and_gradient_parity` against `utils.motion_process.recover_from_ric(x, 22)` (`atol=1e-5`). **`ALL 13 VERIFICATION CHECKS PASSED.`**

## 3. Before vs. After Single-Batch Gradient Measurements (96k Checkpoint)

| Metric | Before (omitted `timestep_probs`) | After (corrected `timestep_probs`, `geom`, `4:67`) |
|---|---:|---:|
| `grad_norm(A)` | `0.0096` | `0.0096` |
| `grad_norm(B)` | `15.7247` | **`1.6814`** |
| `grad_norm(C)` | `23.7717` | **`2.1844`** |
| `grad_norm(D)` | `941.7948` | **`75.5329`** |
| `||g_phys_C||` (`C - B`) | `17.1863` (ratio `1.093`) | **`1.3569`** (ratio `0.807`, `cos(B,C) = 0.789`) |
| `||g_phys_D||` (`D - B`) | `940.9260` (ratio `59.84`) | **`75.4265`** (ratio `44.86`, `cos(B,D) = 0.075`) |
| 10-step `D` `joint_rmse_cm` | `3.738 cm` | **`4.084 cm`** (still unstable) |

*(Note: `lambda_anchor = 0.033151` in `d_tempered_preflight.json` is a ratio of physical gradients and is invariant to the `12.5×` factor.)*

## 4. Stage-by-Stage & Duration-Stratified Gradient Decomposition
From [run_phase8a_anchor_audit.py](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/scripts/run_phase8a_anchor_audit.py) ([phase8a_audit_results.json](file:///home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/phase8a_audit/phase8a_audit_results.json)):

| Stage | Velocity `||g||` | Anchor `||g||` | Ratio (`Anc / Vel`) |
|---|---:|---:|---:|
| 1. World support positions `p_horiz` | `1.738` | `0.673` | `0.39×` |
| 2. Root channels (`phys_ep[..., 0:4]`) | `1.501` | **`48.587`** | **`32.36×`** |
| 3. Local joints (`phys_ep[..., 4:67]`) | `1.623` | `0.589` | `0.36×` |
| 4. Decoded latents `z_ep` | `0.133` | `2.118` | `15.91×` |
| 5. Generator parameters (`mardm`) | `1.230` | **`65.943`** | **`53.60×`** |

- **By episode duration** (`generator_grad_norm`):
  - `short (< 0.5 s, 32 ep)`: Velocity `0.620`, Anchor `0.088` (`0.14×`).
  - `medium (0.5–1.5 s, 22 ep)`: Velocity `0.559`, Anchor `0.462` (`0.83×`).
  - `long (>= 1.5 s, 9 ep)`: Velocity `0.809`, Anchor **`53.734`** (**`66.46×`**).

## 5. Analytical Constant-Drift Verification vs. Autograd
For constant horizontal drift $\mathbf{v}$ ($1\text{ cm/frame}$) over $n$ frames:
- **Direct positions**: $\|\nabla_{\mathbf{p}} R_\Delta\|_2 = 2\sqrt{2}\|\mathbf{v}\|$ ($O(1)$) vs. $\|\nabla_{\mathbf{p}} R_a\|_2 = 2\|\mathbf{v}\|\sqrt{n(n^2-1)/12}$ ($O(n^{3/2})$).
- **Cumulative root integration** ($\mathbf{p}_t = \sum_{s<t} \mathbf{u}_s$): $\|\nabla_{\mathbf{u}} R_\Delta\|_2 = 2\sqrt{n-1}\|\mathbf{v}\|$ ($O(n^{1/2})$) vs. $\|\nabla_{\mathbf{u}} R_a\|_2 = \|\mathbf{v}\|\sqrt{n(n^4-1)/30}$ ($O(n^{5/2})$).
- Verified at $n \in \{10, 40, 100, 196\}$ against PyTorch autograd to `< 1e-6`: at $n = 196$, autograd matches analytical exact values (`vel_u = 0.279285`, `anc_u = 981.927789`, ratio `3,515.87×` before $\sigma^2$ scaling).
