# ACMDM Foundation Evaluation — Executive Summary

## Recommendation

**Maintain both MARDM and ACMDM for now (Option C).** The available evidence supports testing both representations, not switching the research foundation. The official ACMDM-S checkpoint is a latent flow-matching model whose decoder emits absolute 22-joint coordinates. It removes MARDM RIC’s explicit integrated-root recovery path, but its frozen AE has substantially larger derivative errors despite lower position error. Neither the pretrained comparison nor the small decoder probe establishes that ACMDM gives better physical-gradient behavior.

## Evidence so far

- **Coordinate parity:** the paired 128 panel matches the original HumanML3D 67D features to mean RMSE `3.49e-9` and max `1.42e-8`; canonical RIC recovery matches source XYZ to mean `3.23e-8 m` after one clipwise yaw/XZ alignment.
- **Frozen AE reconstruction:** ACMDM lowers world position RMSE (`4.45 mm` vs MARDM `11.89 mm`) and root position error (`2.43 mm` vs `20.17 mm`) but raises all-joint velocity RMSE (`0.091` vs `0.030 m/s`), acceleration RMSE (`2.44` vs `0.869 m/s²`) and GT preprocessing-contact-foot velocity RMSE (`0.0757` vs `0.0301 m/s`). Root/relative-limb error cancellation remains measurable in both systems and is stronger in MARDM AE output.
- **128-motion generation screen:** ACMDM CFG3 improves paired text-motion matching, R-Precision@3 and MotionCLIP alignment relative to the reused raw-weight original MARDM-DDPM sample at CFG1, but has higher acceleration, high-frequency residual and bone-length variation. CFG1 has much lower root travel, which is not sufficient evidence of better coordination. Screening FID is too small-panel-sensitive for benchmark claims.
- **Frozen physical gradients:** matched-coordinate gradient paths exist through both decoders. Nine-motion clean-latent probes show small steps can improve derivative reconstruction and fixed B6 emission score, while larger steps become nonlinear and can worsen reconstruction or penetration. This is not enough to establish a population-level correction advantage.
- **Standard test evaluation:** native 20-repeat HumanML3D test protocols for ACMDM-S (CFG3) and original MARDM-DDPM-XL (CFG4.5) are currently running on GPUs 0 and 2. Their aggregate metrics and runtime will be appended to the main report when complete.

## Main limits

The paired generation panel is a screening panel, and identical seed labels do not produce bitwise-matched noise across distinct samplers. It also contrasts raw original MARDM with EMA ACMDM; the standard test runs use EMA for both. The two pretrained systems differ in objective, AE, normalization, and model architecture. Direct-XYZ pretrained weights and ACMDM-XL weights were unavailable. The physical decoder probe uses nine motions; denoiser-level noise-dependent gradients and a controlled representation ablation remain outstanding.

See [the full report](ACMDM_FOUNDATION_EVALUATION_REPORT.md), compact per-motion results, source scripts and manifests in this directory. No training or fine-tuning was performed.
