# Temporal diffusion head preflight

## Device and provenance

Preflight ran in the repository's `.conda_env_acmdm` Python environment, PyTorch 2.2.0, CUDA 12.1, on NVIDIA RTX A6000 GPU 0. Host GPUs 0 and 2 were available; GPUs 1 and 3 remained occupied by unrelated workloads and were not touched. The project environment reports CUDA available and four devices when run outside the sandbox.

The official MARDM-DDPM-XL raw checkpoint SHA-256 is `142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526`; the frozen AE SHA-256 is `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`. Mean/Std hashes and panel provenance are recorded in `manifests/reproducibility.json`.

## Exact zero-initialization parity

With fixed inputs and RNG, baseline and adapter-enabled MARDM training losses matched exactly for two seeds under each arm. Maximum absolute loss difference was 0.0 for T0 and T1.

Native generation used two variable-length examples and matched the baseline exactly for T0 and T1 across MAR=1/18 and CFG=1/4.5. Maximum latent absolute difference was 0.0 in all eight comparisons. The same test exercised the CFG=1 mask path.

The training loss parity call uses the original stochastic mask, timesteps, diffusion noise and text-conditioning dropout draws reset to the same seed. This is an implementation parity check, not a held-out accuracy result.

## Temporal communication

On a controlled adapter-only Jacobian probe, maximum cross-motion derivative was zero for both adapters. T0 had zero derivative from any other time position. T1 had a nonzero neighbor derivative (`0.0714` maximum in the probe) within two positions and zero direct derivative beyond that radius. This verifies the adapter's structural receptive field; pretrained MLP and MAR context are not counted as adapter-induced communication.

## Reversible stability check

A synthetic batch of four sequences (latent length 49) used the original MARDM loss and an AdamW adapter-only step at `1e-4`, betas `(0.9, 0.99)`, weight decay `1e-5`. For T1: loss `1.69514`, gradient L2 norm `0.01611`, parameter displacement L2 `0.02412`. After the step, the same-batch loss was `1.69507`; adapter epsilon-output RMS was `0.0002803` against base epsilon RMS `1.5281` (ratio `0.000183`). The zero initial adapter output is expected because the final adapter projection is initialized to zero. This brief check supports numerical stability but does not establish learning efficacy.

## Parameter matching

For hidden width 1,792, T0 has 124,803 trainable parameters and T1 has 125,248, a 0.36% difference. The difference comes from the pointwise control's one extra bottleneck channel; no unused parameters are included.

Machine-readable measurements: `PREFLIGHT_REPORT.json`. The exact environment and checkpoint/panel hashes are in `manifests/reproducibility.json`.
