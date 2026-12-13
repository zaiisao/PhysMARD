# Stage 6b optimizer audit artifacts

This directory contains the E2 contact-independent temporal-likelihood audit. The work is inference and reversible one-step analysis only. It does not train or save model weights, add B6 supervision, or modify Stage 6 outputs.

## Files

- `E2_STAGE6B_OPTIMIZER_AUDIT.md` — findings, limitations, and the decision gate.
- `e2_numerical_summary.json` — paired held-out bootstrap summaries, per-motion responses, first-16 batch gradients, optimizer moments, and update measurements.
- `e2_manifest.json` — provenance, calibration/held-out identifiers, normalization hashes, and SHA-256 and byte-size entries for every tensor shard.
- `../probabilistic_trajectory_likelihood/derivative_likelihood_calibration.json` — separately fitted world-velocity and root-relative acceleration marginal variances and per-motion NLLs.
- `../../scripts/audit_stage6b_optimizer.py` — exact first-16-batch replay, component gradients, parameter updates, reversibility checks, and tensor export.
- `../../scripts/audit_stage6b_derivative_likelihoods.py` — CPU-only marginal variance calibration from the saved Stage 5 panel.
- `../../scripts/summarize_stage6b_optimizer.py` — paired summaries and archive manifest generation.

The full numerical replay and 128 ZIP tensor shards are on the research result volume:

`/disk4/jaehoon/MARDM/analysis/stage6b_optimizer_diagnostics/`

The replay JSON is `stage6b_replay_results.json`; tensor shards are in `tensor_archives/`. Each shard is an independently readable ZIP and is smaller than 18 MB. The maximum shard is recorded in `e2_manifest.json`. The manifest lists each archive hash. Full tensor archives are kept outside Git; the report, scripts, manifest, and compact summaries are committed here.

## Tensor contents and conventions

Each shard contains one batch-row slice. Shapes are listed per shard; concatenate shard rows in filename order to restore each batch. Tensors are stored as NumPy `.npy` members inside the ZIP.

| Member | Shape per row | Meaning |
|---|---|---|
| `target_latents.npy` | `[49,512]` | Frozen AE encoded reference `z_0`. |
| `predicted_clean_latents.npy` | `[49,512]` | Direct clean-latent denoiser prediction. |
| `current_noisy_latents.npy`, `diffusion_noise.npy` | `[49,512]` | `z_t` and the matched Gaussian input noise. |
| `masked_input_latents.npy` | `[49,512]` | Exact MAR input after random and mask-token replacements. |
| `valid_mask.npy`, `selected_token_mask.npy`, `context_token_mask.npy` | `[49]` | Valid, selected/masked, and visible valid tokens. |
| `timestep_indices.npy`, `inverse_timestep_probabilities.npy` | scalar | Integer DDPM index and Monte Carlo inverse probability. |
| `frame_lengths.npy`, `sample_indices.npy`, `motion_keys.npy`, `crop_starts.npy`, `captions.npy` | scalar/string | Original loader identity, frame length, and sampled crop metadata. |
| `recorded_normalized_motion.npy`, `recorded_physical_motion.npy` | `[196,67]` | AE input and inverse-normalized HumanML3D features. |
| `recorded_world_joints.npy`, `decoded_coherent_world_joints.npy` | `[196,22,3]` | Reference and decoded coherent world-space joints in metres. |
| `decoded_coherent_features_physical.npy` | `[196,67]` | Decoded motion after inverse training normalization. |
| `latent_gradient_*.npy` | `[49,512]` | Gradient with respect to the predicted clean latent for each objective component. Computed in float32 and exported as float16. |
| `normalization_mean.npy`, `normalization_std.npy` | `[67]` | Exact HumanML3D training normalization arrays. |

The latent canvas is 49 tokens at the frozen 4× temporal AE stride; the motion canvas is 196 frames and 67 features. Features are HumanML3D root angular velocity (radians/frame), root planar velocity (metres/frame), root height (metres), followed by 21 root-relative joints (metres). World-space joints use metres. Temporal differences in the new likelihoods are per frame (20 FPS source data, with no multiplication by FPS).

`motion_keys` retain dataset caption-segment prefixes (for example, `T_M010711`). `crop_starts` are the exact random start indices within the materialized entry returned by the official `Text2MotionDataset`; the recorded array is the exact cropped and padded sample. `sample_indices` index the saved official train dataset ordering.

## Checkpoint and normalization provenance

The matched state is `/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar`, at `total_it=101000`. It supplies raw/EMA MARDM, inherited AdamW and scheduler states, epoch order/cursor, and RNG state. All four Stage 6 arms used this same parent. The replay is for C's explicit direct-z0 VLB plus normalized trajectory objective; the A/C sample and stochastic streams match for the first 16 updates.

Training motion normalization uses `/disk4/jaehoon/HumanML3D/Mean.npy` and `Std.npy`; their hashes and exact values are in the external replay JSON and their hashes are in the manifest. The Stage 5 evaluation panel is first returned to physical HumanML3D features using the evaluation statistics, then normalized with these training arrays before AE encoding. Do not substitute the evaluation statistics for the training arrays.

The full tensor exports use float16 to keep the portable shards small. The replay, gradient calculations, and optimizer updates use float32. The external JSON records the source commit, checkpoint, sample/noise hashes, exact normalization arrays, and device details.

## Reproduction

Run from the repository root with the project's MARDM environment and the registered checkpoints/data available. The replay uses four visible CUDA devices for parallel reversible response evaluation; it shares GPU allocations without stopping other processes:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 /disk4/anaconda3/envs/MARDM/bin/python \
  experiments/from_scratch/scripts/audit_stage6b_optimizer.py --device cuda:0
```

This replays only the first 16 saved batches, then evaluates reversible one-step parameter changes. It does not call the training loop or write checkpoints. Marginal likelihood calibration can be rerun on CPU:

```bash
/disk4/anaconda3/envs/MARDM/bin/python \
  experiments/from_scratch/scripts/audit_stage6b_derivative_likelihoods.py
```

The separately fitted velocity and acceleration variances are marginal calibrations of deterministic transforms of one position residual. They must not be summed as independent likelihoods. The joint velocity–acceleration objective is intentionally absent.
