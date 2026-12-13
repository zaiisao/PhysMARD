# PhysMARD final-transition CFG tensor export

## Export scope

This is a separate diagnostic export for reverse index 49, which is DDPM diffusion timestep 0 in the existing 50-step sampler. It contains the conditional, unconditional, and CFG-guided direct-`z0` clean predictions for the existing 64-motion panel, checkpoints B and C, and seeds 712046 and 712047.

The saved baseline `x_t` at reverse index 49 was loaded from the matched sampler cache. For each checkpoint/seed pair, the frozen model reconstructed the single MAR=1 masked-context forward pass and evaluated the denoiser once at that saved timestep-0 state. No DDPM chain was rerun; G1–G3 were not rerun, and G4 was not implemented.

## Data location and shards

The 16 data shards and their manifest are at:

`/disk4/jaehoon/MARDM/analysis/cfg_jacobian_guidance/final_transition_export/`

Each checkpoint/seed combination has four files, covering 16 row slots apiece: `panel00-15`, `panel16-31`, `panel32-47`, and `panel48-63`. Row slots refer to the panel sorted by `panel_index`; the actual `panel_indices` and `motion_ids` are stored in each file. All 16 NPZ files are 2,765,656–2,977,263 bytes, below the 18 MB transfer limit. Combined shard size is 46,292,818 bytes. For easier phone transfer, four ZIP bundles group each checkpoint/seed's four shards; they are 11,591,901–11,592,569 bytes each.

- `B_VLB_seed712046_reverse49.zip` — 11,591,901 bytes
- `B_VLB_seed712047_reverse49.zip` — 11,592,221 bytes
- `C_VLB_seed712046_reverse49.zip` — 11,591,999 bytes
- `C_VLB_seed712047_reverse49.zip` — 11,592,569 bytes

Each shard contains:

- `conditional_z0`, `unconditional_z0`, `guided_z0`: `[16, 49, 512]`, float16.
- `saved_guided_z0`: the corresponding guided clean prediction captured in the original baseline sampler trace, for parity checks.
- `x_t`: the saved noisy latent input at the final transition.
- `valid_token_mask` `[16,49]`, `frame_mask` `[16,196]`, frame and token lengths, captions, motion IDs, and panel indices.
- Seed, checkpoint identity and SHA-256, source noise-bank hash, token-order hash, guidance scale, reverse index, diffusion timestep, and DDPM posterior-mean coefficients.

The latent tensors use the frozen autoencoder's latent coordinates, with no feature-space normalization applied. Entries at invalid padded tokens are zero; use `valid_token_mask` when comparing or computing statistics. Guidance is CFG scale 2.75:

`guided_z0 = unconditional_z0 + 2.75 * (conditional_z0 - unconditional_z0)`

At diffusion timestep 0, the actual posterior-mean coefficients are `coef1=1.0`, `coef2=0.0`.

## Checkpoint and input provenance

Both checkpoints are the historical EMA direct-`x0` checkpoints used in the CFG investigations, with 101000 updates; they are not Stage 6 arms.

| Model | Checkpoint SHA-256 | Seed 712046 noise-bank SHA-256 | Seed 712047 noise-bank SHA-256 |
|---|---|---|---|
| B | `9eb626d6697d16d602737338d5267185ad015f42b5ded2d051c180d5e3147419` | `893d55a1e8b6df6c5e1a5104c4165fab24b186a839ed79b405101cd46e8ad2ac` | `c56af028645a1ad10bcfa1e84dd9fb2df1c3181aac11855062b30b3a2730ca1b` |
| C | `f7588cb6ebe1879820527fd429b23c68e4f2435d52d421cd63435f5755eba706` | `893d55a1e8b6df6c5e1a5104c4165fab24b186a839ed79b405101cd46e8ad2ac` | `c56af028645a1ad10bcfa1e84dd9fb2df1c3181aac11855062b30b3a2730ca1b` |

Extraction used the verified RTX A6000 GPU 2. Other GPU processes were left undisturbed.

## Validation

- All 16 NPZ files load, have the expected tensor shapes and float16 types, and are below 18 MB.
- Each model/seed combination covers all 64 unique panel motion IDs once, with consistent valid-token masks and panel ordering.
- Fresh guided predictions compared against saved baseline guided predictions have maximum absolute difference `0.0078125` and worst shard RMS difference `0.000101782` in float16 coordinates.
- The maximum difference between the guided tensor and the CFG formula computed from the exported float16 conditional/unconditional tensors is `0.017578125`; this reflects float16 quantization after guided values were formed in float32.
- All tensors are finite on valid tokens. The per-shard validation values, hashes, and sizes are in `manifest.json`.

## Reproduction

The extraction script is `experiments/from_scratch/scripts/extract_cfg_final_transition.py`. It requires the original project environment and the two checkpoint files but accepts paths for the panel manifest, saved cache, and export directory. It reads the saved reverse-49 `x_t` states and performs only the final denoiser forward pass; it does not run a sampling chain.
