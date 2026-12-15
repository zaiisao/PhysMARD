# Implementation notes

## Frozen initialization and trainable set

The common state is the H2 base used by the P0 campaign, overlaid with the P0 raw trainable deltas. This preserves the raw weights that own the saved AdamW moments. The EMA shadow is initialized using the corresponding P0 EMA deltas. The trainable set is the same 18 contact-conditioning and conditioning-facing diffusion-head parameters saved in P0. The autoencoder, P3 posterior, geometry model, text encoder, and remaining generator backbone are frozen.

The initial checkpoint hash is recorded in `CONFIG.json` and the preflight manifest. The P0 checkpoint format retains the optimizer, stream order, cursor, RNG, and both raw and EMA deltas.

## Normalized sticking coordination

The code uses the existing rotation-aware support-point velocity decomposition. For each support point, `U` is horizontal root velocity, `W` is world-oriented relative support velocity, including heading rotation, and `V = U + W` is world support velocity. Only adjacent valid frames with the same persistent sticking state (state IDs 1, 3, or 5) contribute. Sliding and airborne transitions are excluded.

The denominator uses predicted root and relative component energies plus the frozen 1%-of-reference component-energy stabilizer and `1e-5`, matching the normalized-sticking screening implementation. Neither predicted component is detached. The training logs include root, relative, and world sticking energies and the denominator to expose suppression or denominator exploitation.

## Sampled-motion path

Arm C executes the native direct-xstart DDPM transition (`gen_diffusion.p_sample`) and uses two MAR passes. The first full-mask pass and the reverse prefix run without a graph. The second pass uses a fixed reveal set corresponding to a late MAR iteration. Gradients pass through the final K reverse steps, implemented with activation checkpointing and preserved random state. K=3 was selected after K=3 and K=5 gave nearly identical preflight responses. This is truncated trajectory differentiation, not an exact gradient through all reverse or MAR steps.

The fixed-input full reverse-chain check matched the repository `p_sample_loop` exactly, with maximum absolute difference zero. The preflight restored parameters, optimizer state, EMA, and RNG exactly. It used inherited P0 AdamW state and measured reversible optimizer steps.

## Corrected physical scaling and tail depth

`decode()` returns denormalized physical 67D features. `physical_parts()` now accepts that physical representation without applying normalization again. In `coord_stats()`, the reference AE input is denormalized once before passing into the same physical recovery path. This contract is shared by one-step, two-call, sampled training, and preflight evaluation callers.

`reverse_chain()` now requires keyword-only `total_k` and `checkpoint_tail`, removing the unused positional argument that previously shifted `K` into the wrong parameter. It asserts that exactly `K` reverse transitions run with gradients enabled. Regression tests observe distinct K=3 and K=5 tails and different autograd graphs.

These fixes changed auxiliary calibration materially. The corrected 10% gradient-ratio coefficients are 0.0039351326 for B and 0.0472660179 for C with K=3. The K=5 diagnostic coefficient is 0.0422534272. They supersede the previous coefficients, which are retained only in historical preflight artifacts.

## Compatibility fixes

The campaign required correcting two existing `forward_with_CFG` shape assumptions for CFG=1 with selected tokens. The mask duplication and latent scatter now branch on whether an unconditional CFG batch exists. The optimizer loader also moves saved Adam moments to the parameter device after moving the model. These changes preserve checkpoint values and allow requested CFG=1 evaluation. No architectural or objective changes were made to the pretrained model.
