# Implementation and execution notes

## Distillation target

Arm C reuses the existing smooth `rho=20` fixed-intent support correction.
The teacher makes a coherent clean-motion estimate from its predicted x0 at
selected tokens and recorded clean latents at context tokens. The oracle uses
the fixed P3 contact path and geometry. Only selected tokens are corrected.
The AE remains frozen, while gradients in training pass through the student
denoiser path. The correction is a training target and is disabled in native
generation.

## Optimization and restoration

The P0 EMA state supplied the common contact initialization over the
S2-B-derived base model. Fresh identical AdamW states were initialized for
all arms because the saved P0 optimizer state does not cover the expanded
trainable parameter subset. Raw and EMA parameter states, optimizer state,
RNG state, data-order cursor, and checkpoint history are saved off Git.

The single-batch coefficient calibration set the shared B/C distillation
weight to `0.291686683340165`, corresponding to a 5% weighted auxiliary/native
gradient norm ratio at initialization. It was not continually renormalized.
Later per-update component gradient ratios were not recorded independently,
so the initial ratio should not be treated as a guaranteed training-wide cap.

## Runtime robustness change

The training driver retried once only when a stochastic mask draw selected no
valid tokens. Other errors and zero-length contexts still fail immediately.
The retry count is recorded. All arms resumed from their saved +100 states,
retaining their matched initialization, optimizer state, and RNG state.

## Native evaluation compatibility fixes

The worktree intentionally does not duplicate shared repository assets. The
evaluation uses the canonical GloVe path from the main checkout when needed.
Evaluator dimensions were corrected to match the saved HumanML3D motion
encoder checkpoint, whose hidden size is 1024. Word and POS arrays are cast to
float32. Samples are sorted by caption length using the same ordering required
by `pack_padded_sequence`. The generated panel remains paired across arms.

The repository's evaluator returns motion embeddings and retrieval rows in
descending motion-length order. Per-motion R-precision and matching distance
are mapped back to panel order before joining physical metrics. Panel-level
means are invariant to this mapping. Root speed is computed from already
frame-rate-scaled velocities and is not scaled a second time.

These changes affect evaluation loading, ordering, and reported units. They do
not alter the model, sampler, generated motions, training objectives, or
checkpoint parameters. Full generated arrays were saved after the required
runtime corrections. Earlier failed attempts produced no valid comparison
results and are excluded.
