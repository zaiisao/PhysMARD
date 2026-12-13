# PhysMARD — Jacobian-Aware CFG: Causal Sampling Validation

## Status: STOPPED AT G1 INPUT/PARITY GATE

This branch contains a preflight review only. No Jacobian-aware sampler modification, generation, training, checkpoint edit, or Stage 6 access was performed. G1 parity could not be run because the user-referenced `physmard_cfg_gauss_newton_results.zip` was not present in the workspace, `/tmp`, or the searched home directories. Its seven-dimensional Krylov implementation, inputs, numeric outputs, and limitations therefore could not be inspected. Per the requested stop rule, G2–G4 were not started.

The archive is also required to settle details that must not be guessed: the exact residual vector and contact weights, Rayleigh normalization, Krylov initialization/basis and stopping rule, lambda scaling, masks, latent units, normalization arrays, decoder precision, and expected parity tolerances.

## Branch review

| Branch | Reviewed evidence | Consequence for this study |
|---|---|---|
| `research/cfg-scheduling` | Existing inference-only CFG schedule implementation and matched-noise 64-motion screen for B/C, two seeds. | Useful limited-interval practical baseline. Schedule indexing is sampler reverse progress and must be mapped to the actual cosine DDPM posterior coefficients. |
| `research/cfg-projected-guidance` | Full-panel CFG degradation audit and `cfg_constraint_local_derivative.py`. The committed report says no projected-guidance sampler pilot was run. The local preflight fixes a conditional-derived contact/geometry active set, forms explicit residual Jacobians for four representatives, and tests a damped first-order normal/tangent decomposition. | This is not the supplied seven-dimensional matrix-free Gauss–Newton implementation and cannot replace its parity check. The source also requires CUDA and server-local teacher/evaluator dependencies. |
| `research/cfg-causal-intervention` | Reference commit `44d8b065528637d4952ebc35a5e8f33723a31e71`; B2 matched local reverse interventions at indices 8/24/41 and B3 early/late MAR18 final comparisons. | Suitable causal baseline and source of exact saved x_t/posterior means for B2. Both 101k EMA checkpoint hashes and two seeds are recorded in manifests. |

The `research/cfg-jacobian-guidance` branch already exists as a clean worktree based on the specified causal-intervention reference commit.

## G1 status

The causal state archives show bitwise-matched current x_t for baseline and local interventions at B2 states, and the CFG-direction supplement contains algebraically recovered conditional/unconditional clean predictions for four representative motions. Those artifacts do not include the supplied local Gauss–Newton result tensors or implementation. They cannot establish decoder/Jacobian parity against the claimed offline results.

The previous projected-guidance local derivative preflight is materially different from the requested method: it constructs an explicit residual-by-latent Jacobian for four examples, solves a damped residual-space system, uses a 2 cm residual scale for both height and displacement terms, and does not implement the supplied seven-dimensional Krylov approximation or Rayleigh-normalized relative strengths. Reusing it as a substitute would change the experiment definition.

No parity claims are made for JVP/VJP consistency, Krylov residual, normalization, decoder/world-joint reconstruction, token masking, equal-norm behavior, contact-weighted displacement, root–foot cancellation, cosine, runtime, or memory.

## Runtime environment

- Intended MARDM Python: Python 3.10.13, PyTorch 2.2.0, CUDA build 12.1.
- `torch.cuda.is_available()` returned `False`; device count was 0 and PyTorch warned it could not initialize NVML.
- `nvidia-smi` failed: “couldn't communicate with the NVIDIA driver.”
- A process listing for Python/training/Stage 6 jobs found no matching process. No process was signalled or stopped.

No GPU execution was possible in this environment. CPU-only work was limited to file and source inspection. Since the missing archive alone prevents the required G1 parity gate, no attempt was made to approximate its numerical outputs on CPU.

## Required to resume

Provide `physmard_cfg_gauss_newton_results.zip` or an accessible path to it. Once available, inspect its implementation and exact inputs, reproduce the fixed G1 cases on a CUDA-visible environment with the original checkpoints and normalization assets, report parity diagnostics, and proceed to G2 only if those parity checks pass. Do not continue to G2–G4 by substituting the older first-order projection code.

## No sampling results

There are no new per-motion/per-transition measurements, paired intervals, generated motions, runtime/memory measurements for the Jacobian-aware method, or visualization outputs in this preflight report. The stop decision is methodological: required parity inputs are unavailable and G1 is an explicit gate.
