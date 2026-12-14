# Causal cross-token dependency intervention

This branch tests, without training or changing model parameters, whether cross-token dependencies contribute to the physical difference between native MARDM at MAR=1 and MAR=18. See [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) and [TOKEN_DEPENDENCY_INTERVENTION_REPORT.md](TOKEN_DEPENDENCY_INTERVENTION_REPORT.md).

## Decision

Destroying MAR=18 token dependencies reproduced most of its advantage on independent near-ground speed, lag-4 displacement, B6 sticking speed, and root-foot cancellation. Transferring dependencies from an independent MAR=18 latent ensemble to MAR=1 improved the physical metrics, but recovered only about 26–32% of the reliable baseline gaps; every primary restoration interval stayed below the provisional 50% threshold. The negative restoration and whole-sequence sham checks behaved as controls, and MAR=1 itself changed little under token permutation. This supports dependencies as a contributing mechanism, but **does not justify a new dependency-aware training direction yet**.

## Reproducibility

Scripts are under this directory. The full latent source ensembles, decoded motion features, and per-motion metrics are stored on research storage at `/disk4/jaehoon/MARDM/token_dependency_intervention/`. `results/storage_manifest.json` records their hashes and sizes. The compact assignments, per-motion metrics, summaries, and visualizations are checked into this branch; the 100 MB latent archive and 541 MB decoded archive remain external to Git.

The source latent arrays are `[caption=16, sample=32, token=49, latent=512]`, zero padded after each caption's valid token length. The independent decoded feature arrays are `[32,196,67]` per caption-condition key; they contain denormalized HumanML3D features with zero padding after the valid frame length. HumanML3D mean/std, checkpoint hashes, prompt selection, seeds, device, and exact valid lengths appear in the result manifests.

Intervention assignments map each output sample row and valid token position to a source sample ID. At every valid position, assignments are a permutation of all 32 IDs. `apply()` verifies bitwise inverse recovery, and `verify_artifacts.py` rechecks all stored assignment maps. Therefore, the empirical vector multiset—including every latent channel—is exactly conserved at every token position. The decoded results can be recreated from the source latent arrays and assignment archive.

## Commands

Use the project Python environment and repository root on `PYTHONPATH`:

```sh
PYTHONPATH=. python experiments/token_dependency_intervention/token_dependency_interventions.py --selftest
PYTHONPATH=. python -m unittest experiments.token_dependency_intervention.tests.test_interventions
PYTHONPATH=. python experiments/token_dependency_intervention/generate_ensembles.py --device cuda:0 --samples 32
PYTHONPATH=. python experiments/token_dependency_intervention/apply_and_decode.py --device cuda:2
PYTHONPATH=. python experiments/token_dependency_intervention/score_outputs.py --device cuda:2
PYTHONPATH=. python experiments/token_dependency_intervention/summarize_results.py --bootstrap 5000
PYTHONPATH=. python experiments/token_dependency_intervention/verify_artifacts.py
```

The official MARDM `forward_with_CFG` path has a CFG=1 mask duplication/reshape bug. `generate_ensembles.py` locally supplies a conditional-only CFG=1 method that samples only the selected tokens and fills them into the current latent sequence. It leaves the official MAR schedule, diffusion sampler, weights, and all model parameters unchanged. CFG=1 parity at the model equation is exact conditional selection. GPU 0 was used for generation and GPU 2 for AE/B6/evaluator inference; vLLM GPUs 1 and 3 were left untouched.

The supplied `token_dependency_interventions.py` does no generation, decoding, physical scoring, or training. Its transport cost is unscaled latent-vector inner-product matching; no physical or B6 metrics enter assignment optimization.
