# Temporal diffusion head experiment

This directory contains the implementation, preflight, training and evaluation
artifacts for the controlled T0/T1 study. The full experimental question and
constraints are in [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md); code-level details
are in [IMPLEMENTATION_AUDIT.md](IMPLEMENTATION_AUDIT.md).

## Arms

- **T0:** token-wise residual adapter, receptive field 1, bottleneck 33,
  124,803 trainable parameters.
- **T1:** local temporal residual adapter, receptive field 5, bottleneck 32,
  125,248 trainable parameters.

Both adapters are zero-output initialized and inserted into the pretrained
inner DDPM denoiser. The original MARDM, AE, MAR Transformer and text encoder
are frozen. The objective remains the native epsilon-prediction diffusion
loss. No contact or physical losses are used.

## Reproduction

Use the repository's ACMDM research Python environment (PyTorch 2.2.0,
CUDA 12.1) and a visible NVIDIA GPU. The scripts deliberately fail if CUDA is
unavailable for training or generation. `common.py` identifies the expected
HumanML3D data and pretrained MARDM/AE files; `manifests/reproducibility.json`
records their SHA-256 hashes. Evaluation arrays and adapter checkpoints are
stored outside Git under `/disk4/jaehoon/MARDM/temporal_diffusion_head/`.

From the repository root:

```bash
PYTHONPATH=. python experiments/temporal_diffusion_head/preflight.py
PYTHONPATH=. python experiments/temporal_diffusion_head/train_temporal_head.py \
  --device cuda:0 --seed 3407 --batch-size 64 --updates 1000 --lr 1e-4
PYTHONPATH=. python experiments/temporal_diffusion_head/evaluate_heldout_denoising.py
PYTHONPATH=. python experiments/temporal_diffusion_head/generate_grid.py \
  --step 1000 --seed 7011 --limit 64 --device cuda:0
PYTHONPATH=. python experiments/temporal_diffusion_head/analyze_results.py
PYTHONPATH=. python experiments/temporal_diffusion_head/summarize_categories.py
PYTHONPATH=. python experiments/temporal_diffusion_head/build_artifact_manifest.py
python experiments/temporal_diffusion_head/plot_mar_recovery.py
```

For the original study, repeat the grid command at step 100, 300 and 1000;
use seeds 7011 and 7012 at step 1000. The saved grid JSON manifests identify
all archive hashes and generation settings. B6 and independent geometry
results are produced with `experiments/root_detached_physical_supervision/
score_panel.py`; semantic metrics use `evaluate_quality_panel.py`.

## Artifacts

- `results/training.jsonl`, `training_curves.csv`: paired training history.
- `results/heldout_denoising/`, `results/context_noise/`: held-out
  denoising and context/noise factorial results.
- `results/native_metrics/`, `results/quality_metrics/`: per-motion and
  aggregate generation results by milestone.
- `results/cross_token_jacobian/`, `results/traces/`: locality and reverse
  diffusion diagnostics.
- `results/manifests/`: panel, seed, checkpoint and archive provenance.
- `manifests/checkpoint_artifacts.json`: hashes and server paths for saved
  adapter checkpoints and the reverse-diffusion trace tensor.
- `results/plots/`, `results/visualizations/`: figures and paired motion
  renderings.
- `results/native_category_summary.csv`: descriptive activity-stratified
  physical metrics.
- `EXECUTIVE_SUMMARY.md`, `TEMPORAL_DIFFUSION_HEAD_REPORT.md`: conclusions.

Large generated motion arrays and checkpoints are intentionally not in Git;
their server paths and hashes are recorded in the manifests.
