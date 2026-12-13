# Root-detached physical supervision

This directory contains the single-arm vanilla MARDM continuation study. The
native model remains epsilon-predicting MARDM-DDPM-XL; the only added training
term is the calibrated B6 sticking-contact displacement likelihood. Its decoder
branch detaches RIC root yaw, root translation increments, and root height
before world-joint recovery. The native diffusion loss and its gradient are
unmodified.

## Reproduction

The run uses the existing HumanML3D training data, frozen AE and B6 weights on
the research server. See `config.json` and `manifests/provenance.json` for
resolved paths and hashes. Generated checkpoints and motion arrays are stored
outside Git under `/disk4/jaehoon/MARDM/root_detached_physical_supervision/`.

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 /home/sogang/jaehoon/MARDM/acmdm_foundation_workspace/.conda_env_acmdm/bin/python \
  experiments/root_detached_physical_supervision/preflight.py \
  --config experiments/root_detached_physical_supervision/config.json

PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 /home/sogang/jaehoon/MARDM/acmdm_foundation_workspace/.conda_env_acmdm/bin/python \
  experiments/root_detached_physical_supervision/train.py \
  --config experiments/root_detached_physical_supervision/config.json
```

The scripts record RNG, sampler, optimizer, scheduler, raw weights, EMA
weights, and milestone hashes. Do not use direct-z0 or contact-conditioned
checkpoint weights for this experiment.

For paired fixed-panel raw/EMA generation, use `generate_panel.py` with the
same checkpoint, panel prefix, seed list, and native MAR/CFG settings for each
checkpoint. It saves denormalized HumanML3D physical features `[N,196,67]`
and panel metadata to the configured server results directory. Pass the GPU
as `--device cuda:0` together with the desired physical ID in
`CUDA_VISIBLE_DEVICES`.

## Contact semantics

B6 state ids are AIR=0, FLAT_STICK=1, FLAT_SLIDE=2, FORE_STICK=3,
FORE_SLIDE=4, TIP_STICK=5, TIP_SLIDE=6. States 1/3 select the pad support
point; state 5 selects the toe-tip support point. An episode ends at a nonstick
state, support-point change, support-level change, or the valid sequence end.
Only within-episode horizontal displacements are scored. The calibrated pooled
variance is `7.743428307878377e-7 m^2/frame^2`; displacements remain in metres
per frame (20 fps data, no conversion). The Gaussian normalizer is retained.
One coherent B6 posterior geometry and bilateral state/support path is sampled
from each clean reference per training example and held fixed for its loss.

The endpoint branch is sampled once per sequence on every update (probability
1, Monte Carlo factor 1); the original MARDM objective separately retains its
native uniformly sampled training timesteps, independent noisy replicas,
masking, and reduction.
