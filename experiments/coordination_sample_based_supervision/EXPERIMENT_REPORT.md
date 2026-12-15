# Coordination-Oriented Sample-Based Physics Training

## Current status

Arms A and B completed the authorized initial +1,000 updates. Arm C was stopped under the stated denominator/component-inflation criterion after approximately +520 updates. Its last valid saved checkpoint is +300. Native generation evaluation is continuing for the +100 states and A/B +1,000 states.

## Preflight

The native direct-xstart reverse chain matched the repository sampler exactly on a fixed input. Reversible optimizer updates used inherited P0 AdamW state. Parameter, EMA, optimizer, and RNG restoration checks passed. Auxiliary coefficients were calibrated to a 0.10 weighted-auxiliary/native parameter-gradient norm ratio on the calibration batch, and actual update magnitudes are in `results/preflight/gradient_updates.csv`.

The sampled K=3 and K=5 responses were nearly tied, so K=3 was selected for cost. The two-pass MAR truncated-gradient approximation is not an exact full-sampler gradient.

## Training status and continuation

A and B share the same paired sample hashes, native diffusion draws, conditioning, initial raw state, and inherited optimizer. Both have saved +0, +100, +300, and +1,000 raw/EMA checkpoints with optimizer state on server storage. C's sampled-training trace showed sustained growth in sticking root and relative component energies plus unstable total gradient norm. This matched the predeclared denominator/component-inflation stop criterion. C's later unsaved updates were discarded, and its +300 checkpoint is preserved.

See `results/progress_01000/` for milestone summaries, checkpoint hashes, and completed +100 per-motion generation outputs. Full generated arrays and checkpoints remain on server storage.

## Compatibility corrections

Two existing CFG=1 selected-token shape assumptions were corrected in `models/MARDM.py`. The inherited Adam moments are moved to CUDA after moving the model to the selected device because the checkpoint state initially loads on CPU. Contact-free batches contribute zero auxiliary loss and retain their native training update. No architecture or objective changes beyond the specified normalized coordination auxiliary loss were introduced.
