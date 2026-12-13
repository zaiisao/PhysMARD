# Stage 6 pilot numerical artifacts

This directory contains the Stage 6 training audit, checkpoint export checksums, held-out endpoint panel, paired generation metrics, and B6-independent geometric metrics. JSON files ending in `.gz` are ordinary gzip-compressed JSON. Stage 6 model checkpoints and decoded generation arrays remain on `/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6/`; they are not copied into Git.

The native generation matrix is MAR=1/18 × CFG=1/4.5. Each cell includes baseline 101000 and raw/EMA A–D 101300 on the same 64-item development panel. The endpoint panel uses the fixed Stage 5 16-motion held-out source split and both partial/all-mask contexts.
