# Offline diagnostics execution report

Both supplied scripts completed successfully on the saved Contact-Conditioning Recovery Campaign artifacts. No training, optimizer steps, checkpoint changes, or motion generation were performed.

## Runs

- `physmard_offline_followup.py` ran on CPU with the campaign Python environment against `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215`. It analyzed the six saved generation archives and completed 38,582 case rows and 17,370 summaries.
- `physmard_frozen_diagnostics.py` ran with `cuda:0` on an NVIDIA RTX A6000. The frozen validation diagnostics completed for panel indices 0, 68, 145, and 254, including gradient attribution, conditional-risk analysis, and geometry/contact sensitivity.

The initial sandboxed CUDA attempt failed because that environment did not expose CUDA. Retrying the requested script with host-device access succeeded. Neither script required a source correction.

## Artifacts

This directory contains all CSV, JSON, and Markdown outputs from both runs. The supplied scripts are stored at the repository root. The manifests record the input and run settings.

## Reproduction

From the repository root, using the existing campaign Python environment:

```bash
python -u physmard_offline_followup.py \
  --root /disk4/jaehoon/physmard_contact_conditioning_recovery_20261215 \
  --out ./offline_followup_results

python -u physmard_frozen_diagnostics.py \
  --device cuda:0 \
  --out ./frozen_diagnostics_results
```

The first run is CPU-based. The second requires host CUDA device visibility.
