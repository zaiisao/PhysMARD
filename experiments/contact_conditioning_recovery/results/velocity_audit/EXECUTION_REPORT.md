# P0/P1 Velocity Decomposition Audit — Execution Report

## Status

The supplied analysis completed successfully on CPU using the project's Python environment. The executed script is unchanged from the attachment. No compatibility corrections were required.

The run used the saved P0/P1 generation archives only. No motion generation, training, checkpoint edits, GPU work, or GPU process interruption occurred.

## Command

```text
/home/sogang/jaehoon/MARDM/acmdm_foundation_workspace/.conda_env_acmdm/bin/python physmard_p0_p1_velocity_audit.py --root /disk4/jaehoon/physmard_contact_conditioning_recovery_20261215 --out ./velocity_audit
```

The temporary `./velocity_audit` output was copied to this results directory after completion.

## Input coverage

The script read six saved archives. These cover posterior-conditioned P0/P1 EMA, posterior-conditioned P0/P1 raw, and text-prior P0/P1 EMA. Each archive contains the same 32-motion panel, two seeds, and five plans. The input file paths and SHA-256 hashes are recorded in `velocity_summary.json`.

The script wrote 9,100 paired case-region records across 150 source, variant, plan, and region summary groups. Regions with no valid transitions follow the script's existing mask behavior. No input archives or checkpoint files were changed.

## Outputs

- `paired_velocity_components.csv` contains per-case P0/P1 velocity energies, cancellation, residual RMS, algebraic swap diagnostics, and the amplitude/coordination decomposition.
- `velocity_summary.json` contains 5,000-replicate source-motion-cluster bootstrap summaries, input provenance, units, and group results.
- The attached script was committed at the repository root as `physmard_p0_p1_velocity_audit.py`. Its SHA-256 is `46d44e1ed909fad152facfc708e8ef42d998422896e254e67620e2218677d1a3`.

The CSV is 8,187,807 bytes. The JSON summary is 1,394,827 bytes. The CSV contains 9,101 lines including its header.
