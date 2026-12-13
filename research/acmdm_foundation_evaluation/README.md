# ACMDM Foundation Evaluation

See `ACMDM_EXECUTIVE_SUMMARY.md` for current findings and `ACMDM_FOUNDATION_EVALUATION_REPORT.md` for the full technical report. The report is updated after the two running standard HumanML3D test evaluations complete.

This is the isolated inference-only ACMDM evaluation branch. No model training or fine-tuning is authorized or used.

## Current progress

- The official ACMDM repository is pinned as a Git submodule at `third_party/ACMDM`.
- The official ACMDM-S flow-matching checkpoint and causal 2D AE are downloaded locally but ignored by Git. Their archive and extracted-checkpoint hashes are in `manifests/upstream_and_checkpoint_provenance.json`.
- A separate `.conda_env_acmdm` was created with Python 3.10.13, PyTorch 2.2.0 and CUDA 12.1. The original official `environment.yml` could not solve because it pins 2023 certificate packages that conflict with current Conda metadata; the compatible environment and pip packages are specified in `environment-acmdm.yml` and `requirements-acmdm.txt`.
- Coordinate verification is complete before model comparison. The 128 selected feature sequences match the original HumanML3D 67D vectors with mean RMSE 3.49e-9 and maximum 1.42e-8. The RIC-to-XYZ inverse matches ACMDM's absolute source coordinates to mean 3.23e-8 m after the documented clipwise heading and horizontal-translation reset.
- No official XL or raw-XYZ pretrained weights were found in the authors' linked checkpoint collection at this audit; see the provenance manifest.
- The reused original MARDM reference is the official `MARDM-DDPM-XL` noise-prediction checkpoint from the PhysMARD assets (SHA256 in the provenance manifest). Its 20-repeat HumanML3D standard evaluation uses `scripts/run_official_mardm_test_evaluation.sh`; the current run uses GPU 2 and writes its compact metric log under `/tmp/acmdm_mardm_standard/`.

## Coordinate verification

The screening manifest is the ordered first 128 of the established 256-item validation panel, because a separate 128-item manifest was not present. It retains each original caption, motion key, ID, requested length, category and crop offset. Caption-derived segment offsets are parsed from the HumanML3D text annotation and added to the panel crop offset; this matters for prefixed keys such as `S_M005041` and `H_M000516`.

Run the verification with:

```sh
.conda_env_acmdm/bin/python research/acmdm_foundation_evaluation/scripts/build_screening_panel.py
.conda_env_acmdm/bin/python research/acmdm_foundation_evaluation/scripts/verify_representation.py
```

The verifier compares the saved feature panel to source `new_joint_vecs`, then compares differentiably recovered RIC world joints to source `new_joints` after one clipwise yaw and XZ translation alignment. It does not alter vertical coordinates. Results and per-motion alignments are in `results/representation_verification.json`.

Large checkpoint archives are in the ignored `research/acmdm_foundation_evaluation/artifacts/` directory. The extracted official model weights live under the ignored `third_party/ACMDM/checkpoints/` directory. Generated motion arrays will also stay local/server-side; this README and manifests will record their storage paths and hashes.
