# Evaluation-set exposure audit

## Definite exposure in this recovery

On 2026-12-03, four recovery-run processes A, B, C, and D invoked the legacy evaluation harness whose source selects `HumanML3D/test.txt`. They initialized the test dataset and began generation/metrics before being stopped. The saved per-arm logs are retained under `/disk4/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/logs/` and are designated historical test-set exposure. These runs are excluded from model selection and from all coefficient/method decisions. Any arrays produced are retained with the same label; the archive inventory records whether any were completed.

This means the HumanML3D test partition is not completely untouched. No further test-set evaluation is authorized during development.

## Earlier artifact exposure

- `evaluation_MARDM.py` and `evaluation_AE.py` in the recovered checkout select `HumanML3D/test.txt` for benchmark evaluation, while `train_MARDM.py` selects `val.txt` for validation. The repository's earlier November A/C/D physical results are preserved, but their result JSONs do not carry a split-file hash or panel manifest. The historical reports call them completed evaluations, but the available artifacts are insufficient to independently establish which split/version each was run against. Treat them as historical, potentially test-exposed metrics; do not use them for development model selection.
- The surviving 48k quality scores were also stored without a split manifest; they are historical and not a clean validation-only result.
- The staircase teacher replay used sequences `005285` and `009035`. Both IDs occur in `train.txt`, and neither occurs in `val.txt` or `test.txt`; that teacher diagnostic did not use test IDs.
- The focused regression suite is not a generation benchmark and did not read the HumanML3D test split. The new development panel is created only from `val.txt`, whose SHA256 is recorded in the panel manifest.

## Process control

The four evaluator processes launched for the recovery had exited by the time the revised instructions arrived. Process inspection found no active `evaluation_MARDM.py` process, and no unrelated GPU processes were stopped. Their logs were preserved; there are no completed new full-test arrays to use for selection.
