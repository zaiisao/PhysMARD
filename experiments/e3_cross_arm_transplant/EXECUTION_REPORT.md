# Execution report

- **Status:** Complete. Four score workers and the merge finished successfully.
- **Branch:** `research/e3-cross-arm-transplant`.
- **Input ensembles:** The four existing `A_s1`, `A_s2`, `B_s1`, and `B_s2` `ensembles.npz` files under `/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/dependency_bridge_20261220/`.
- **Scoring code:** `/home/sogang/jaehoon/MARDM/token_dependency_workspace` at `4ed789ce248e1376a6aa2494ccbe0a4cc4d8c15c`.
- **Execution:** Four concurrent CUDA workers, one on each available GPU, for seeds 2026122001 and 2026122002 at MAR 1 and MAR 18. Each processed 16 captions and wrote 13,312 per-case rows. Block sizes were 1 and 2.
- **Merge:** Completed using all four worker directories. Caption-stratified bootstrap used 5,000 replicates. Movement matching used caliper 0.5 and required at least 8 matched pairs per caption/seed cell.
- **Compatibility corrections:** None.
- **Training or generation:** None. Existing latent ensembles were scored and transformed by the supplied offline script only.
- **Warnings:** Workers emitted PyTorch's informational nested-tensor performance warning. It did not affect execution or output completion.

The merged tables and all per-worker outputs are in [`results/`](results/). Original ensembles were not copied into Git.
