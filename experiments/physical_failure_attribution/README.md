# Physical failure attribution

The root report is [PHYSICAL_FAILURE_ATTRIBUTION_REPORT.md](../../PHYSICAL_FAILURE_ATTRIBUTION_REPORT.md).
The evidence inventory and matched tables are in this directory.

## Reproduction

Run from the repository root using the MARDM environment. Select a GPU that is
available on the host after checking `nvidia-smi` and CUDA in that environment.
The recorded run used GPU 2. The scripts require the existing Scheme 1
checkpoints and HumanML3D data at the paths in their manifests.

```sh
export PYTHONPATH="$PWD"
P=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
D=experiments/physical_failure_attribution
"$P" "$D/evaluate_training_matched.py" --device cuda:2
"$P" "$D/evaluate_own_posterior.py" --device cuda:2
"$P" "$D/evaluate_objective.py" --device cuda:2
"$P" "$D/evaluate_objective_batch.py" --device cuda:2
"$P" "$D/evaluate_local_objectives.py" --device cuda:2
"$P" "$D/evaluate_reverse_decoder.py" --device cuda:2
"$P" "$D/evaluate_contact_edits.py" --device cuda:2
"$P" "$D/evaluate_masks.py" --device cuda:2
"$P" "$D/check_cfg_parity.py" --device cuda:2
"$P" "$D/evaluate_cfg.py" --device cuda:2
"$P" "$D/evaluate_rollout.py" --device cuda:2
"$P" "$D/score_motion_quality.py" --device cuda:2
```

For semantic scoring, run `score_semantics.py` from a directory containing
`checkpoints/t2m` and `glove` links to the existing evaluator assets, with
`PYTHONPATH` set to the absolute repository path. Pass the absolute script path.

```sh
"$P" "$D/summarize.py"
"$P" "$D/summarize.py" --input "$D/results/own_posterior/per_case.csv" --out "$D/results/own_posterior"
"$P" "$D/summarize_objective.py"
"$P" "$D/summarize_objective_batch.py"
"$P" "$D/summarize_local.py"
"$P" "$D/summarize_strata.py"
"$P" "$D/analyze_phases.py"
"$P" "$D/build_tables.py"
"$P" "$D/plot_results.py"
```

The fixed conditions, per case metrics, bootstrap tables and manifests are
included. Generated features, sampled prior conditions and representative latent
errors are retained on server storage under
`/disk4/jaehoon/physmard_physical_failure_attribution_20261216/`.
The local objective probe temporarily updates selected in-memory parameters and restores them after each fit. No checkpoint is written by these scripts. The CFG evaluator locally fixes the
single batch reshape in the native CFG=1 path and uses a shared innovation
stream for guided predictions. The rollout evaluator uses the same CFG=1 fix.
