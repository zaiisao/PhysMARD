# Compact results

| File | Contents |
|---|---|
| `E1_per_case.csv` | Native epsilon latent-gradient and trust-radius outputs, 576 cases. |
| `E1_summary.json` | Motion-cluster summaries, calibration, held-out contrasts. |
| `E2_velocities.npz` | Reconstructed historical completion velocities: root/relative/world `[4 cases,8 completions,195 transitions,2]`, point/reference and mean-decode velocities, fixed mask, plus permutation indices. These masks do not match the historical summary exactly. |
| `E2_per_case.csv` | Mean-risk/covariance decomposition per motion and timestep. |
| `E3_per_case.csv` | 300 rows across output × fixed scoring plan for 3 models × 4 motions × 5 output plans × 5 scoring plans. |
| `E3_substitution_world.npz` | Aligned world joints, support points, paths, lengths, geometries, IDs, and seeds. |
| `E4_per_case.csv` | 32 sampler method/case rows with MC gradient comparisons. |
| `E4_results.json` | Full E4 statistics, finite-difference results, and limitations. |
| `E4_MC_velocities.npz` | Conditional DDPM sample root/relative/world support velocities and point/reference velocities for E4. |

All numeric NPZ files use standard NumPy arrays without pickle objects. Axis conventions, units, normalization, hashes, paths, and execution status are in `../manifest.json` and the main report.
