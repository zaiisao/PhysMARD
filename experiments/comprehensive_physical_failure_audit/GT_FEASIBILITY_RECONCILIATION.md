# Existing GT feasibility experiment — 128-motion reconciliation

## Reanalysis scope

This is an offline merge of the already completed eight workers in `/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/target_likelihood_feasibility_20261219/`. It contains 128 distinct validation source motions, two fixed posterior draws per source, and 30,720 saved case rows. No motion was regenerated, no model was updated, and no test partition was read. The original worker reports used shard-local 16-source summaries; this merge recomputes paired source-cluster intervals across all 128 sources, first averaging the two draws within each source.

## Main results

- Unperturbed AE reconstruction minus GT increased mean joint RMSE by `0.0210 m` (95% source-cluster CI `[0.0188, 0.0235]`), increased fixed-path sticking speed by `0.00977 m/s` (`[0.00873, 0.01085]`), and increased full Eq. 51 residual by `87.0` (`[67.0,110.2]`). Knee–ankle length RMSE increased by `0.00477 m` (`[0.00460,0.00495]`). The AE adds measurable error. These results do not establish that it accounts for the larger system-level failure.
- Scaling both root and root-relative foot motion to `0.95` reduced full Eq. 51 by `113.4` (`[-139.4,-89.6]`) and the sticking-velocity residual by `13.24` (`[-15.29,-11.36]`). Root travel fell by `0.110 m` (`[-0.130,-0.092]`), while the cancellation statistic was unchanged within `4e-7`. This is an explicit case where the loss rewards proportional attenuation while preserving the cancellation ratio.
- Setting both root and foot scales to zero reduced full Eq. 51 by `1162.9` (`[-1437.2,-918.6]`) and sticking speed by `0.0298 m/s`, but also reduced root travel by `2.20 m` and destroyed cancellation (`-0.948` on the saved cancellation statistic). A lower physical residual alone is therefore not evidence of improved coordination.
- Scaling root alone to `0.95` increased the sticking-velocity residual by `18.99` (`[10.29,28.70]`), while scaling only the relative foot to `0.95` increased it by `31.69` (`[22.17,42.36]`). Both one-component changes raised root/relative foot RMSE. Yet the *full* Eq. 51 change for root-only was unresolved (`-4.55`, CI `[-11.64,2.72]`), and foot-only decreased full Eq. 51 (`-44.45`, CI `[-62.89,-28.06]`) despite worsening the velocity component. The aggregate can conceal conflicting terms.
- Root-only scaling preserved leg lengths to numerical precision, whereas foot-only scaling worsened knee–ankle length RMSE by about `4.3 mm`. Direct local foot scaling is consequently a geometrically distorted counterfactual, not a plausible physical alternative.
- The root-plus-relative velocity identity error had median `3.0e-6 m/s`, 99th percentile `2.4e-5 m/s`, and worst case `1.13e-4 m/s`. This is small relative to the measured speeds but should remain visible in numerical provenance.

The full paired output is `results/target_feasibility_reconciled/merged_128_motion_cases.csv`; contrasts and bootstrap intervals are in `paired_source_cluster_contrasts.csv`. The plot is `suppression_landscape.png`. `manifest.json` records worker coverage and input hashes.

## Interpretation

The optimizer is exposed to an objective with a real suppression direction, not merely a bad gradient estimate: proportional attenuation reduces the residual even though it does not improve root–foot cancellation. Individual component changes can move Eq. 51 in different directions, so the sum is an imperfect diagnostic of which physical relationship improved. The AE contributes a smaller but statistically stable reconstruction penalty. Results are direct coordinate interventions and must be interpreted with the reported bone-length changes; they do not establish latent or generator realizability.
