# Results and large-array storage

The source latent ensembles and decoded motion archive are too large for Git and remain at:

`/disk4/jaehoon/MARDM/token_dependency_intervention/`

See [`storage_manifest.json`](storage_manifest.json) for exact absolute paths, sizes, hashes, and shapes. `base_latent_ensembles.npz` plus `intervention_assignments.npz` reconstruct all intervention latent sequences exactly. `decoded_motions.npz` contains every unique decoded trajectory condition, while sham decoded motions are the intact baseline trajectories reindexed by their whole-sequence assignment. The committed gzip per-motion metric table includes all 37 conditions, including sham aliases.

The compact committed results here include the full caption-stratified paired bootstrap output, all paired contrasts, exact assignment maps, conservation checks, artifact verification, generation manifest, and semantic/diversity values.
