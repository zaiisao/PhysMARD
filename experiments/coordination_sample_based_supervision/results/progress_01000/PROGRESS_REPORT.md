# +1,000 training progress

Arms A and B completed +1,000 updates with matched sample hashes, native diffusion draws, contact conditions, and inherited optimizer initialization. Both raw and EMA deltas and optimizer/RNG states are saved on server storage. Checkpoint paths and hashes are in `checkpoint_manifest.json`.

Arm C was stopped after approximately +520 updates. Its training trace showed large growth in sticking root and relative component energies and unstable total gradient norms under the sampled objective. The last saved and reproducible state is +300. The stop follows the predeclared denominator/component-inflation safety gate.

A and B use the same paired 8-motion, two-seed native MAR=18, CFG=4.5 generation protocol at +100. The P0 initializer and both arm outputs are included as per-case CSVs. Generated arrays remain on server storage. C +100 evaluation and A/B +1000 evaluation are still running, so no final continuation decision is made in this interim report.
