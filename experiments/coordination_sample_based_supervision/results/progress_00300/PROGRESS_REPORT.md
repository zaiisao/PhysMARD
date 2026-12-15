# Training progress at +300

A, B, and C reached the +300 checkpoint from a shared P0 raw initialization and inherited AdamW state. Stream hashes agree across arms on shared update indices. A and B continue toward +1,000. C was stopped after approximately +520 updates because its sampled-objective trace showed sustained growth in the root/relative sticking component energies and unstable gradient magnitude. Its +300 checkpoint is preserved. No unsaved C updates are represented as a checkpoint.

The bounded native generation screen is running on the saved paired 8-motion panel with two seeds, posterior conditions, native MAR=18, CFG=4.5, temperature=1, and EMA parameters. The P0 initializer and A +100 outputs are complete. Remaining early screens continue while A/B training proceeds. Full checkpoint hashes and server paths are in `checkpoint_manifest.json`.

These are interim diagnostics. No claim about final generation improvement is made here.
