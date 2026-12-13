# E3 preliminary progress snapshot

Snapshot captured while the matched three-arm training jobs were still running.
This is a partial progress bundle for offline discussion, not the completed E3
evaluation. No checkpoints or generated motion tensors are included.

## Training status at capture

Latest copied update records were A `+2,650`, B `+2,350`, and C `+2,350`.
The jobs were independently confirmed active immediately before this snapshot.
All used the shared `2e-6` learning rate. The small update-count skew reflects
the capture time; all arms share the same initialization, sample order and RNG
streams as documented in their configs. A later log may have advanced beyond
these copied rows.

The included `restart_from_B/` files are direct snapshots of the three active
run directories: resolved per-arm configs, JSONL training curves, milestone
optimizer/displacement summaries, and sample/stochastic stream hashes. These
stream files allow a later check that arms saw matched examples and stochastic
inputs. Checkpoint weights remain on server storage.

At the saved +1,000 milestone, raw cumulative relative parameter displacement
was 0.00163 (A), 0.00163 (B), and 0.00183 (C); EMA displacement was 0.00291,
0.00291, and 0.00291. The raw/EMA relative divergence was about 0.0277 in all
arms. Arm B's Adam first/second-moment summaries were much larger than A/C,
consistent with the larger velocity-likelihood gradients. These values alone
do not establish harmful AdamW updates or downstream quality loss.

## Early native screen already performed

A single-seed, 64-motion MAR=18, DDPM=50, CFG=1, temperature=1 screen was
started at +300 and manually interrupted to avoid further probing. The console
reported the following values before interruption:

| Checkpoint | FID | R-precision top 1 | Contact motion speed (cm/s) | Fast jitter (cm) |
|---|---:|---:|---:|---:|
| Shared initializer raw | 3.253 | 0.672 | 19.11 | 0.510 |
| Shared initializer EMA | 3.565 | 0.609 | 19.59 | 0.517 |
| A +300 raw | 4.036 | 0.656 | 19.44 | 0.530 |
| A +300 EMA | 3.640 | 0.625 | 19.54 | 0.509 |
| B +300 raw | 3.987 | 0.625 | 19.38 | 0.511 |
| B +300 EMA | 3.609 | 0.625 | 19.53 | 0.509 |
| C +300 raw | 3.748 | 0.656 | 19.74 | 0.527 |

C +300 EMA had not completed when the run was interrupted. The evaluator did
not reach its final summary/paired-bootstrap write, so these are console
snapshots only. This small, single-seed screen shows no clear improvement at
+300; the numerical differences are not a reliable arm comparison and are not
evidence of either benefit or harm. No additional evaluations are included in
this bundle.

## Provenance note

All primary run configs point to
`/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar`, total update
101,000, SHA-256
`9eb626d6697d16d602737338d5267185ad015f42b5ded2d051c180d5e3147419`.
The checkpoint is labeled VLB-only, but E2 could not certify its full ancestry
as B6-free. Treat E3 as an exploratory continuation with unresolved ancestry.
One per-arm config's descriptive ancestry text is stale and refers to a
historical C directory; the explicit checkpoint path and hash above are the
actual run initializer. Do not use that stale prose as provenance.

The final 256-motion, two-seed evaluation, held-out reconstruction evaluation,
and final report have not been run/completed in this preliminary snapshot.
