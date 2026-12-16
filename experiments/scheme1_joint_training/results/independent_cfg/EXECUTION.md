# Independent CFG execution record

- Command: `python -u physmard_independent_cfg.py --models P0:ema J3:raw J3:ema --device cuda:0 --output /disk4/jaehoon/physmard_independent_cfg`
- Environment: existing `MARDM` conda environment; execution used visible GPU 0.
- Status: completed, 1,536 generation cases across three checkpoints and eight text/contact scale pairs, using fixed validation conditions and two seeds. Semantic scoring completed.
- Native full-trajectory parity passed exactly for P0 EMA, J3 raw, and J3 EMA (`max_abs=0`, `rms=0`).
- The 24 generated motion archives (`generated.npz`) remain on server storage at `/disk4/jaehoon/physmard_independent_cfg` and are intentionally excluded from Git. Compact summaries and per-case metrics are included here.
- Semantic scoring required temporary links to existing GloVe and evaluator-checkpoint assets. Those links were removed after execution; no model weights were modified.
- Execution used GPU 0 sequentially. Splitting independent cells across available GPUs would have reduced elapsed time; this run was not redistributed midstream.
- No training or checkpoint modifications were performed.
