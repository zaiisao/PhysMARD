# Original manuscript sampled-likelihood recovery

This experiment compares native-only A with the original Eq. 51 likelihood applied to an all-mask one-step estimate (B) or a completed native DDPM sample with a truncated K=3 gradient (C). It reuses frozen P3 and AE components, the P0 initialization, matched AdamW state, and a per-update 10% physical-gradient cap.

Run the focused regression checks and preflight with the established MARDM environment:

```bash
python experiments/manuscript_sampled_likelihood/test_regressions.py
python experiments/manuscript_sampled_likelihood/preflight.py --device cuda:0
```

Training commands and outputs are documented in `CONFIG.json`. Large checkpoints and generated arrays remain under the server output root recorded there.
