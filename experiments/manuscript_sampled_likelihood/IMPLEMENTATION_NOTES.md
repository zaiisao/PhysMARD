# Implementation notes

- The authoritative residual remains `PhysMARD.contact_sticking_residual()` in `models/PhysMARD.py`. It uses the frozen calibration, state-specific support point, height and pitch terms, and transition-specific horizontal velocity terms. No normalized coordination, root detachment, added penetration term, or alternative contact states are used.
- `physics_nll()` receives normalized decoder output. It performs the sole denormalization before canonical `recover_from_ric` world reconstruction. Both B and C call this same production path.
- B uses a full-mask one-step `x0` estimate, including all valid tokens. The existing DDIM `reduced_steps=0` convention reconstructs the clean estimate at the sampled diffusion time. B retains one-step inverse-posterior-variance weighting.
- C samples a completed all-mask trajectory with the existing native `p_sample` DDPM transition. The detached prefix is followed by exactly three differentiable final transitions. Contact/reveal decisions are fixed. This is a truncated pathwise gradient estimator, not the full sampled-distribution gradient. C uses the same sequence-summed Eq. 51 residual and `c_pidm`, without one-step posterior variance weighting.
- The all-mask completion covers every valid latent token. Padding is excluded by valid-token indices. For variable-length sequences, the padded token count is derived from contact tensor width, while valid lengths define the mask.
- Native and physical parameter gradients are computed separately each training update. `alpha` is bounded by the current batch's 0.10 norm cap and a smoothed nominal coefficient. The weighted physical/native gradient ratio cannot exceed 0.10. This controls optimization pressure but does not alter the Eq. 51 residual.
- The native-only A arm is reused because its manifest records the same P0 SHA, base SHA, initialization policy, trainable parameter names, optimizer, EMA, data split, seed, batch size, and data order/cursor policy. A is not retrained.
- No model parameters, optimizer moments, EMA weights, or random streams were changed by the reversible preflight. Exact restoration was checked.
- Regression commands:

```bash
python experiments/manuscript_sampled_likelihood/test_regressions.py
python experiments/coordination_sampled_based_supervision/test_campaign_regressions.py
```

- `checkpoint_manifest.json` records SHA-256 and size for P0 and A/B/C +0/+100/+300/+1000 checkpoint files. Large checkpoints remain in the documented disk4 storage root. `training_curves.png` visualizes native loss, raw Eq. 51 value, weighted gradient ratio, and alpha from the full B/C JSONL logs.
