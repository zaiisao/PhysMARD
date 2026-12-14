#!/usr/bin/env python3
"""Verify trace instrumentation preserves final DDPM/MAR samples exactly."""
import json
import torch

from common import build_models


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for sampler trace check')
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    ae, model, _ = build_models(device)
    model.eval(); model.clip_model.eval()
    caps = ['a person walks forward', 'a person jumps']
    lengths = torch.tensor([4, 3], dtype=torch.long, device=device)
    results = []
    for mar in [1]:
        for cfg in [1.0, 4.5]:
            seed = 81100 + int(cfg * 10)
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                plain = model.generate(caps, lengths, timesteps=mar, cond_scale=cfg)
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                traced, trace = model.generate(caps, lengths, timesteps=mar, cond_scale=cfg, return_trace=True)
            max_diff = float((plain - traced).abs().max())
            assert max_diff == 0.0, max_diff
            assert len(trace) == mar and len(trace[0]) == model.DiffMLPs.gen_diffusion.num_timesteps
            assert all(t.shape == (2, 4, model.ae_dim) for t in trace[0])
            results.append({'mar': mar, 'cfg': cfg, 'max_final_latent_difference': max_diff,
                            'mar_stages': len(trace), 'reverse_steps': len(trace[0]),
                            'trace_shape_per_step': list(trace[0][0].shape)})
    print(json.dumps({'passed': True, 'results': results}, indent=2))


if __name__ == '__main__':
    main()
