#!/usr/bin/env python3
"""Measure learned noisy-token-to-epsilon cross-token derivatives."""
import json
from pathlib import Path

import torch

from common import ARTIFACT_ROOT, ROOT, build_models


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for denoiser Jacobian diagnostics')
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    _, model, _ = build_models(device)
    net = model.DiffMLPs.net.eval()
    seq_len, channels, center = 13, net.in_channels, 6
    groups = torch.zeros(seq_len, dtype=torch.long, device=device)
    positions = torch.arange(seq_len, dtype=torch.long, device=device)
    valid = {'group_count': 1, 'sequence_length': seq_len, 'group_ids': groups, 'positions': positions}
    probe = torch.randn(channels, device=device)
    results = []
    choices = [('T0', step, 'raw') for step in [0, 100, 300, 1000]] + \
              [('T1', step, 'raw') for step in [0, 100, 300, 1000]]
    for arm, step, weight in choices:
        path = ARTIFACT_ROOT / 'checkpoints' / f'{arm}_step{step:04d}.pt'
        cp = torch.load(path, map_location='cpu', weights_only=False)
        state = cp['adapter']
        net.temporal_adapters[arm].load_state_dict(state, strict=True)
        for timestep in [0, 4, 9, 24, 40, 49]:
            torch.manual_seed(909 + timestep)
            x = torch.randn(seq_len, channels, device=device, requires_grad=True)
            cond = torch.randn(seq_len, model.latent_dim, device=device)
            t = torch.full((seq_len,), timestep, dtype=torch.long, device=device)
            meta = dict(valid, adapter_name=arm)
            eps = net(x, t, cond, temporal_meta=meta)
            grad = torch.autograd.grad((eps[center] * probe).sum(), x)[0]
            norms = [float(grad[center + d].norm()) if 0 <= center + d < seq_len else None
                     for d in range(-6, 7)]
            results.append({'arm': arm, 'step': step, 'weight': weight, 'timestep': timestep,
                            'center_position': center, 'distance_offsets': list(range(-6, 7)),
                            'input_gradient_l2_by_offset': norms,
                            'outside_radius_max': max([v for o, v in zip(range(-6, 7), norms)
                                                       if v is not None and abs(o) > (0 if arm == 'T0' else 2)] or [0.0]),
                            'neighbor_gradient_max': max([v for o, v in zip(range(-6, 7), norms)
                                                          if v is not None and o not in (0,)] or [0.0])})
        print(json.dumps({'event': 'arm_done', 'arm': arm, 'step': step}), flush=True)
    out = ARTIFACT_ROOT / 'metrics' / 'cross_token_jacobian'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'input_token_to_epsilon.json'
    path.write_text(json.dumps({'panel': 'synthetic hidden-state JVP/VJP probe',
                                'sequence_length': seq_len, 'adapter_radii': {'T0': 0, 'T1': 2},
                                'results': results}, indent=2) + '\n')
    print(json.dumps({'complete': True, 'output': str(path), 'n': len(results)}), flush=True)


if __name__ == '__main__':
    main()
