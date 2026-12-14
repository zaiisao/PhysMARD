#!/usr/bin/env python3
"""Targeted function, locality, and reversible-update preflight."""
import json
import math
from pathlib import Path

import torch

from common import ARTIFACT_ROOT, ROOT, build_models, capture_rng, restore_rng, write_provenance


def norm(parameters):
    values = [p.grad.detach().float().norm().square() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def rng_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_adapter_locality(device):
    from models.DiffMLPs import TemporalResidualAdapter
    results = {}
    torch.manual_seed(2)
    for name, kernel, width, radius in [('T0', 1, 33, 0), ('T1', 5, 32, 2)]:
        mod = TemporalResidualAdapter(24, width, kernel).to(device)
        torch.nn.init.normal_(mod.out_proj.weight, std=0.1)
        x = torch.randn(2, 11, 24, device=device, requires_grad=True)
        valid = torch.ones(2, 11, dtype=torch.bool, device=device)
        out = mod(x, valid)
        influence = torch.autograd.grad(out[0, 5].sum(), x)[0]
        group_leak = float(influence[1].abs().max())
        outside = [j for j in range(11) if abs(j - 5) > radius]
        outside_leak = float(influence[0, outside].abs().max()) if outside else 0.0
        inside = [j for j in range(11) if 0 < abs(j - 5) <= radius]
        neighbor_effect = float(influence[0, inside].abs().max()) if inside else 0.0
        results[name] = {'group_leak': group_leak, 'outside_radius_leak': outside_leak,
                         'neighbor_derivative_max': neighbor_effect, 'radius': radius}
        assert group_leak < 1e-7 and outside_leak < 1e-7
        if radius:
            assert neighbor_effect > 1e-7
    return results


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; preflight requires the project GPU environment')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    prov = write_provenance(None)
    ae, model, _ = build_models(device)
    net = model.DiffMLPs.net
    model.requires_grad_(False)
    for adapter in net.temporal_adapters.values():
        adapter.requires_grad_(True)
    model.train()
    model.clip_model.eval()
    net.collect_adapter_stats = True

    # Randomized held-in tensor batch keeps this preflight small; the subsequent
    # training uses the original HumanML3D loader and exact MARDM objective.
    b, l = 4, 49
    latents = torch.randn(b, ae.output_emb_width, l, device=device)
    lengths = torch.tensor([49, 43, 38, 31], device=device)
    captions = ['a person walks forward', 'a person turns in place',
                'a person raises both arms', 'a person takes two steps']
    baseline = {}
    rng0 = capture_rng()
    for seed in [3101, 3102]:
        rng_seed(seed)
        net.active_temporal_adapter = None
        with torch.no_grad():
            baseline[str(seed)] = float(model.forward_loss(latents, captions, lengths).item())
    loss_parity = {}
    for name in ['T0', 'T1']:
        loss_parity[name] = []
        for seed in [3101, 3102]:
            rng_seed(seed)
            net.active_temporal_adapter = name
            with torch.no_grad():
                value = float(model.forward_loss(latents, captions, lengths).item())
            loss_parity[name].append({'seed': seed, 'baseline': baseline[str(seed)], 'adapter': value,
                                      'absolute_difference': abs(value - baseline[str(seed)])})
            assert abs(value - baseline[str(seed)]) < 1e-7

    # Native MAR parity includes both requested guidance scales and iteration
    # extremes, with identical RNG restoration for every baseline/adapter pair.
    model.eval()
    gen_parity = []
    gen_caps = ['a person walks forward', 'a person turns']
    gen_lens = torch.tensor([3, 4], dtype=torch.long, device=device)
    for mar in [1, 18]:
        for cfg in [1.0, 4.5]:
            rng_seed(4000 + mar * 10 + int(cfg * 10))
            net.active_temporal_adapter = None
            with torch.no_grad():
                ref = model.generate(gen_caps, gen_lens, timesteps=mar, cond_scale=cfg)
            for name in ['T0', 'T1']:
                rng_seed(4000 + mar * 10 + int(cfg * 10))
                net.active_temporal_adapter = name
                with torch.no_grad():
                    got = model.generate(gen_caps, gen_lens, timesteps=mar, cond_scale=cfg)
                max_diff = float((got - ref).abs().max())
                gen_parity.append({'mar': mar, 'cfg': cfg, 'adapter': name, 'max_abs': max_diff})
                assert max_diff < 1e-6

    # One reversible actual-model update checks gradient flow and safe scale.
    model.train()
    model.clip_model.eval()
    name = 'T1'
    net.active_temporal_adapter = name
    params = list(net.temporal_adapters[name].parameters())
    before = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-5)
    rng_seed(5001)
    opt.zero_grad(set_to_none=True)
    loss = model.forward_loss(latents, captions, lengths)
    loss.backward()
    grad_norm = norm(params)
    out_delta = net.last_adapter_delta_rms
    base_rms = net.last_base_output_rms
    opt.step()
    param_delta = math.sqrt(sum(float((p.detach() - q).float().square().sum()) for p, q in zip(params, before)))
    net.collect_adapter_stats = True
    rng_seed(5001)
    with torch.no_grad():
        post_loss = model.forward_loss(latents, captions, lengths)
    post_out_delta = net.last_adapter_delta_rms
    post_base_rms = net.last_base_output_rms
    for p, q in zip(params, before):
        p.data.copy_(q)
    assert grad_norm > 0 and param_delta > 0 and torch.isfinite(loss)

    result = {
        'provenance': prov,
        'actual_device': torch.cuda.get_device_name(0),
        'zero_init_train_loss_parity': loss_parity,
        'zero_init_generation_parity': gen_parity,
        'locality': check_adapter_locality(device),
        'reversible_update': {'arm': name, 'lr': 1e-4, 'loss': float(loss.detach()),
                              'gradient_norm': grad_norm, 'parameter_delta_l2': param_delta,
                              'initial_adapter_delta_rms': out_delta,
                              'post_update_loss_same_batch': float(post_loss),
                              'post_update_adapter_delta_rms': post_out_delta,
                              'base_epsilon_rms': post_base_rms,
                              'post_update_output_ratio': post_out_delta / max(post_base_rms, 1e-12)},
    }
    result_path = ROOT / 'experiments/temporal_diffusion_head/PREFLIGHT_REPORT.json'
    result_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    del model, ae
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
