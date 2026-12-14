#!/usr/bin/env python3
"""Fixed-noise clean-context/all-mask denoising factorial on held-out motions."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from common import ARTIFACT_ROOT, DATA_ROOT, build_models
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for held-out denoising evaluation')
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    refs = np.load(ARTIFACT_ROOT / 'references/heldout_denoising_inputs.npz', allow_pickle=False)
    motions = refs['normalized_motions'].astype(np.float32)
    lengths = refs['lengths'].astype(np.int32)
    captions = refs['captions'].astype(str)
    keys = refs['loader_keys'].astype(str)
    mean = torch.as_tensor(np.load(DATA_ROOT / 'Mean.npy'), dtype=torch.float32, device=device)
    std = torch.as_tensor(np.load(DATA_ROOT / 'Std.npy'), dtype=torch.float32, device=device)
    ae, model, _ = build_models(device)
    model.requires_grad_(False); model.eval(); model.clip_model.eval(); ae.eval()
    net = model.DiffMLPs.net
    choices = [('base', 'raw', 0)]
    for arm in ['T0', 'T1']:
        cp = torch.load(ARTIFACT_ROOT / 'checkpoints' / f'{arm}_step1000.pt', map_location='cpu', weights_only=False)
        for weight in ['raw', 'ema']:
            state = cp['adapter'] if weight == 'raw' else cp['ema_adapter']
            net.temporal_adapters[arm].load_state_dict(state, strict=True)
            choices.append((arm, weight, 1000, {k: v.detach().clone() for k,v in state.items()}))
    # Keep baseline and all arm states fixed before iterating through conditions.
    base_rows = []
    batch_size = 8
    t_indices = [0, 4, 9, 24, 40, 49]
    for arm, weight, step, *stateholder in choices:
        if arm == 'base':
            net.active_temporal_adapter = None
        else:
            state = stateholder[0]
            net.temporal_adapters[arm].load_state_dict(state, strict=True)
            net.active_temporal_adapter = arm
        for mode_index, mode in enumerate(['partial_clean_context', 'all_mask']):
            for timestep in t_indices:
                for start in range(0, len(motions), batch_size):
                    end = min(start + batch_size, len(motions))
                    x = torch.as_tensor(motions[start:end], dtype=torch.float32, device=device)
                    lens_tok = torch.as_tensor(lengths[start:end] // 4, dtype=torch.long, device=device)
                    with torch.no_grad():
                        z_cf = ae.encode(x).permute(0, 2, 1)  # [B,L,D]
                        b, seq_len, dim = z_cf.shape
                        valid = torch.arange(seq_len, device=device)[None] < lens_tok[:, None]
                        z_cf = torch.where(valid.unsqueeze(-1), z_cf, torch.zeros_like(z_cf))
                        if mode == 'all_mask':
                            query = valid.clone()
                        else:
                            torch.manual_seed(720000 + start + timestep)
                            torch.cuda.manual_seed_all(720000 + start + timestep)
                            query = (torch.rand((b, seq_len), device=device) < 0.5) & valid
                            for i in range(b):
                                if query[i].sum() == 0:
                                    query[i, torch.nonzero(valid[i], as_tuple=True)[0][0]] = True
                                if query[i].sum() == valid[i].sum() and valid[i].sum() > 1:
                                    query[i, torch.nonzero(valid[i], as_tuple=True)[0][-1]] = False
                        inp = z_cf.clone()
                        inp[query] = model.mask_latent.reshape(1, dim)
                        padding = ~valid
                        cond = model.encode_text(list(captions[start:end]))
                        context = model.forward(inp, cond, padding, force_mask=False, mask=None)
                        flat = query.reshape(-1).nonzero(as_tuple=True)[0]
                        sample_ids = torch.div(flat, seq_len, rounding_mode='floor')
                        positions = flat.remainder(seq_len)
                        target = z_cf.reshape(b * seq_len, dim).index_select(0, flat)
                        cond_dim = context.shape[-1]
                        cond_token = context.reshape(b * seq_len, cond_dim).index_select(0, flat)
                        t = torch.full((flat.numel(),), timestep, dtype=torch.long, device=device)
                        torch.manual_seed(830000 + start * 100 + timestep + mode_index * 10000)
                        torch.cuda.manual_seed_all(830000 + start * 100 + timestep + mode_index * 10000)
                        noise = torch.randn_like(target)
                        xt = model.DiffMLPs.train_diffusion.q_sample(target, t, noise=noise)
                        meta = None
                        if arm != 'base':
                            meta = {'adapter_name': arm, 'group_count': b,
                                    'sequence_length': seq_len, 'group_ids': sample_ids,
                                    'positions': positions}
                        eps = net(xt, t, cond_token, temporal_meta=meta)
                        token_mse = (eps - noise).square().mean(dim=-1)
                        x0hat = model.DiffMLPs.train_diffusion._predict_xstart_from_eps(xt, t, eps)
                        estimate = z_cf.clone().reshape(b * seq_len, dim)
                        estimate.index_copy_(0, flat, x0hat)
                        estimate = estimate.view(b, seq_len, dim)
                        decoded = ae.decode(estimate.permute(0, 2, 1)) * std + mean
                    # World-space reconstruction metrics on complete hybrid
                    # sequences; partial-context frames remain the reference.
                    for local in range(b):
                        n_tok = int(lens_tok[local])
                        n_frames = int(lengths[start + local])
                        feat = decoded[local, :n_frames].detach().cpu()
                        ref_feat = x[local, :n_frames].detach().cpu() * std.cpu() + mean.cpu()
                        joints = recover_from_ric_torch(feat).detach().cpu().numpy()
                        gt_joints = recover_from_ric_torch(ref_feat).detach().cpu().numpy()
                        j_rmse = float(np.sqrt(np.mean((joints - gt_joints) ** 2)))
                        root_rmse = float(np.sqrt(np.mean((joints[:, 0] - gt_joints[:, 0]) ** 2)))
                        foot_ids = [7, 8, 10, 11]
                        foot_rmse = float(np.sqrt(np.mean((joints[:, foot_ids] - gt_joints[:, foot_ids]) ** 2)))
                        base_rows.append({
                            'arm': arm, 'weights': weight, 'step': step, 'context': mode,
                            'reverse_index': timestep, 'loader_motion_key': keys[start + local],
                            'length_frames': n_frames,
                            'query_fraction': float(query[local].sum().item() / max(n_tok, 1)),
                            'epsilon_mse': float(token_mse[sample_ids == local].mean().item()),
                            'world_joint_rmse_m': j_rmse, 'root_rmse_m': root_rmse,
                            'foot_joint_rmse_m': foot_rmse,
                        })
                    print(json.dumps({'event': 'factorial_batch', 'arm': arm, 'weights': weight,
                                      'context': mode, 't': timestep, 'done': end,
                                      'total': len(motions)}), flush=True)
    outdir = ARTIFACT_ROOT / 'metrics' / 'context_noise'
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / 'per_motion.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(base_rows[0])); writer.writeheader(); writer.writerows(base_rows)
    summary = {}
    for r in base_rows:
        key = (r['arm'], r['weights'], r['context'], r['reverse_index'])
        summary.setdefault(str(key), []).append(r)
    aggregate = {k: {m: float(np.mean([r[m] for r in v])) for m in
                     ['epsilon_mse', 'world_joint_rmse_m', 'root_rmse_m', 'foot_joint_rmse_m']}
                 for k, v in summary.items()}
    (outdir / 'summary.json').write_text(json.dumps({
        'panel': 'heldout_denoising_inputs.npz', 'count': len(motions),
        'timestep_indices': t_indices, 'contexts': ['partial_clean_context', 'all_mask'],
        'imperfect_generated_context': 'not included: no paired generated context observation with valid ground-truth denoising target',
        'aggregate': aggregate,
    }, indent=2) + '\n')
    print(json.dumps({'complete': True, 'output': str(outdir), 'rows': len(base_rows)}), flush=True)


if __name__ == '__main__':
    main()
