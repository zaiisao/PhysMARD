#!/usr/bin/env python3
"""Paired validation-set denoising losses by timestep and MAR mask fraction."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from common import ARTIFACT_ROOT, DATA_ROOT, ROOT, build_models
from utils.datasets import Text2MotionDataset


def get_validation_batch(seed, count=64):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    mean = np.load(DATA_ROOT / 'Mean.npy'); std = np.load(DATA_ROOT / 'Std.npy')
    ds = Text2MotionDataset(mean, std, DATA_ROOT / 'val.txt', 't2m', DATA_ROOT / 'new_joint_vecs',
                            DATA_ROOT / 'texts', 4, 196, 20, evaluation=False)
    examples = []
    keys = []
    for i in range(count):
        key = ds.name_list[i]
        keys.append(key)
        examples.append(ds[i])
    return examples, keys


def paired_eval(model, ae, rows, arm, weight, step, device):
    net = model.DiffMLPs.net
    if arm == 'base':
        net.active_temporal_adapter = None
    else:
        cp = torch.load(ARTIFACT_ROOT / 'checkpoints' / f'{arm}_step{step:04d}.pt',
                        map_location='cpu', weights_only=False)
        state = cp['adapter'] if weight == 'raw' else cp['ema_adapter']
        net.temporal_adapters[arm].load_state_dict(state, strict=True)
        net.active_temporal_adapter = arm
    model.eval(); model.clip_model.eval(); ae.eval()
    records = []
    num_diffusion_steps = model.DiffMLPs.train_diffusion.num_timesteps
    by_t = {f't{q}': {'sum': 0.0, 'n': 0} for q in range(4)}
    by_mask = {f'm{q}': {'sum': 0.0, 'n': 0} for q in range(3)}
    batch_size = 8
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start+batch_size]
        captions = [r[0] for r in batch]
        motion = torch.as_tensor(np.stack([r[1] for r in batch]), dtype=torch.float32, device=device)
        lengths = torch.as_tensor([int(r[2]) for r in batch], dtype=torch.long, device=device)
        with torch.no_grad():
            lat = ae.encode(motion)
            torch.manual_seed(12000 + start // batch_size)
            torch.cuda.manual_seed_all(12000 + start // batch_size)
            details = model.forward_loss(lat, captions, lengths // 4, return_details=True)
        losses = details['diffusion_token_losses'].float().cpu().numpy()
        timesteps = details['diffusion_timesteps'].cpu().numpy()
        sample_ids = details['selected_sample_ids_replicated'].cpu().numpy()
        mask_frac = details['mask_fraction_per_sequence'].cpu().numpy()
        if start == 0:
            print(json.dumps({'event': 'shape_check', 'loss': list(losses.shape),
                              'timesteps': list(timesteps.shape), 'sample_ids': list(sample_ids.shape),
                              'valid_timestep_count': int(np.isfinite(timesteps).sum()),
                              'timestep_min': int(timesteps.min()), 'timestep_max': int(timesteps.max()),
                              'diffusion_steps': num_diffusion_steps,
                              'unique_sample_ids': np.unique(sample_ids).tolist()}), flush=True)
        per_motion = {i: [] for i in range(len(batch))}
        for loss, t, sample_id in zip(losses, timesteps, sample_ids):
            per_motion[int(sample_id)].append(float(loss))
            tbin = min(int(t) * 4 // num_diffusion_steps, 3)
            by_t[f't{tbin}']['sum'] += float(loss)
            by_t[f't{tbin}']['n'] += 1
            mbin = min(int(mask_frac[int(sample_id)] * 3), 2)
            by_mask[f'm{mbin}']['sum'] += float(loss)
            by_mask[f'm{mbin}']['n'] += 1
        for i, (caption, motion_np, length) in enumerate(batch):
            vals = per_motion[i]
            records.append({
                'arm': arm, 'weights': weight, 'step': step,
                'validation_key': str(start + i), 'loader_motion_key': '',
                'caption': caption, 'length_frames': int(length),
                'mask_fraction': float(mask_frac[i]),
                'epsilon_mse': float(np.mean(vals)) if vals else None,
            })
    for k, v in by_t.items():
        v['mean'] = v['sum'] / max(v['n'], 1)
    for k, v in by_mask.items():
        v['mean'] = v['sum'] / max(v['n'], 1)
    return records, {'by_timestep_quartile_0_999': by_t, 'by_query_mask_fraction_tertile': by_mask}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--count', type=int, default=64)
    ap.add_argument('--steps', nargs='+', type=int, default=[0, 16, 100, 300, 1000])
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU checkpoint evaluation')
    device = torch.device(args.device); torch.cuda.set_device(device)
    rows, keys = get_validation_batch(8137, args.count)
    refs = ARTIFACT_ROOT / 'references'
    refs.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(refs / 'heldout_denoising_inputs.npz',
                        normalized_motions=np.stack([r[1] for r in rows]).astype(np.float32),
                        lengths=np.asarray([int(r[2]) for r in rows], dtype=np.int32),
                        captions=np.asarray([r[0] for r in rows]), loader_keys=np.asarray(keys),
                        seed=np.asarray(8137, dtype=np.int64),
                        normalization=np.asarray('HumanML3D training Mean/Std used by AE encoder'))
    ae, model, _ = build_models(device)
    model.requires_grad_(False); model.eval(); model.clip_model.eval(); ae.eval()
    results = []
    all_rows = []
    arms = [('base', 'raw', 0)]
    for step in args.steps:
        if step == 0:
            continue
        for arm in ['T0', 'T1']:
            for weight in ['raw', 'ema']:
                arms.append((arm, weight, step))
    for arm, weight, step in arms:
        recs, aggregate = paired_eval(model, ae, rows, arm, weight, step, device)
        # Dataset row identifiers are retained so the held-out crop can be recreated.
        for row, key in zip(recs, keys):
            row['loader_motion_key'] = key
        all_rows.extend(recs)
        valid_losses = [r['epsilon_mse'] for r in recs if r['epsilon_mse'] is not None]
        results.append({'arm': arm, 'weights': weight, 'step': step,
                        'heldout_count': args.count, 'aggregate': aggregate,
                        'mean_epsilon_mse': float(np.mean(valid_losses)),
                        'motions_with_observed_queries': len(valid_losses),
                        'motions_without_observed_queries': args.count-len(valid_losses)})
        print(json.dumps(results[-1]), flush=True)
    out = ARTIFACT_ROOT / 'metrics' / 'heldout_denoising'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'per_motion.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader(); writer.writerows(all_rows)
    (out / 'summary.json').write_text(json.dumps({'seed': 8137, 'heldout_count': args.count,
                                                   'validation_keys': keys, 'results': results}, indent=2) + '\n')
    print(json.dumps({'complete': True, 'output': str(out), 'rows': len(all_rows)}), flush=True)


if __name__ == '__main__':
    main()
