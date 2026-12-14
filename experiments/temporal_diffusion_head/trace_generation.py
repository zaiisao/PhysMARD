#!/usr/bin/env python3
"""Save coherent MAR=1 clean estimates through all 50 DDPM reverse steps."""
import json
from pathlib import Path

import numpy as np
import torch

from common import ARTIFACT_ROOT, DATA_ROOT, ROOT, build_models
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch


def smooth5(q):
    if len(q) < 5:
        return q.copy()
    p = np.concatenate([q[:1].repeat(2, 0), q, q[-1:].repeat(2, 0)], axis=0)
    c = np.concatenate([np.zeros((1, *q.shape[1:])), np.cumsum(p, axis=0)], axis=0)
    return (c[5:] - c[:-5]) / 5.0


def independent_metrics(features, length):
    joints = recover_from_ric_torch(torch.as_tensor(features[:length])).detach().cpu().numpy()
    feet = joints[:, [7, 8, 10, 11]]
    fpos = feet[..., (0, 2)]
    fvel = np.diff(fpos, axis=0) * 20.0
    speed = np.linalg.norm(fvel, axis=-1)
    near = np.minimum(feet[:-1, :, 1], feet[1:, :, 1]) <= .05
    q = fpos.reshape(length, 8)
    hf = q - smooth5(q)
    root = joints[:, 0, (0, 2)]
    return {
        'near_floor_foot_speed_m_s': float(speed[near].mean()) if near.any() else None,
        'high_frequency_foot_jitter_rms_m': float(np.sqrt(np.mean(np.sum(hf**2, axis=-1)))),
        'root_travel_m': float(np.linalg.norm(np.diff(root, axis=0), axis=-1).sum()),
        'foot_speed_m_s_mean': float(np.linalg.norm(np.diff(feet, axis=0), axis=-1).mean() * 20.0),
        'ground_penetration_fraction': float((feet[..., 1] < -.005).mean()),
        'near_floor_frame_fraction': float((feet[..., 1] <= .05).mean()),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for reverse diffusion tracing')
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    panel = json.loads((ROOT / 'experiments/temporal_diffusion_head/manifests/dev_panel64.json').read_text())['items']
    selected = []
    for category in ['stationary', 'walking', 'running', 'jumping', 'dancing']:
        selected.append(next(r for r in panel if r['category'] == category))
    ae, model, _ = build_models(device)
    net = model.DiffMLPs.net
    model.eval(); model.clip_model.eval(); ae.eval()
    mean = torch.as_tensor(np.load(DATA_ROOT / 'Mean.npy'), dtype=torch.float32, device=device)
    std = torch.as_tensor(np.load(DATA_ROOT / 'Std.npy'), dtype=torch.float32, device=device)
    caps = [r['caption'] for r in selected]
    lengths_frames = np.asarray([int(r['frames']) for r in selected], dtype=np.int32)
    lengths_tokens = torch.as_tensor(lengths_frames // 4, dtype=torch.long, device=device)
    all_motion = []
    metric_rows = []
    settings = [('base', 'raw', 0)] + [(a, w, 1000) for a in ['T0', 'T1'] for w in ['raw', 'ema']]
    for arm, weight, step in settings:
        if arm == 'base':
            net.active_temporal_adapter = None
        else:
            cp = torch.load(ARTIFACT_ROOT / 'checkpoints' / f'{arm}_step{step:04d}.pt',
                            map_location='cpu', weights_only=False)
            state = cp['adapter'] if weight == 'raw' else cp['ema_adapter']
            net.temporal_adapters[arm].load_state_dict(state, strict=True)
            net.active_temporal_adapter = arm
        seed = 55113
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            z_final, trace = model.generate(caps, lengths_tokens, timesteps=1, cond_scale=1.0,
                                            temperature=1.0, return_trace=True)
        stage = trace[0]
        if len(stage) != 50:
            raise RuntimeError(f'expected 50 reverse steps, got {len(stage)}')
        decoded_states = []
        for reverse_index, z_state in enumerate(stage):
            with torch.no_grad():
                feat = ae.decode(z_state.permute(0, 2, 1)) * std + mean
            arr = feat.float().cpu().numpy()
            decoded_states.append(arr)
            for i, row in enumerate(selected):
                metrics = independent_metrics(arr[i], int(lengths_frames[i]))
                metric_rows.append({'arm': arm, 'weights': weight, 'step': step,
                                    'motion_key': row['motion_key'], 'motion_id': row['motion_id'],
                                    'caption': row['caption'], 'category': row['category'],
                                    'length_frames': int(lengths_frames[i]),
                                    'reverse_index': reverse_index,
                                    'diffusion_timestep': 49 - reverse_index,
                                    **metrics})
        all_motion.append(np.stack(decoded_states, axis=0))
        print(json.dumps({'event': 'trace_complete', 'arm': arm, 'weights': weight,
                          'states': len(stage), 'motions': len(selected)}), flush=True)
    array = np.stack(all_motion, axis=0).astype(np.float32)  # [condition, t, motion, frame, feat]
    outdir = ARTIFACT_ROOT / 'traces'
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / 'mar1_ddpm50_clean_estimate_traces.npz'
    np.savez_compressed(out, recorded_physical_trace=array,
                        lengths=lengths_frames, captions=np.asarray(caps),
                        motion_keys=np.asarray([r['motion_key'] for r in selected]),
                        motion_ids=np.asarray([r['motion_id'] for r in selected]),
                        categories=np.asarray([r['category'] for r in selected]),
                        settings=np.asarray([f'{a}:{w}:{s}' for a,w,s in settings]),
                        reverse_indices=np.arange(50, dtype=np.int32),
                        diffusion_timesteps=np.arange(49, -1, -1, dtype=np.int32),
                        cfg=np.asarray(1.0, dtype=np.float32), mar_iterations=np.asarray(1, dtype=np.int32),
                        seed=np.asarray(55113, dtype=np.int64),
                        note=np.asarray('Every entry is a complete-sequence predicted clean estimate at one DDPM step; MAR=1 queries all valid tokens.'))
    metrics_path = outdir / 'trace_physical_metrics.jsonl'
    metrics_path.write_text(''.join(json.dumps(r) + '\n' for r in metric_rows))
    print(json.dumps({'complete': True, 'archive': str(out), 'shape': list(array.shape),
                      'metric_rows': len(metric_rows)}), flush=True)


if __name__ == '__main__':
    main()
