#!/usr/bin/env python3
"""Paired multi-arm generation grid; loads the frozen foundation once per job."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import ARTIFACT_ROOT, ROOT, build_models, sha256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--limit', type=int, default=64)
    ap.add_argument('--arms', nargs='+', default=['base', 'T0', 'T1'])
    ap.add_argument('--weights', nargs='+', choices=['raw', 'ema'], default=['raw', 'ema'])
    ap.add_argument('--mars', nargs='+', type=int, default=[1, 18])
    ap.add_argument('--cfgs', nargs='+', type=float, default=[1.0, 4.5])
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=8)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU generation fallback')
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    panel_path = ROOT / 'experiments/temporal_diffusion_head/manifests/dev_panel64.json'
    panel = json.loads(panel_path.read_text())['items'][:args.limit]
    ae, model, _ = build_models(device)
    net = model.DiffMLPs.net
    model.eval(); model.clip_model.eval(); ae.eval()
    mean = torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy'), dtype=torch.float32, device=device)
    std = torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy'), dtype=torch.float32, device=device)
    out_dir = ARTIFACT_ROOT / 'generations'
    out_dir.mkdir(parents=True, exist_ok=True)
    lengths = np.asarray([int(r['frames']) for r in panel], dtype=np.int32)
    base_sha = '142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526'
    records = []
    for arm in args.arms:
        weight_choices = ['raw'] if arm == 'base' else args.weights
        for weight in weight_choices:
            adapter_path = None
            if arm == 'base':
                net.active_temporal_adapter = None
            else:
                adapter_path = ARTIFACT_ROOT / 'checkpoints' / f'{arm}_step{args.step:04d}.pt'
                cp = torch.load(adapter_path, map_location='cpu', weights_only=False)
                state = cp['adapter'] if weight == 'raw' else cp['ema_adapter']
                net.temporal_adapters[arm].load_state_dict(state, strict=True)
                net.active_temporal_adapter = arm
            for mar in args.mars:
                for cfg in args.cfgs:
                    condition_started = time.time()
                    physical = np.zeros((len(panel), 196, 67), dtype=np.float32)
                    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
                    for start in range(0, len(panel), args.batch_size):
                        rows = panel[start:start + args.batch_size]
                        caps = [r['caption'] for r in rows]
                        lens = torch.as_tensor([int(r['frames']) // 4 for r in rows],
                                               dtype=torch.long, device=device)
                        with torch.no_grad():
                            z = model.generate(caps, lens, timesteps=mar, cond_scale=cfg,
                                               temperature=1.0, hard_pseudo_reorder=False)
                            feat = ae.decode(z) * std + mean
                        arr = feat.float().cpu().numpy()
                        for j, row in enumerate(rows):
                            n = int(row['frames'])
                            physical[start+j, :n] = arr[j, :n]
                        print(json.dumps({'event': 'batch_done', 'arm': arm, 'weights': weight,
                                          'step': args.step, 'mar': mar, 'cfg': cfg,
                                          'seed': args.seed, 'done': min(start+len(rows), len(panel)),
                                          'total': len(panel)}), flush=True)
                    tag = f'{arm}_step{args.step:04d}_{weight}_mar{mar}_cfg{cfg:g}_seed{args.seed}_n{len(panel)}'
                    out = out_dir / f'{tag}.npz'
                    np.savez_compressed(
                        out, recorded_physical=physical, lengths=lengths,
                        captions=np.asarray([r['caption'] for r in panel]),
                        motion_keys=np.asarray([r['motion_key'] for r in panel]),
                        motion_ids=np.asarray([r['motion_id'] for r in panel]),
                        panel_indices=np.asarray([r['panel_index'] for r in panel], dtype=np.int32),
                        categories=np.asarray([r['category'] for r in panel]),
                        generation_seed=np.asarray(args.seed, dtype=np.int64),
                        cfg=np.asarray(cfg, dtype=np.float32), mar_iterations=np.asarray(mar, dtype=np.int32),
                        fps=np.asarray(20, dtype=np.int32), temperature=np.asarray(1.0, dtype=np.float32),
                        arm=np.asarray(arm), step=np.asarray(args.step, dtype=np.int32),
                        weights=np.asarray(weight), base_checkpoint_sha256=np.asarray(base_sha),
                        adapter_checkpoint_sha256=np.asarray(sha256(adapter_path) if adapter_path else 'none'),
                        normalization=np.asarray('AE output denormalized with HumanML3D training Mean.npy and Std.npy'),
                    )
                    row = {'archive': str(out), 'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
                           'size_bytes': out.stat().st_size, 'arm': arm, 'step': args.step,
                           'weights': weight, 'mar': mar, 'cfg': cfg, 'seed': args.seed,
                           'panel_count': len(panel), 'generation_seconds': time.time() - condition_started,
                           'seconds_per_motion': (time.time() - condition_started) / len(panel)}
                    records.append(row)
                    print(json.dumps({'event': 'archive_complete', **row}), flush=True)
    manifest = {'base_checkpoint_sha256': base_sha, 'panel_sha256': hashlib.sha256(panel_path.read_bytes()).hexdigest(),
                'device': torch.cuda.get_device_name(device), 'settings': records}
    path = out_dir / f'grid_step{args.step:04d}_seed{args.seed}_n{len(panel)}.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'event': 'grid_complete', 'manifest': str(path), 'count': len(records)}), flush=True)


if __name__ == '__main__':
    main()
