#!/usr/bin/env python3
"""Generate paired development-panel outputs for baseline/T0/T1 checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common import ARTIFACT_ROOT, ROOT, build_models, sha256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['base', 'T0', 'T1'], required=True)
    ap.add_argument('--step', type=int, default=0)
    ap.add_argument('--weights', choices=['raw', 'ema'], default='raw')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--mar', type=int, choices=[1, 18], required=True)
    ap.add_argument('--cfg', type=float, choices=[1.0, 4.5], default=1.0)
    ap.add_argument('--limit', type=int, default=64)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--output-dir', type=Path, default=ARTIFACT_ROOT / 'generations')
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU generation fallback')
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    config = json.loads((ROOT / 'experiments/temporal_diffusion_head/config.json').read_text())
    panel = json.loads((ROOT / 'experiments/temporal_diffusion_head/manifests/dev_panel64.json').read_text())['items'][:args.limit]
    ae, model, _ = build_models(device)
    net = model.DiffMLPs.net
    if args.arm != 'base':
        cp_path = ARTIFACT_ROOT / 'checkpoints' / f'{args.arm}_step{args.step:04d}.pt'
        cp = torch.load(cp_path, map_location='cpu', weights_only=False)
        state = cp['adapter'] if args.weights == 'raw' else cp['ema_adapter']
        net.temporal_adapters[args.arm].load_state_dict(state, strict=True)
        net.active_temporal_adapter = args.arm
    else:
        net.active_temporal_adapter = None
        cp_path = None
    model.eval(); model.clip_model.eval(); ae.eval()
    mean = torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy'), dtype=torch.float32, device=device)
    std = torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy'), dtype=torch.float32, device=device)
    lengths = np.asarray([int(r['frames']) for r in panel], dtype=np.int32)
    physical = np.zeros((len(panel), 196, 67), dtype=np.float32)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    for start in range(0, len(panel), args.batch_size):
        rows = panel[start:start + args.batch_size]
        caps = [r['caption'] for r in rows]
        lens = torch.as_tensor([int(r['frames']) // 4 for r in rows], dtype=torch.long, device=device)
        with torch.no_grad():
            z = model.generate(caps, lens, timesteps=args.mar, cond_scale=args.cfg,
                               temperature=1.0, hard_pseudo_reorder=False)
            feat = ae.decode(z) * std + mean
        arr = feat.float().cpu().numpy()
        for j, row in enumerate(rows):
            n = int(row['frames'])
            physical[start+j, :n] = arr[j, :n]
        print(json.dumps({'done': min(start + len(rows), len(panel)), 'total': len(panel),
                           'arm': args.arm, 'step': args.step, 'weights': args.weights,
                           'mar': args.mar, 'cfg': args.cfg, 'seed': args.seed}), flush=True)
    tag = f'{args.arm}_step{args.step:04d}_{args.weights}_mar{args.mar}_cfg{args.cfg:g}_seed{args.seed}_n{len(panel)}'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / f'{tag}.npz'
    np.savez_compressed(
        out, recorded_physical=physical, lengths=lengths,
        captions=np.asarray([r['caption'] for r in panel]),
        motion_keys=np.asarray([r['motion_key'] for r in panel]),
        motion_ids=np.asarray([r['motion_id'] for r in panel]),
        panel_indices=np.asarray([r['panel_index'] for r in panel], dtype=np.int32),
        categories=np.asarray([r['category'] for r in panel]),
        generation_seed=np.asarray(args.seed, dtype=np.int64),
        cfg=np.asarray(args.cfg, dtype=np.float32), mar_iterations=np.asarray(args.mar, dtype=np.int32),
        fps=np.asarray(20, dtype=np.int32), temperature=np.asarray(1.0, dtype=np.float32),
        arm=np.asarray(args.arm), step=np.asarray(args.step, dtype=np.int32),
        weights=np.asarray(args.weights),
        base_checkpoint_sha256=np.asarray('142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526'),
        adapter_checkpoint_sha256=np.asarray(sha256(cp_path) if cp_path else 'none'),
        normalization=np.asarray('AE output denormalized with HumanML3D training Mean.npy and Std.npy'),
    )
    print(json.dumps({'archive': str(out), 'bytes': out.stat().st_size,
                      'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}), flush=True)


if __name__ == '__main__':
    main()
