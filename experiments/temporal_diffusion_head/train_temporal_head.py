#!/usr/bin/env python3
"""Paired 1,000-update adapter-only T0/T1 training on original MARDM epsilon loss."""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from common import (ARTIFACT_ROOT, DATA_ROOT, ROOT, build_models, capture_rng,
                    restore_rng, write_provenance)
from utils.datasets import Text2MotionDataset


MILESTONES = [0, 16, 100, 300, 1000]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def grad_norm(parameters):
    squares = [p.grad.detach().float().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(squares).sum().sqrt()) if squares else 0.0


def param_norm(parameters):
    squares = [p.detach().float().square().sum() for p in parameters]
    return float(torch.stack(squares).sum().sqrt()) if squares else 0.0


class StatefulBatchStream:
    """Fixed sample order with saved permutation/cursor; dataset augmentation RNG is global."""
    def __init__(self, dataset, batch_size, seed):
        self.dataset = dataset
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(len(dataset), generator=self.generator).tolist()
        self.cursor = 0

    def next(self):
        if self.cursor + self.batch_size > len(self.order):
            self.order = torch.randperm(len(self.dataset), generator=self.generator).tolist()
            self.cursor = 0
        ids = self.order[self.cursor:self.cursor + self.batch_size]
        self.cursor += self.batch_size
        rows = [self.dataset[i] for i in ids]
        return default_collate(rows)

    def state_dict(self):
        return {'order': self.order, 'cursor': self.cursor, 'generator': self.generator.get_state(),
                'batch_size': self.batch_size}

    def load_state_dict(self, state):
        self.order = state['order']
        self.cursor = int(state['cursor'])
        self.generator.set_state(state['generator'])


def make_dataset():
    root = DATA_ROOT
    mean = np.load(root / 'Mean.npy')
    std = np.load(root / 'Std.npy')
    dataset = Text2MotionDataset(mean, std, root / 'train.txt', 't2m', root / 'new_joint_vecs',
                                root / 'texts', 4, 196, 20, evaluation=False)
    return dataset


def save_milestone(step, net, optimizers, ema, stream, logs, fixed_eval):
    out_dir = ARTIFACT_ROOT / 'checkpoints'
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ['T0', 'T1']:
        state = {
            'step': step,
            'arm': name,
            'adapter': {k: v.detach().cpu() for k, v in net.temporal_adapters[name].state_dict().items()},
            'ema_adapter': {k: v.detach().cpu() for k, v in ema[name].items()},
            'optimizer': optimizers[name].state_dict(),
            'rng': capture_rng(),
            'stream': stream.state_dict(),
            'log_tail': logs[-200:],
            'fixed_eval': fixed_eval,
            'provenance': {
                'base_checkpoint_sha256': '142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526',
                'ae_sha256': 'a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79',
                'optimizer': 'AdamW(beta=(0.9,0.99), weight_decay=1e-5)',
                'lr': 1e-4,
                'ema_decay': 0.995,
                'objective': 'original MARDM DDPM epsilon-prediction MSE; no physical likelihood',
            },
        }
        tmp = out_dir / f'{name}_step{step:04d}.pt.tmp'
        final = out_dir / f'{name}_step{step:04d}.pt'
        torch.save(state, tmp)
        tmp.replace(final)
        print(json.dumps({'event': 'checkpoint', 'step': step, 'arm': name,
                          'path': str(final), 'bytes': final.stat().st_size}), flush=True)


def make_fixed_batch(dataset, batch_size=8, seed=7781):
    py = random.getstate(); np_state = np.random.get_state(); ts = torch.get_rng_state()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rows = [dataset[i] for i in range(batch_size)]
    random.setstate(py); np.random.set_state(np_state); torch.set_rng_state(ts)
    return default_collate(rows)


def eval_fixed(model, ae, batch, device, arm, seed=9923):
    net = model.DiffMLPs.net
    net.active_temporal_adapter = arm
    model.eval(); model.clip_model.eval()
    captions, motion, lengths = batch
    motion = motion.float().to(device)
    lengths = torch.as_tensor(lengths, device=device).long() // 4
    with torch.no_grad():
        latents = ae.encode(motion)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        loss = model.forward_loss(latents, captions, lengths)
    model.train(); model.clip_model.eval()
    return float(loss.item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--resume-step', type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU training')
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_all(args.seed)
    provenance = write_provenance(None)
    dataset = make_dataset()
    stream = StatefulBatchStream(dataset, args.batch_size, args.seed + 1)
    ae, model, _ = build_models(device)
    model.requires_grad_(False)
    for adapter in model.DiffMLPs.net.temporal_adapters.values():
        adapter.requires_grad_(True)
    model.train(); model.clip_model.eval()
    ae.eval()
    net = model.DiffMLPs.net
    net.collect_adapter_stats = True
    optimizers = {
        name: torch.optim.AdamW(net.temporal_adapters[name].parameters(), lr=args.lr,
                                betas=(0.9, 0.99), weight_decay=1e-5)
        for name in ['T0', 'T1']
    }
    ema = {name: {k: v.detach().clone() for k, v in net.temporal_adapters[name].state_dict().items()}
           for name in ['T0', 'T1']}
    decay = 0.995
    fixed_batch = make_fixed_batch(dataset)
    out_dir = ARTIFACT_ROOT / 'checkpoints'
    out_dir.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_ROOT / 'logs').mkdir(parents=True, exist_ok=True)
    log_path = ARTIFACT_ROOT / 'logs/training.jsonl'
    logs = []
    start_step = 0
    if args.resume_step:
        raise NotImplementedError('Resume is deliberately explicit and requires a paired-state manifest.')
    save_milestone(0, net, optimizers, ema, stream, logs, {
        name: eval_fixed(model, ae, fixed_batch, device, name) for name in ['T0', 'T1']
    })
    training_started = time.time()
    for step in range(1, args.updates + 1):
        captions, motion, lengths = stream.next()
        motion = motion.detach().float().to(device)
        lengths = torch.as_tensor(lengths, device=device).long()
        with torch.no_grad():
            latent = ae.encode(motion)
        lengths = lengths // 4

        rng_before = capture_rng()
        pair_results = {}
        post_rng = {}
        for name in ['T0', 'T1']:
            restore_rng(rng_before)
            net.active_temporal_adapter = name
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            loss = model.forward_loss(latent, captions, lengths)
            loss.backward()
            params = list(net.temporal_adapters[name].parameters())
            gnorm = grad_norm(params)
            pnorm = param_norm(params)
            opt.step()
            with torch.no_grad():
                for key, value in net.temporal_adapters[name].state_dict().items():
                    ema[name][key].mul_(decay).add_(value.detach(), alpha=1 - decay)
            pair_results[name] = {
                'loss': float(loss.detach()), 'grad_norm': gnorm, 'parameter_norm': pnorm,
                'adapter_delta_rms': net.last_adapter_delta_rms,
                'base_epsilon_rms': net.last_base_output_rms,
                'adapter_to_epsilon_ratio': net.last_adapter_delta_rms / max(net.last_base_output_rms, 1e-12),
            }
            post_rng[name] = capture_rng()
        # Exact stochastic parity is an invariant: the pair advances RNG once.
        same_cuda = all(torch.equal(a, b) for a, b in zip(post_rng['T0']['cuda'], post_rng['T1']['cuda']))
        same_torch = torch.equal(post_rng['T0']['torch'], post_rng['T1']['torch'])
        same_python = post_rng['T0']['python'] == post_rng['T1']['python']
        same_numpy = np.array_equal(post_rng['T0']['numpy'][1], post_rng['T1']['numpy'][1])
        if not (same_cuda and same_torch and same_python and same_numpy):
            raise RuntimeError(f'Paired RNG streams diverged at update {step}')
        restore_rng(post_rng['T1'])
        record = {'step': step, 'rng_parity': True, 'pair': pair_results,
                  'elapsed_seconds': time.time() - training_started,
                  'gpu_peak_memory_mb': torch.cuda.max_memory_allocated(device) / 2**20}
        logs.append(record)
        if step % 16 == 0 or step in MILESTONES:
            print(json.dumps(record), flush=True)
            with log_path.open('a') as f:
                f.write(json.dumps(record) + '\n')
        if step in MILESTONES:
            fixed = {name: eval_fixed(model, ae, fixed_batch, device, name) for name in ['T0', 'T1']}
            record['fixed_eval_loss'] = fixed
            save_milestone(step, net, optimizers, ema, stream, logs, fixed)
    summary = {'completed_updates': args.updates, 'elapsed_seconds': time.time() - training_started,
               'device': torch.cuda.get_device_name(device), 'provenance': provenance,
               'lr': args.lr, 'batch_size': args.batch_size, 'seed': args.seed,
               'milestones': MILESTONES}
    (ARTIFACT_ROOT / 'training_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'event': 'complete', **summary}), flush=True)


if __name__ == '__main__':
    main()
