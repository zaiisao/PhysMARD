#!/usr/bin/env python3
"""Matched correct-versus-shuffled P3 contact conditioning adaptation."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data._utils.collate import default_collate

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner, sha256_file
from utils.datasets import Text2MotionDataset


def seed_all(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def is_trainable_contact(name: str) -> bool:
    if name.startswith('contact_adapter.'):
        return not name.startswith(('contact_adapter.geometry_side.',
                                    'contact_adapter.geometry_projection.'))
    return '.contact_cross_attn.' in name

def is_conditioning_head(name: str) -> bool:
    return name in {
        'DiffMLPs.net.cond_embed.weight', 'DiffMLPs.net.cond_embed.bias',
        'DiffMLPs.net.final_layer.adaLN_modulation.1.weight',
        'DiffMLPs.net.final_layer.adaLN_modulation.1.bias',
    }

def restore_optimizer_by_name(optimizer, saved, current_names):
    """Retain compatible AdamW moments when a small head subset is newly unfrozen."""
    old_names = saved['optimizer_param_names']
    if old_names == current_names:
        optimizer.load_state_dict(saved['optimizer'])
        return
    new_state = optimizer.state_dict()
    old_opt = saved['optimizer']
    old_ids = [pid for group in old_opt['param_groups'] for pid in group['params']]
    new_ids = [pid for group in new_state['param_groups'] for pid in group['params']]
    new_by_name = dict(zip(current_names, new_ids))
    old_by_name = dict(zip(old_names, old_ids))
    for name in set(old_by_name) & set(new_by_name):
        if old_by_name[name] in old_opt['state']:
            new_state['state'][new_by_name[name]] = copy.deepcopy(old_opt['state'][old_by_name[name]])
    optimizer.load_state_dict(new_state)


def make_state(ckpt, choice: str):
    raw, ema = ckpt['mardm'], ckpt['ema_mardm']
    if choice == 'ema_raw_conditioner':
        out = {k: v.clone() for k, v in ema.items()}
        for k, v in raw.items():
            if (k.startswith('contact_adapter.state_') or
                    k.startswith('contact_adapter.ordered_state_') or
                    '.contact_cross_attn.' in k):
                out[k] = v.clone()
        return out
    if choice == 'ema':
        return {k: v.clone() for k, v in ema.items()}
    raise ValueError(choice)


def state_sha(state):
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode())
        h.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def capture_rng(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device))


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'], device)


def save_checkpoint(path, model, ema, optimizer, step, history, order, cursor,
                    order_generator, rng, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    trainable_names = set(metadata['trainable_names'])
    payload = dict(step=step,
                   raw_contact={k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                                if k in trainable_names},
                   ema_contact={k: v.detach().cpu().clone() for k, v in ema.state_dict().items()
                                if k in trainable_names},
                   optimizer=optimizer.state_dict(), optimizer_param_names=metadata['trainable_names'],
                   order=order, cursor=cursor, order_rng=order_generator.get_state(), rng=rng,
                   history=history, metadata=metadata)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=('L', 'S', 'P0', 'P1'), required=True)
    ap.add_argument('--device', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--initializer', default='/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
    ap.add_argument('--posterior', default='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
    ap.add_argument('--posterior-config', default='configs/physmard_p3_scheme2_adaptation.json')
    ap.add_argument('--dataset-root', default='/disk4/jaehoon/HumanML3D')
    ap.add_argument('--ae-checkpoint', default='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
    ap.add_argument('--initialization', choices=('ema_raw_conditioner', 'ema'), default='ema_raw_conditioner')
    ap.add_argument('--seed', type=int, default=2026121601)
    ap.add_argument('--updates', type=int, default=3000)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=75)
    ap.add_argument('--save-steps', type=int, nargs='+', default=[100, 300, 1000, 2000, 3000])
    ap.add_argument('--ema-decay', type=float, default=0.99)
    ap.add_argument('--unfreeze-conditioning-head', action='store_true')
    ap.add_argument('--head-lr', type=float, default=1e-5)
    ap.add_argument('--pidm-coefficient', type=float, default=0.0)
    ap.add_argument('--resume', default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError(f'Campaign requires visible CUDA, got {device}, cuda={torch.cuda.is_available()}')
    seed_all(args.seed, device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.dataset_root)
    mean = np.load(data_root / 'Mean.npy').astype(np.float32)
    std = np.load(data_root / 'Std.npy').astype(np.float32)
    dataset = Text2MotionDataset(mean, std, str(data_root / 'train.txt'), 't2m',
        str(data_root / 'new_joint_vecs'), str(data_root / 'texts'), 4, 196, 20, evaluation=False)
    order_generator = torch.Generator(device='cpu').manual_seed(args.seed + 19)
    order = torch.randperm(len(dataset), generator=order_generator).tolist()
    cursor = 0

    ae = AE_models['AE_Model'](input_width=67)
    ae_ckpt = torch.load(args.ae_checkpoint, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ckpt['ae'], strict=True)
    ae.to(device).eval().requires_grad_(False)
    p3 = P3PosteriorConditioner(args.posterior, args.posterior_config, device)

    model = physmard_manuscript(ae_dim=ae.output_emb_width, cond_mode='text', prediction='xstart',
        use_kl=False, contact_conditioning=True, contact_attention_mode='aligned_local',
        physics_weighting='inverse_variance', physics_mask='full', physics_ddim_steps=0,
        c_pidm=(args.pidm_coefficient if args.arm == 'P1' else 0.), use_penetration=False)
    base = torch.load(args.initializer, map_location='cpu', weights_only=False)
    initial_state = make_state(base, args.initialization)
    incompatible = model.load_state_dict(initial_state, strict=False)
    bad_missing = [k for k in incompatible.missing_keys
                   if not k.startswith('clip_model.') and 'ordered_state_projection.' not in k]
    if bad_missing or incompatible.unexpected_keys:
        raise RuntimeError(f'Unexpected checkpoint mismatch: missing={bad_missing}, unexpected={incompatible.unexpected_keys}')
    del base, initial_state, ae_ckpt
    model.to(device)
    ema = copy.deepcopy(model).to(device).eval()
    trainable_by_group = {'contact': [], 'head': []}
    for name, p in model.named_parameters():
        contact = is_trainable_contact(name)
        head = args.unfreeze_conditioning_head and is_conditioning_head(name)
        p.requires_grad_(contact or head)
        if contact: trainable_by_group['contact'].append((name,p))
        elif head: trainable_by_group['head'].append((name,p))
    for p in ema.parameters():
        p.requires_grad_(False)
    trainable = trainable_by_group['contact'] + trainable_by_group['head']
    names = [n for n, _ in trainable]
    param_groups = [dict(params=[p for _,p in trainable_by_group['contact']], lr=args.lr, lr_scale=1.0)]
    if trainable_by_group['head']:
        param_groups.append(dict(params=[p for _,p in trainable_by_group['head']], lr=args.head_lr, lr_scale=args.head_lr/args.lr))
    optimizer = AdamW(param_groups, lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-5)
    start_step = 0
    resume_origin = 0
    history = []
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['raw_contact'], strict=False)
        ema.load_state_dict(saved['ema_contact'], strict=False)
        restore_optimizer_by_name(optimizer, saved, names)
        start_step = int(saved['step'])
        resume_origin = start_step
        history = saved['history']
        order = saved['order']; cursor = saved['cursor']
        order_generator.set_state(saved['order_rng'])
        restore_rng(saved['rng'], device)

    metadata = dict(arm=args.arm, initialization=args.initialization,
        initialization_source=args.initializer, initialization_sha256=sha256_file(args.initializer),
        ae_checkpoint=args.ae_checkpoint, ae_sha256=sha256_file(args.ae_checkpoint),
        p3_checkpoint=args.posterior, p3_sha256=p3.checkpoint_sha256,
        p3_config=args.posterior_config, train_split=str(data_root / 'train.txt'),
        train_split_sha256=sha256_file(data_root / 'train.txt'), seed=args.seed,
        device=torch.cuda.get_device_name(device), update_budget=args.updates,
        batch_size=args.batch_size, lr=args.lr, warmup=args.warmup, ema_decay=args.ema_decay,
        unfreeze_conditioning_head=args.unfreeze_conditioning_head, head_lr=args.head_lr if args.unfreeze_conditioning_head else None,
        conditioning_demanding_probability=0.25, optimizer='AdamW betas=(0.9,0.99), weight_decay=1e-5',
        contact_attention='aligned_local', state_order='mean-pooled plus zero-init centered phase projection',
        trainable_names=names, trained_parameters=names,
        initialization_state_sha256=state_sha(model.state_dict()),
        arm_semantics=('correct P3 paths' if args.arm in ('L','P0','P1') else
                       'per-foot random nonzero whole-token circular shift'),
        resume_checkpoint=args.resume,
        resume_checkpoint_sha256=sha256_file(args.resume) if args.resume else None,
        pidm_coefficient=(args.pidm_coefficient if args.arm == 'P1' else 0.),
        objective=('native direct-xstart reconstruction + calibrated Eq. (111) P3 contact NLL'
                   if args.arm == 'P1' else
                   'native direct-xstart reconstruction; physics branch disabled'
                   if args.arm == 'P0' else 'native direct-xstart reconstruction only'))
    (out / 'configuration.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if not args.resume:
        save_checkpoint(out / 'checkpoint_000000.pt', model, ema, optimizer, 0, history,
                        order, cursor, order_generator, capture_rng(device), metadata)

    motion_mean = torch.as_tensor(mean, device=device)
    motion_std = torch.as_tensor(std, device=device)
    start_time = time.time()
    model.train()
    ema.eval()
    steps = sorted(set(args.save_steps + [args.updates]))
    while start_step < args.updates:
        if cursor + args.batch_size > len(order):
            order = torch.randperm(len(dataset), generator=order_generator).tolist()
            cursor = 0
        batch_ids = order[cursor:cursor + args.batch_size]
        cursor += args.batch_size
        batch = default_collate([dataset[i] for i in batch_ids])
        captions, motion, frame_lengths = batch
        motion = motion.to(device=device, dtype=torch.float32)
        frame_lengths = frame_lengths.to(device=device, dtype=torch.long)
        token_lengths = frame_lengths // 4
        with torch.no_grad():
            latent = ae.encode(motion)
            text = model.encode_text(captions)
            geometry, states = p3.sample(motion, frame_lengths, text, motion_mean, motion_std)
        # Both arms draw identical shift proposals; only S applies them.
        shift_uniform = torch.rand((len(batch_ids), 2), device=device)
        if args.arm == 'S':
            for b in range(len(batch_ids)):
                nframes = int(frame_lengths[b])
                ntokens = nframes // 4
                if ntokens > 1:
                    for foot in range(2):
                        shift = 1 + int(shift_uniform[b, foot].item() * (ntokens - 1))
                        states[b, foot, :nframes] = torch.roll(
                            states[b, foot, :nframes], shifts=4 * shift, dims=-1)
        # A per-batch input digest verifies paired data order/crop/caption parity.
        digest = hashlib.sha256()
        digest.update('\n'.join(captions).encode())
        digest.update(motion.detach().cpu().contiguous().numpy().tobytes())
        digest.update(frame_lengths.detach().cpu().numpy().tobytes())
        optimizer.zero_grad(set_to_none=True)
        extra_metrics = {}
        if args.arm in ('P0', 'P1'):
            loss, physics_metrics, native_loss, physics_loss = model.forward_loss(
                latent, captions, token_lengths, decoder=ae.decode, mean=motion_mean,
                std=motion_std, geometry=geometry, contact_states=states,
                contact_calibration=p3.calibration, return_terms=True,
                conditioning_demanding_probability=0.25)
            extra_metrics = {
                key: float(value.detach().cpu()) for key, value in physics_metrics.items()
                if torch.is_tensor(value) and value.numel() == 1
            }
            extra_metrics.update(native_loss=float(native_loss.detach().cpu()),
                                 physics_nll=float(physics_loss.detach().cpu()))
        else:
            loss = MARDM.forward_loss(model, latent, captions, token_lengths, geometry=geometry,
                contact_states=states, conditioning_demanding_probability=0.25)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], float('inf'))
        if not (torch.isfinite(loss) and torch.isfinite(grad_norm)):
            raise FloatingPointError(f'nonfinite step {start_step + 1}: loss={loss} grad={grad_norm}')
        step = start_step + 1
        lr = args.lr * min(1.0, (step - resume_origin) / max(args.warmup, 1)) if args.resume else args.lr * min(1.0, step / max(args.warmup,1))
        for group in optimizer.param_groups:
            group['lr'] = lr * float(group.get('lr_scale',1.0))
        optimizer.step()
        with torch.no_grad():
            for (name, p), ep in zip(model.named_parameters(), ema.parameters()):
                if is_trainable_contact(name):
                    decay=args.ema_decay
                elif args.unfreeze_conditioning_head and is_conditioning_head(name):
                    decay=0.999
                else:
                    continue
                ep.mul_(decay).add_(p, alpha=1.0 - decay)
        history.append(dict(step=step, loss=float(loss.detach()), grad_norm=float(grad_norm), lr=lr,
                            batch_sha256=digest.hexdigest(), elapsed_seconds=time.time() - start_time,
                            **extra_metrics))
        if step % 10 == 0:
            print(json.dumps(history[-1]), flush=True)
        if step in steps:
            save_checkpoint(out / f'checkpoint_{step:06d}.pt', model, ema, optimizer, step,
                            history, order, cursor, order_generator, capture_rng(device), metadata)
            with (out / 'training.jsonl').open('a') as f:
                f.write(json.dumps(history[-1]) + '\n')
            print(f'Saved {args.arm} checkpoint at update {step}', flush=True)
        start_step = step
    (out / 'completion.json').write_text(json.dumps(dict(status='complete', step=start_step,
        elapsed_seconds=time.time() - start_time, history_count=len(history)), indent=2) + '\n')


if __name__ == '__main__':
    main()
