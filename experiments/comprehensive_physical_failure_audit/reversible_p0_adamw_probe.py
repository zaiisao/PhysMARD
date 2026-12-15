#!/usr/bin/env python3
"""One-batch reversible native-vs-Eq.51 AdamW response at the saved P0 state.

No checkpoint is written and no persistent optimizer/model state is changed.
The probe resumes the saved training RNG/order long enough to reconstruct the
next P0 batch, measures separate gradients, then compares two AdamW deltas from
identical saved moments and parameters.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data._utils.collate import default_collate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'experiments/contact_conditioning_recovery'))
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from utils.datasets import Text2MotionDataset
from train_contact_arms import (capture_rng, is_conditioning_head, is_trainable_contact,
                                make_state, restore_rng, seed_all)

P0 = Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt')
OUT = ROOT / 'experiments/comprehensive_physical_failure_audit/results/reversible_p0_adamw'
DATA = Path('/disk4/jaehoon/HumanML3D')
INIT = Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
P3 = Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
P3_CONFIG = ROOT / 'configs/physmard_p3_scheme2_adaptation.json'


def flat_grads(grads, params):
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1)
                      for p, g in zip(params, grads)])


def sha_tensor_map(state):
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this bounded diagnostic')
    torch.cuda.set_device(device)
    seed_all(2026121601, device)
    OUT.mkdir(parents=True, exist_ok=True)

    ck = torch.load(P0, map_location='cpu', weights_only=False)
    base = torch.load(INIT, map_location='cpu', weights_only=False)
    model = physmard_manuscript(ae_dim=512, cond_mode='text', prediction='xstart',
        use_kl=False, contact_conditioning=True, contact_attention_mode='aligned_local',
        physics_weighting='uniform', physics_mask='full', physics_ddim_steps=0,
        c_pidm=1.0, use_penetration=False)
    state = make_state(base, 'ema_raw_conditioner')
    mismatch = model.load_state_dict(state, strict=False)
    bad = [k for k in mismatch.missing_keys if not k.startswith('clip_model.') and
           'ordered_state_projection.' not in k]
    if bad or mismatch.unexpected_keys:
        raise RuntimeError(f'initializer mismatch: missing={bad}, unexpected={mismatch.unexpected_keys}')
    model.load_state_dict(ck['raw_contact'], strict=False)
    model.to(device).train()
    ae = AE_models['AE_Model'](input_width=67)
    ae_ck = torch.load(AE_PATH, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ck['ae'], strict=True)
    ae.to(device).eval().requires_grad_(False)
    mean = np.load(DATA/'Mean.npy').astype(np.float32)
    std = np.load(DATA/'Std.npy').astype(np.float32)
    dataset = Text2MotionDataset(mean, std, str(DATA/'train.txt'), 't2m',
        str(DATA/'new_joint_vecs'), str(DATA/'texts'), 4, 196, 20, evaluation=False)
    p3 = P3PosteriorConditioner(str(P3), str(P3_CONFIG), device)

    groups = {'contact': [], 'head': []}
    for n, p in model.named_parameters():
        p.requires_grad_(False)
        if is_trainable_contact(n):
            p.requires_grad_(True); groups['contact'].append((n,p))
        elif is_conditioning_head(n):
            p.requires_grad_(True); groups['head'].append((n,p))
    trainable = groups['contact'] + groups['head']
    names = [n for n,_ in trainable]
    if names != ck['optimizer_param_names']:
        raise RuntimeError(f"optimizer parameter mismatch: {len(names)} vs {len(ck['optimizer_param_names'])}")
    param_groups = [dict(params=[p for _,p in groups['contact']], lr=1e-4, lr_scale=1.0)]
    if groups['head']:
        param_groups.append(dict(params=[p for _,p in groups['head']], lr=1e-5, lr_scale=0.1))
    opt = AdamW(param_groups, lr=1e-4, betas=(0.9,0.99), weight_decay=1e-5)
    opt.load_state_dict(ck['optimizer'])

    # Recreate the exact next P0 train batch and its conditioning draws.
    order = ck['order']; cursor = int(ck['cursor'])
    if cursor + 16 > len(order):
        raise RuntimeError('next P0 batch crosses the epoch boundary; not replayed by this minimal probe')
    ids = order[cursor:cursor+16]
    restore_rng(ck['rng'], device)
    batch = default_collate([dataset[i] for i in ids])
    captions, motion, frame_lengths = batch
    motion = motion.to(device=device, dtype=torch.float32)
    frame_lengths = frame_lengths.to(device=device, dtype=torch.long)
    token_lengths = frame_lengths // 4
    motion_mean = torch.as_tensor(mean, device=device)
    motion_std = torch.as_tensor(std, device=device)
    with torch.no_grad():
        latent = ae.encode(motion)
        text = model.encode_text(captions)
        geometry, states = p3.sample(motion, frame_lengths, text, motion_mean, motion_std)
    # Capture the stochastic state immediately before the original forward call.
    pre_forward_rng = capture_rng(device)
    combined, _, native, physics = model.forward_loss(
        latent, captions, token_lengths, decoder=ae.decode, mean=motion_mean, std=motion_std,
        geometry=geometry, contact_states=states, contact_calibration=p3.calibration,
        return_terms=True, conditioning_demanding_probability=0.25)
    params = [p for _,p in trainable]
    native_g = torch.autograd.grad(native, params, retain_graph=True, allow_unused=True)
    physics_g = torch.autograd.grad(physics, params, retain_graph=False, allow_unused=True)
    gn = flat_grads(native_g, params)
    gp = flat_grads(physics_g, params)
    native_norm = float(gn.norm().cpu()); phys_norm = float(gp.norm().cpu())
    # A bounded 5% Euclidean gradient budget, as a diagnostic scaling only.
    alpha = 0.05 * native_norm / max(phys_norm, 1e-12)
    weighted_ratio = float((alpha * gp).norm().cpu() / max(native_norm,1e-12))

    initial_params = [p.detach().clone() for p in params]
    initial_opt = copy.deepcopy(opt.state_dict())
    initial_rng = capture_rng(device)
    def apply(grads):
        opt.load_state_dict(copy.deepcopy(initial_opt))
        with torch.no_grad():
            for p, p0 in zip(params, initial_params): p.copy_(p0)
        opt.zero_grad(set_to_none=True)
        offset = 0
        for p, g in zip(params, grads):
            p.grad = g.detach().clone().reshape_as(p)
        opt.step()
        return torch.cat([(p.detach()-p0).reshape(-1) for p,p0 in zip(params,initial_params)]).clone()

    d0 = apply(native_g)
    d1g = [None if a is None and b is None else
           (torch.zeros_like(p) if a is None else a) + alpha*(torch.zeros_like(p) if b is None else b)
           for p,a,b in zip(params,native_g,physics_g)]
    d1 = apply(d1g)
    incremental = d1-d0
    def evaluate_delta(delta):
        offset = 0
        with torch.no_grad():
            for p,p0 in zip(params,initial_params):
                n=p0.numel(); p.copy_(p0+delta[offset:offset+n].reshape_as(p0)); offset+=n
        restore_rng(pre_forward_rng, device)
        with torch.no_grad():
            _, metrics, nloss, ploss = model.forward_loss(
                latent, captions, token_lengths, decoder=ae.decode, mean=motion_mean, std=motion_std,
                geometry=geometry, contact_states=states, contact_calibration=p3.calibration,
                return_terms=True, conditioning_demanding_probability=0.25)
        vals={k:float(v.detach().cpu()) for k,v in metrics.items()
              if torch.is_tensor(v) and v.numel()==1}
        vals['native_loss']=float(nloss.detach().cpu()); vals['eq51_loss']=float(ploss.detach().cpu())
        return vals
    zero_delta=torch.zeros_like(d0)
    source_response={'initial':evaluate_delta(zero_delta),
                     'native_adamw':evaluate_delta(d0),
                     'native_plus_eq51_adamw':evaluate_delta(d1)}
    # Restore every mutable quantity checked by the probe.
    with torch.no_grad():
        for p,p0 in zip(params,initial_params): p.copy_(p0)
    opt.load_state_dict(copy.deepcopy(initial_opt))
    restore_rng(initial_rng, device)
    if any(not torch.equal(p,p0) for p,p0 in zip(params,initial_params)):
        raise RuntimeError('parameter restoration failed')

    report = {
        'status':'complete', 'device':torch.cuda.get_device_name(device),
        'p0_checkpoint':str(P0), 'p0_step':int(ck['step']),
        'sha256':{'p0_checkpoint':sha_file(P0),'initializer':sha_file(INIT),
                  'ae_checkpoint':sha_file(AE_PATH),'p3_checkpoint':sha_file(P3),
                  'p0_metadata_initializer':ck['metadata'].get('initialization_sha256'),
                  'p0_metadata_ae':ck['metadata'].get('ae_sha256'),
                  'p0_metadata_p3':ck['metadata'].get('p3_sha256')},
        'initializer':str(INIT), 'initializer_choice':'EMA S2-B backbone + raw contact conditioner, overlaid with P0 raw trainable weights',
        'optimizer':'saved P0 AdamW moments, beta=(0.9,0.99), weight_decay=1e-5',
        'batch_ids':ids, 'batch_size':len(ids), 'conditioning':'P3 sampled from fixed checkpoint; same call for native and Eq.51 terms',
        'objective':'one-step all-mask Eq.51 component residual, uniform measurement reduction; no inverse-variance t weighting in this diagnostic',
        'native_loss':float(native.detach().cpu()), 'eq51_loss_at_unit_coefficient':float(physics.detach().cpu()),
        'native_gradient_norm':native_norm, 'eq51_gradient_norm':phys_norm,
        'unweighted_gradient_ratio':phys_norm/max(native_norm,1e-12),
        'bounded_aux_coefficient':alpha, 'weighted_gradient_ratio':weighted_ratio,
        'adamw_native_delta_norm':float(d0.norm().cpu()),
        'adamw_combined_delta_norm':float(d1.norm().cpu()),
        'incremental_auxiliary_delta_norm':float(incremental.norm().cpu()),
        'incremental_to_native_update_ratio':float(incremental.norm().cpu()/max(d0.norm().cpu(),1e-12)),
        'incremental_cosine_with_native_gradient':float(torch.nn.functional.cosine_similarity(incremental,gn,dim=0).cpu()),
        'native_delta_vs_combined_cosine':float(torch.nn.functional.cosine_similarity(d0,d1,dim=0).cpu()),
        'physics_cosine_with_native_gradient':float(torch.nn.functional.cosine_similarity(gp,gn,dim=0).cpu()),
        'same_draw_source_response':source_response,
        'optimizer_state_entries':len(opt.state), 'trainable_parameter_count':len(names),
        'trainable_names':names, 'restoration_verified':True,
        'rng_restored':True,
        'interpretation_limit':'Single exact-next training batch and one reversible update. Source-batch response only; no held-out or generation inference.'
    }
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    (OUT/'REPORT.md').write_text(f'''# Reversible P0 AdamW probe\n\nThis bounded probe resumed the P0 step-5000 training stream for its next 16-example batch, then compared native-only and native-plus-Eq.51 gradients through the original frozen AE. Both AdamW transitions began from identical saved P0 parameters and moments. Parameters, optimizer state, and RNG were restored after the comparison. No checkpoint was written.\n\n- Device: {report['device']}\n- P0 update: {report['p0_step']}\n- Native gradient norm: {native_norm:.6g}\n- Unweighted Eq.51 gradient norm: {phys_norm:.6g} ({report['unweighted_gradient_ratio']:.3g}x native)\n- Auxiliary coefficient for 5% gradient budget: {alpha:.6g}\n- Realized weighted gradient ratio: {weighted_ratio:.3%}\n- Native AdamW update norm: {report['adamw_native_delta_norm']:.6g}\n- Combined AdamW update norm: {report['adamw_combined_delta_norm']:.6g}\n- Incremental auxiliary AdamW displacement: {report['incremental_auxiliary_delta_norm']:.6g} ({report['incremental_to_native_update_ratio']:.3%} of native update)\n- Gradient cosine, Eq.51 vs native: {report['physics_cosine_with_native_gradient']:.4f}\n- Native vs combined AdamW update cosine: {report['native_delta_vs_combined_cosine']:.6f}\n\nThe 5% cap is an analysis normalization, not a trained likelihood coefficient. The result is limited to one source batch and does not establish held-out or generated-motion benefit.\n''')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
