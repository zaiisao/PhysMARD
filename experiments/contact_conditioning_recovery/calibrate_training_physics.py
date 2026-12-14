#!/usr/bin/env python3
"""Small training-split Eq. (111) gradient calibration for the contact-trained student."""
import argparse, json, math, random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import PhysMARD, physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from utils.datasets import Text2MotionDataset


def is_contact(name):
    return ((name.startswith('contact_adapter.') and
             not name.startswith(('contact_adapter.geometry_side.',
                                  'contact_adapter.geometry_projection.'))) or
            '.contact_cross_attn.' in name)


def is_head(name):
    return name in {
        'DiffMLPs.net.cond_embed.weight', 'DiffMLPs.net.cond_embed.bias',
        'DiffMLPs.net.final_layer.adaLN_modulation.1.weight',
        'DiffMLPs.net.final_layer.adaLN_modulation.1.bias',
    }


def flatten(grads):
    return torch.cat([g.detach().float().reshape(-1) for g in grads if g is not None])


def norm(grads):
    return math.sqrt(sum(float(g.detach().double().square().sum())
                         for g in grads if g is not None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--batch-size', type=int, default=8)
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; refusing CPU fallback')
    seed = 2026121603
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.cuda.set_device(device)

    data_root = Path('/disk4/jaehoon/HumanML3D')
    mean_np = np.load(data_root / 'Mean.npy').astype(np.float32)
    std_np = np.load(data_root / 'Std.npy').astype(np.float32)
    mean = torch.as_tensor(mean_np, device=device)
    std = torch.as_tensor(std_np, device=device)
    dataset = Text2MotionDataset(
        mean_np, std_np, str(data_root / 'train.txt'), 't2m',
        str(data_root / 'new_joint_vecs'), str(data_root / 'texts'), 4, 196, 20,
        evaluation=False)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    source_indices = saved['order'][saved['cursor']:saved['cursor'] + args.batch_size]
    if len(source_indices) < args.batch_size:
        source_indices = saved['order'][:args.batch_size]
    captions, motion, lengths = default_collate([dataset[i] for i in source_indices])
    motion = motion.to(device=device, dtype=torch.float32)
    lengths = lengths.to(device=device, dtype=torch.long)
    token_lengths = lengths // 4

    ae_ckpt = torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',
                         map_location='cpu', weights_only=False)
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(ae_ckpt['ae'], strict=True)
    ae.to(device).eval().requires_grad_(False)
    posterior = P3PosteriorConditioner(
        '/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt',
        'configs/physmard_p3_scheme2_adaptation.json', device)
    model = physmard_manuscript(
        ae_dim=512, cond_mode='text', prediction='xstart', use_kl=False,
        contact_conditioning=True, contact_attention_mode='aligned_local',
        physics_weighting='inverse_variance', physics_mask='full',
        physics_ddim_steps=0, c_pidm=1., use_penetration=False).to(device)

    base = torch.load(
        '/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar',
        map_location='cpu', weights_only=False)
    state = {k: v.clone() for k, v in base['ema_mardm'].items()}
    for key, value in base['mardm'].items():
        if (key.startswith('contact_adapter.state_') or
                key.startswith('contact_adapter.ordered_state_') or
                '.contact_cross_attn.' in key):
            state[key] = value.clone()
    model.load_state_dict(state, strict=False)
    model.load_state_dict(saved['raw_contact'], strict=False)
    named = [(name, parameter) for name, parameter in model.named_parameters()
             if is_contact(name) or is_head(name)]
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(is_contact(name) or is_head(name))
    model.train()

    with torch.no_grad():
        latent = ae.encode(motion)
        text = model.encode_text(captions)
        geometry, states = posterior.sample(motion, lengths, text, mean, std)

    native = MARDM.forward_loss(
        model, latent, captions, token_lengths, geometry=geometry,
        contact_states=states, conditioning_demanding_probability=.25)
    parameters = [parameter for _, parameter in named]
    native_grads = torch.autograd.grad(native, parameters, allow_unused=True)
    native_norm = norm(native_grads)
    native_flat = flatten(native_grads)

    clean = latent.permute(0, 2, 1).contiguous()
    bins = [('low', 4), ('middle', 24), ('high', 44)]
    rows = []
    for label, timestep in bins:
        sequence_t = torch.full((len(captions),), timestep, device=device, dtype=torch.long)
        indices, noisy, token_t, token_cond = model.full_mask_probe(
            clean, captions, token_lengths, sequence_t, geometry, states)
        physics_tokens = model.DiffMLPs.ddim_x0(
            noisy, token_t, token_cond, reduced_steps=0)
        predicted = clean.reshape(-1, clean.shape[-1]).index_copy(
            0, indices, physics_tokens).reshape_as(clean)
        decoded = PhysMARD.decoder_time_major(ae.decode(predicted.permute(0, 2, 1)))
        physics, _ = model.physics_nll(
            decoded, None, token_lengths * 4, mean, std, sequence_t=sequence_t,
            geometry=geometry, contact_states=states,
            contact_calibration=posterior.calibration)
        physics_grads = torch.autograd.grad(physics, parameters, allow_unused=True)
        physics_norm = norm(physics_grads)
        physics_flat = flatten(physics_grads)
        rows.append({
            'bin': label, 'zero_based_t': timestep, 'paper_k': timestep + 1,
            'native_gradient_norm': native_norm,
            'physics_gradient_norm_c_pidm_1': physics_norm,
            'physics_to_native_ratio_c1': physics_norm / max(native_norm, 1e-30),
            'cosine_physics_native': float(
                torch.dot(physics_flat, native_flat) /
                (torch.linalg.vector_norm(physics_flat) *
                 torch.linalg.vector_norm(native_flat)).clamp_min(1e-30)),
            'physics_nll_c1': float(physics.detach().cpu()),
        })

    ratios = np.asarray([row['physics_to_native_ratio_c1'] for row in rows])
    coefficient = .075 / float(np.median(ratios))
    if coefficient * float(ratios.max()) > .20:
        coefficient = .20 / float(ratios.max())
    report = {
        'status': 'complete', 'split': 'HumanML3D train only',
        'source_indices': [int(i) for i in source_indices],
        'checkpoint': args.checkpoint, 'checkpoint_step': int(saved['step']),
        'device': torch.cuda.get_device_name(device), 'batch_size': len(source_indices),
        'trainable_parameters': [name for name, _ in named],
        'contact_calibration': posterior.calibration,
        'training_normalization_sha256': {
            'mean': 'b90becd7146f8e4fbc1ff31b5f42fef01de3242556886bb9a704a7ae922b006c',
            'std': '3a56040b9310af9fc575f6229c8b90be97013216d49ef6491fc3b481e6429704'},
        'noise_bins': rows,
        'coefficient_rule': 'target median weighted physics/native parameter-gradient ratio 7.5%; cap scaled maximum at 20%',
        'recommended_c_pidm': coefficient,
        'scaled_median_ratio': float(np.median(ratios * coefficient)),
        'scaled_max_ratio': float(np.max(ratios * coefficient)),
        'limitations': 'Three fixed noise levels and one training batch; conservative continuation calibration, not an optimum or stability guarantee.'}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
