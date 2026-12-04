"""All-50-timestep preflight for the live P3-conditioned Scheme 2 generator."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import PhysMARD, physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from utils.motion_process import recover_from_ric


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def flatten(grads):
    return torch.cat([g.detach().reshape(-1).float() for g in grads if g is not None])


def norm(grads):
    return math.sqrt(sum(float(g.detach().double().square().sum()) for g in grads if g is not None))


def cosine(a, b):
    return float(torch.dot(a, b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)).clamp_min(1e-30))


def groups(model):
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    partitions = {
        'diffmlps': lambda n: n.startswith('DiffMLPs.'),
        'geometry_attention_output': lambda n: '.geometry_cross_attn.output.' in n,
        'contact_attention_output': lambda n: '.contact_cross_attn.output.' in n,
        'geometry_attention_upstream': lambda n: '.geometry_cross_attn.' in n and '.output.' not in n,
        'contact_attention_upstream': lambda n: '.contact_cross_attn.' in n and '.output.' not in n,
        'contact_condition_encoder': lambda n: n.startswith('contact_adapter.'),
        'inherited_transformer': lambda n: not n.startswith(('DiffMLPs.', 'contact_adapter.')) and
                                              '.geometry_cross_attn.' not in n and '.contact_cross_attn.' not in n,
    }
    return named, {k: [i for i, (n, _) in enumerate(named) if predicate(n)] for k, predicate in partitions.items()}


def group_norms(grads, group_ids):
    return {name: norm([grads[i] for i in ids]) for name, ids in group_ids.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--output', required=True)
    ap.add_argument('--panel', default='private/experiments/recovery_closeout_20261203/dev_panel_256.json')
    ap.add_argument('--references', default='/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
    ap.add_argument('--posterior-checkpoint', default='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
    ap.add_argument('--posterior-config', default='configs/physmard_p3_scheme2_adaptation.json')
    ap.add_argument('--initializer', default='/disk4/jaehoon/MARDM/analysis/xstart_pilot/runs/xstart_ext2/init_z0_48k_ema.tar')
    ap.add_argument('--decoder-checkpoint', default='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; refusing CPU fallback')
    torch.cuda.set_device(device)
    random.seed(20261204); np.random.seed(20261204); torch.manual_seed(20261204); torch.cuda.manual_seed_all(20261204)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    panel = json.loads(Path(args.panel).read_text())
    source_manifest = json.loads(Path('/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd/manifest.json').read_text())
    posterior_validation = set(source_manifest['validation_ids'])
    selected = []
    for category in ('walking', 'running', 'jumping', 'dancing'):
        selected.append(next(r for r in panel['items'] if r['category'] == category and r['motion_id'] in posterior_validation))
    panel_indices = [r['panel_index'] for r in selected]
    refs_archive = np.load(args.references)
    refs = refs_archive['normalized_motions'][panel_indices].astype(np.float32)
    frame_lengths = torch.tensor([r['frames'] for r in selected], dtype=torch.long, device=device)
    eval_mean = torch.as_tensor(np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy'), device=device, dtype=torch.float32)
    eval_std = torch.as_tensor(np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy'), device=device, dtype=torch.float32)
    train_mean = torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy'), device=device, dtype=torch.float32)
    train_std = torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy'), device=device, dtype=torch.float32)
    reference_eval = torch.as_tensor(refs, device=device)
    reference_physical = reference_eval * eval_std[None, None] + eval_mean[None, None]
    motion = (reference_physical - train_mean[None, None]) / train_std[None, None]
    captions = [r['caption'] for r in selected]
    latent_lengths = frame_lengths // 4
    panel_payload = {'name': 'HumanML3D_validation_fixed_256_P3_preflight_v1',
                     'source_panel_sha256': sha256(args.panel),
                     'reference_array_sha256': sha256(args.references),
                     'posterior_validation_intersection': True,
                     'items': [{'panel_index': r['panel_index'], 'motion_id': r['motion_id'],
                                'caption': r['caption'], 'frames': r['frames'], 'category': r['category']}
                               for r in selected]}
    (output / 'fixed_panel.json').write_text(json.dumps(panel_payload, indent=2) + '\n')

    ae = AE_models['AE_Model'](input_width=67)
    decoder_state = torch.load(args.decoder_checkpoint, map_location='cpu', weights_only=False)['ae']
    ae.load_state_dict(decoder_state, strict=True)
    ae.to(device).eval().requires_grad_(False)
    model = physmard_manuscript(
        ae_dim=ae.output_emb_width, cond_mode='text', prediction='xstart', use_kl=False,
        contact_conditioning=True, physics_weighting='inverse_variance', physics_mask='full',
        physics_ddim_steps=0, c_pidm=1.0, use_penetration=False,
    )
    init = torch.load(args.initializer, map_location='cpu', weights_only=False)
    if init.get('prediction') != 'xstart':
        raise RuntimeError(f"Expected xstart initializer, got {init.get('prediction')}")
    init_state = init.get('ema_mardm', init.get('mardm'))
    missing, unexpected = model.load_state_dict(init_state, strict=False)
    if unexpected or any(not k.startswith(('clip_model.', 'contact_adapter.')) and
                         '.geometry_cross_attn.' not in k and '.contact_cross_attn.' not in k
                         for k in missing):
        raise RuntimeError(f'initializer mismatch: missing={missing}, unexpected={unexpected}')
    model.to(device)
    conditioner = P3PosteriorConditioner(args.posterior_checkpoint, args.posterior_config, device)

    with torch.no_grad():
        encoded = ae.encode(motion)
        z0 = encoded.transpose(1, 2).contiguous()
        text_embedding = model.encode_text(captions)
        geometry, states = conditioner.sample(motion, frame_lengths, text_embedding, train_mean, train_std)
    if states.shape != (len(selected), 2, z0.shape[1] * 4):
        raise RuntimeError('P3 state path and generator frame layouts disagree')
    if not torch.isfinite(geometry).all() or not torch.isin(states, torch.arange(7, device=device)).all():
        raise RuntimeError('nonfinite geometry or invalid state IDs in P3 sample')

    # Zero-output equivalence: the augmented stack must exactly match its own
    # inherited path before the two new attention output projections move.
    model.eval()
    padding = torch.arange(z0.shape[1], device=device)[None] >= latent_lengths[:, None]
    contact = model.contact_tokens(geometry, states, padding)
    x = torch.randn(len(selected), z0.shape[1], z0.shape[2], device=device)
    with torch.no_grad():
        cond = model.encode_text(captions)
        base = model.forward(x, cond, padding, contact=None)
        conditioned = model.forward(x, cond, padding, contact=contact)
    init_equivalence_max_abs = float((base - conditioned).abs().max().cpu())
    if not torch.equal(base, conditioned):
        raise RuntimeError(f'zero-output contact attention changed initialization, max abs={init_equivalence_max_abs}')
    zero_output = all(torch.count_nonzero(block.geometry_cross_attn.output.weight) == 0 and
                      torch.count_nonzero(block.geometry_cross_attn.output.bias) == 0 and
                      torch.count_nonzero(block.contact_cross_attn.output.weight) == 0 and
                      torch.count_nonzero(block.contact_cross_attn.output.bias) == 0
                      for block in model.MARTransformer)
    if not zero_output:
        raise RuntimeError('new cross-attention output projections are not zero initialized')
    model.train()

    # Exercise the actual live training method once: native MARDM and the
    # independent full-mask Eq. (111) branch share the same sampled P3 pair.
    torch.manual_seed(20261205); torch.cuda.manual_seed_all(20261205)
    model.c_pidm = 1.0
    smoke_total, smoke_metrics, data_loss, smoke_physics = model.forward_loss(
        encoded, captions, latent_lengths, decoder=ae.decode, mean=train_mean, std=train_std,
        geometry=geometry, contact_states=states, contact_calibration=conditioner.calibration,
        return_terms=True,
    )
    if not torch.isfinite(smoke_total) or not torch.isfinite(data_loss) or not torch.isfinite(smoke_physics):
        raise FloatingPointError('integrated P3-conditioned forward pass is nonfinite')
    named, group_ids = groups(model)
    params = [p for _, p in named]
    native_grads = torch.autograd.grad(data_loss, params, retain_graph=True, allow_unused=True)
    native_flat = flatten(native_grads)
    native_norm = norm(native_grads)
    native_group_norms = group_norms(native_grads, group_ids)
    smoke_physics_grads = torch.autograd.grad(smoke_physics, params, allow_unused=True)
    smoke_physics_norm = norm(smoke_physics_grads)
    if not np.isfinite(smoke_physics_norm) or smoke_physics_norm <= 0:
        raise FloatingPointError('actual Eq. (111) branch has zero or nonfinite generator gradient')

    diffusion = model.DiffMLPs.train_diffusion
    variance = torch.as_tensor(diffusion.posterior_variance, device=device, dtype=torch.float64)
    per_timestep = []
    max_joint_length = 0.0
    min_joint_length = float('inf')
    min_horizontal_fraction = float('inf')
    max_air_side_grad = 0.0
    for t in range(50):
        model.zero_grad(set_to_none=True)
        ae.zero_grad(set_to_none=True)
        physics_t = torch.full((len(selected),), t, device=device, dtype=torch.long)
        indices, noisy, token_t, token_cond = model.full_mask_probe(
            z0, captions, latent_lengths, physics_t, geometry, states,
        )
        physics_tokens = model.DiffMLPs.ddim_x0(noisy, token_t, token_cond, reduced_steps=0)
        clean = z0
        predicted = clean.reshape(-1, clean.shape[-1]).index_copy(0, indices, physics_tokens).reshape_as(clean)
        decoded = PhysMARD.decoder_time_major(ae.decode(predicted.permute(0, 2, 1)))
        joints = recover_from_ric(decoded * train_std[None, None] + train_mean[None, None], 22)
        valid = torch.arange(joints.shape[1], device=device)[None] < frame_lengths[:, None]
        ankle = torch.stack((joints[:, :, 7], joints[:, :, 8]), 2)
        toe = torch.stack((joints[:, :, 10], joints[:, :, 11]), 2)
        foot_vector = toe - ankle
        foot_length = torch.linalg.vector_norm(foot_vector, dim=-1)
        horizontal_fraction = torch.linalg.vector_norm(foot_vector[..., (0, 2)], dim=-1) / foot_length.clamp_min(1e-12)
        observed_length = foot_length[valid[:, :, None].expand_as(foot_length)]
        observed_horizontal = horizontal_fraction[valid[:, :, None].expand_as(horizontal_fraction)]
        min_joint_length = min(min_joint_length, float(observed_length.min().detach().cpu()))
        max_joint_length = max(max_joint_length, float(observed_length.max().detach().cpu()))
        min_horizontal_fraction = min(min_horizontal_fraction, float(observed_horizontal.min().detach().cpu()))
        if not torch.isfinite(joints).all():
            raise FloatingPointError(f'nonfinite recovered generated joints at t={t}')

        raw_terms = PhysMARD.contact_sticking_residual(
            joints, geometry.reshape(len(selected), 2, 6), states, frame_lengths,
            contact_calibration=conditioner.calibration, return_terms=True,
        )
        sigma = variance[max(t, 1)]
        weighted = {name: value.double() / (2.0 * sigma)
                    for name, value in raw_terms.items()}
        component_grads = {}
        component_vectors = {}
        component_groups = {}
        decoder_input_grads = {}
        for ix, (name, values) in enumerate(weighted.items()):
            scalar = values.mean().float()
            got = torch.autograd.grad(scalar, params + [predicted],
                                      retain_graph=True, allow_unused=True)
            grads, zgrad = got[:-1], got[-1]
            component_grads[name] = norm(grads)
            component_vectors[name] = flatten(grads)
            component_groups[name] = group_norms(grads, group_ids)
            decoder_input_grads[name] = float(zgrad.norm().detach().cpu()) if zgrad is not None else 0.0
        total_weighted = sum(weighted.values()).mean().float()
        total_got = torch.autograd.grad(total_weighted, params + [predicted], allow_unused=True)
        total_grads, total_zgrad = total_got[:-1], total_got[-1]
        total_vector = flatten(total_grads)
        ratio = norm(total_grads) / max(native_norm, 1e-30)
        per_timestep.append({
            'zero_based_t': t, 'paper_k': t + 1, 'Sigma_k': float(sigma.cpu()),
            'raw_standardized_residual_sums': {k: float(v.mean().detach().cpu()) for k, v in raw_terms.items()},
            'variance_weighted_component_grad_norms_c1': component_grads,
            'variance_weighted_component_grad_by_group': component_groups,
            'component_cosine_with_native': {k: cosine(v, native_flat) for k, v in component_vectors.items()},
            'total_weighted_physics_gradient_norm_c1': norm(total_grads),
            'total_weighted_physics_gradient_by_group': group_norms(total_grads, group_ids),
            'total_physics_cosine_with_native': cosine(total_vector, native_flat),
            'physics_to_native_gradient_ratio_c1': ratio,
            'decoder_input_gradient_norm_by_component': decoder_input_grads,
            'decoder_input_gradient_norm_total': float(total_zgrad.norm().detach().cpu()) if total_zgrad is not None else 0.0,
            'raw_per_example_total_residual': (sum(raw_terms.values())).detach().cpu().tolist(),
            'finite': bool(torch.isfinite(total_vector).all() and total_zgrad is not None and
                           torch.isfinite(total_zgrad).all()),
        })
        if not per_timestep[-1]['finite']:
            raise FloatingPointError(f'nonfinite P3 physics gradient at t={t}')

    ratios = np.asarray([r['physics_to_native_gradient_ratio_c1'] for r in per_timestep])
    if not np.isfinite(ratios).all() or ratios.max() <= 0:
        raise FloatingPointError('no finite positive gradient ratio for coefficient calibration')
    coefficient = 0.05 / float(ratios.max())
    for row in per_timestep:
        row['calibrated_gradient_ratio'] = coefficient * row['physics_to_native_gradient_ratio_c1']
    frozen_p3_grads = sum(p.grad is not None for p in conditioner.posterior.parameters())
    frozen_ae_grads = sum(p.grad is not None for p in ae.parameters())
    report = {
        'status': 'complete', 'validation_only': True, 'test_partition_accessed': False,
        'optimizer_updates': 0, 'device': torch.cuda.get_device_name(device),
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'initializer': args.initializer, 'initializer_sha256': sha256(args.initializer),
        'initializer_prediction': init.get('prediction'), 'decoder_checkpoint': args.decoder_checkpoint,
        'decoder_sha256': sha256(args.decoder_checkpoint), 'decoder_parameters_frozen': True,
        'posterior_checkpoint': args.posterior_checkpoint,
        'posterior_sha256': conditioner.checkpoint_sha256,
        'posterior_identity': conditioner.config['posterior_identity'],
        'calibration_identity': conditioner.calibration_identity,
        'calibration': conditioner.calibration,
        'fixed_panel': panel_payload, 'geometry_sha256': hashlib.sha256(Path('models/foot_contact/source/support_geometry.json').read_bytes()).hexdigest(),
        'geometry_contact_same_for_native_and_auxiliary': True,
        'native_auxiliary_random_draws_independent': True,
        'full_mask_context': 'valid-token mask latent; padding zero; auxiliary noise/timestep independent of native objective',
        'zero_initialized_conditioning_output_projections': zero_output,
        'initialization_equivalence_max_abs': init_equivalence_max_abs,
        'native_loss': float(data_loss.detach().cpu()),
        'native_gradient_norm': native_norm, 'native_gradient_norm_by_group': native_group_norms,
        'actual_forward_loss_smoke': {'total_loss_c1': float(smoke_total.detach().cpu()),
                                      'physics_loss_c1': float(smoke_physics.detach().cpu()),
                                      'physics_gradient_norm_c1': smoke_physics_norm,
                                      'physics_metrics': {k: float(v.detach().cpu()) for k, v in smoke_metrics.items()
                                                          if torch.is_tensor(v) and v.numel() == 1}},
        'recommended_c_pidm': coefficient,
        'calibration_rule': 'c = 0.05 / max_t ||grad_theta[R/(2 Sigma_k)]|| / ||grad_theta[L_native]||; all 50 timesteps included',
        'coefficient_calibrated_max_ratio': float((coefficient * ratios).max()),
        'coefficient_calibrated_median_ratio': float(np.median(coefficient * ratios)),
        'generated_foot_local_frame': {'min_ankle_to_toe_length_m': min_joint_length,
                                       'max_ankle_to_toe_length_m': max_joint_length,
                                       'min_horizontal_fraction': min_horizontal_fraction},
        'frozen_posterior_parameters_with_grads': frozen_p3_grads,
        'frozen_decoder_parameters_with_grads': frozen_ae_grads,
        'per_timestep': per_timestep,
        'limitations': 'Local gradient balance on four paired validation motions; not a training stability guarantee or training-seed replication.'
    }
    (output / 'preflight.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'per_timestep'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
