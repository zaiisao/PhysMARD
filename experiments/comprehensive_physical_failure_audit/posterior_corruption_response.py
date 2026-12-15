#!/usr/bin/env python3
"""Paired P3 posterior response to rigid, anatomy-preserving motion corruption.

Uses validation clips only. No training or optimizer step. The perturbations are
applied to root translation, root heading, or root height so segment lengths are
preserved by construction. Geometry and contact marginals are inferred anew for
each corrupted observation. Common random numbers are used for geometry draws.
"""
from __future__ import annotations

import argparse
import hashlib
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import clip
from torch.utils.data._utils.collate import default_collate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.manuscript_posterior import exact_edge_marginals
from models.foot_contact.source.geometry import FOOT_JOINTS
from models.foot_contact.source.model import support_point_positions
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric, recover_root_rot_pos, qrot


DATA = Path('/disk4/jaehoon/HumanML3D')
AE_CKPT = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
P3_CKPT = Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
P3_CONFIG = ROOT / 'configs/physmard_p3_scheme2_adaptation.json'
SEED = 20261215
DRAW_COUNT = 2
FPS = 20.0
CONDITIONS = ('gt', 'root_drift_006mps', 'root_drift_015mps',
              'root_jitter_5mm_3hz', 'heading_drift_020rad', 'root_raise_30mm')


def write_csv(path: Path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def apply_root_perturbation(x, mean, std, condition, n):
    """Modify RIC root channels to realize a specified world-space rigid motion."""
    out = x.clone()
    physical = x * std[None, None] + mean[None, None]
    if condition == 'gt':
        return out
    t = torch.arange(n, device=x.device, dtype=x.dtype) / FPS
    if condition.startswith('root_drift'):
        speed = 0.06 if '006' in condition else 0.15
        desired = torch.zeros(n, 3, device=x.device, dtype=x.dtype)
        desired[:, 0] = speed * t
    elif condition == 'root_jitter_5mm_3hz':
        desired = torch.zeros(n, 3, device=x.device, dtype=x.dtype)
        desired[:, 0] = 0.005 * torch.sin(2 * torch.pi * 3.0 * t)
    elif condition == 'heading_drift_020rad':
        physical[0, :n, 0] += 0.20 / max(n - 1, 1)
        out[0, :n] = (physical[0, :n] - mean) / std
        out[0, n:] = x[0, n:]
        return out
    elif condition == 'root_raise_30mm':
        physical[0, :n, 3] += 0.03
        # HumanML3D RIC stores non-root joint Y coordinates separately from
        # root height. Translate both so recovered joints undergo a true rigid
        # vertical shift rather than moving only the root joint.
        physical[0, :n, 5:67:3] += 0.03
        out[0, :n] = (physical[0, :n] - mean) / std
        out[0, n:] = x[0, n:]
        return out
    else:
        raise ValueError(condition)

    # recover_root_rot_pos rotates each local RIC root displacement by q^{-1}.
    # Apply the inverse rotation to the desired world displacement increments.
    q, _ = recover_root_rot_pos(physical[:, :n])
    dp = torch.zeros_like(desired)
    dp[1:] = desired[1:] - desired[:-1]
    local = qrot(q[0, 1:n], dp[1:n])
    physical[0, :n - 1, 1] += local[:, 0]
    physical[0, :n - 1, 2] += local[:, 2]
    out[0, :n] = (physical[0, :n] - mean) / std
    out[0, n:] = x[0, n:]
    return out


def categorized_marginals(gamma, xi):
    # States 1/3/5 stick, 2/4/6 slide, 0 airborne.
    node_stick = gamma[..., 1] + gamma[..., 3] + gamma[..., 5]
    node_slide = gamma[..., 2] + gamma[..., 4] + gamma[..., 6]
    node_air = gamma[..., 0]
    stick_edge = xi[..., 1, 1] + xi[..., 3, 3] + xi[..., 5, 5]
    slide_edge = xi[..., 1, 2] + xi[..., 2, 1] + xi[..., 3, 4] + xi[..., 4, 3] + xi[..., 5, 6] + xi[..., 6, 5]
    return node_stick, node_slide, node_air, stick_edge, slide_edge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--motions', type=int, default=32)
    ap.add_argument('--output', default='experiments/comprehensive_physical_failure_audit/results/posterior_corruption')
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError(f'CUDA unavailable for requested device {device}; refusing CPU fallback')
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    out = (ROOT / args.output).resolve(); out.mkdir(parents=True, exist_ok=True)

    mean_np = np.load(DATA / 'Mean.npy').astype(np.float32)
    std_np = np.load(DATA / 'Std.npy').astype(np.float32)
    mean = torch.as_tensor(mean_np, device=device)
    std = torch.as_tensor(std_np, device=device)
    ds = Text2MotionDataset(mean_np, std_np, str(DATA / 'val.txt'), 't2m',
                            str(DATA / 'new_joint_vecs'), str(DATA / 'texts'), 4, 196, 20,
                            evaluation=False)
    # One source motion per underlying HumanML3D ID; caption-segment keys are
    # retained exactly in the manifest and CSV.
    by_source = {}
    for i, key in enumerate(ds.name_list):
        base = key[2:] if len(key) > 2 and key[1] == '_' else key
        by_source.setdefault(base, i)
    pool = list(by_source.items())
    selected = random.Random(SEED).sample(pool, min(args.motions, len(pool)))

    clip_model, _ = clip.load('ViT-B/32', device='cpu', jit=False)
    clip_model.to(device).eval().requires_grad_(False)
    ae_saved = torch.load(AE_CKPT, map_location='cpu', weights_only=False)
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(ae_saved['ae'], strict=True)
    ae.to(device).eval().requires_grad_(False)
    conditioner = P3PosteriorConditioner(P3_CKPT, P3_CONFIG, device)
    posterior = conditioner.posterior

    foot_ids = ((7, 10), (8, 11))
    metric_rows, posterior_rows = [], []
    panel_manifest = []

    for panel_i, (base_id, ds_idx) in enumerate(selected):
        random.seed(SEED + panel_i)
        caption, motion_np, length = ds[ds_idx]
        n = int(length) // 4 * 4
        if n < 40:
            continue
        x_gt = torch.as_tensor(motion_np[None], device=device, dtype=torch.float32)
        x_gt[:, n:] = 0
        with torch.no_grad():
            tokens = clip.tokenize([caption], truncate=True).to(device)
            text = clip_model.encode_text(tokens).float()
            z = ae.encode(x_gt)
            decoded = ae.decode(z)
            if decoded.shape[1] == 67:
                decoded = decoded.transpose(1, 2)
            elif decoded.shape[-1] != 67:
                raise ValueError(f'Unexpected frozen AE output shape {tuple(decoded.shape)}')
            decoded = decoded.float()
            x_ae = decoded.clone(); x_ae[:, n:] = 0

        panel_manifest.append({'panel_index': panel_i, 'dataset_key': ds.name_list[ds_idx],
                               'source_id': base_id, 'caption': caption, 'length': n,
                               'dataset_index': ds_idx})
        routes = [('gt', x_gt)] + [('ae', x_ae)]

        for route, x_base in routes:
            for condition in CONDITIONS:
                x = apply_root_perturbation(x_base, mean, std, condition, n)
                with torch.no_grad():
                    physical = x * std[None, None] + mean[None, None]
                    joints = recover_from_ric(physical, 22)
                    # Clamp padded world joints to the last valid frame.
                    joints[:, n:] = joints[:, n - 1:n]
                    if condition == 'root_raise_30mm':
                        base_physical = x_base * std[None, None] + mean[None, None]
                        base_joints = recover_from_ric(base_physical, 22)
                        shift = joints[0, :n, 7, 1] - base_joints[0, :n, 7, 1]
                        if not torch.allclose(shift, torch.full_like(shift, 0.03), atol=2e-5, rtol=0):
                            raise AssertionError('root_raise_30mm failed to translate the recovered ankle by 30 mm')
                    ankle = torch.stack((joints[:, :, 7], joints[:, :, 8]), 1).reshape(2, 196, 3)
                    toe = torch.stack((joints[:, :, 10], joints[:, :, 11]), 1).reshape(2, 196, 3)
                    lengths = torch.full((2,), n, device=device, dtype=torch.long)
                    sides = torch.tensor([0, 1], device=device)
                    repeated_text = text.expand(2, -1)
                    q_mu, q_chol = posterior.geometry_encoder(ankle, toe, lengths, sides)
                    # Common random numbers across all conditions for each source.
                    draw_results = []
                    for draw in range(DRAW_COUNT):
                        generator = torch.Generator(device=device).manual_seed(SEED + panel_i * 100 + draw)
                        eps = torch.randn(q_mu.shape, device=device, dtype=q_mu.dtype, generator=generator)
                        geometry = q_mu + torch.matmul(q_chol, eps.unsqueeze(-1)).squeeze(-1)
                        frame_ll, edge_ll = posterior.compatibility(ankle, toe, geometry, lengths)
                        init, edge = posterior.contact_prior(repeated_text, geometry, sides, 196)
                        gamma, xi = exact_edge_marginals(init, frame_ll, edge + edge_ll, lengths)
                        node_stick, node_slide, node_air, edge_stick, edge_slide = categorized_marginals(gamma, xi)
                        valid_node = torch.arange(196, device=device)[None] < n
                        valid_edge = torch.arange(195, device=device)[None] + 1 < n
                        node_denom = valid_node.sum().clamp_min(1)
                        edge_denom = valid_edge.sum().clamp_min(1)
                        entropy = -(gamma.clamp_min(1e-12) * gamma.clamp_min(1e-12).log()).sum(-1)
                        points = support_point_positions(ankle, toe, geometry)
                        # Destination-state support used by the P3 transition measurement.
                        point_speed = torch.zeros(2, 195, 7, device=device)
                        p_vel = (points[:, 1:] - points[:, :-1])[..., [0, 2]] * FPS
                        p_speed = torch.linalg.vector_norm(p_vel, dim=-1)
                        for state in range(7):
                            support_id = 2 if state >= 5 else 1
                            point_speed[:, :, state] = p_speed[:, :, support_id]
                        states = torch.arange(7, device=device)
                        self_stick = xi[..., 1, 1] + xi[..., 3, 3] + xi[..., 5, 5]
                        dest_stick_speed = (xi[..., 1, 1] * point_speed[..., 1] +
                                            xi[..., 3, 3] * point_speed[..., 3] +
                                            xi[..., 5, 5] * point_speed[..., 5])
                        post_stick_speed = dest_stick_speed.sum(1) / self_stick.sum(1).clamp_min(1e-8)

                        geom_trace = q_chol.square().sum((-2, -1))
                        side_values = []
                        for side in range(2):
                            side_values.append({
                                'p_state_stick': float((node_stick[side, :n].mean()).cpu()),
                                'p_state_slide': float((node_slide[side, :n].mean()).cpu()),
                                'p_state_air': float((node_air[side, :n].mean()).cpu()),
                                'p_transition_stick': float((edge_stick[side, :n-1].mean()).cpu()),
                                'p_transition_slide': float((edge_slide[side, :n-1].mean()).cpu()),
                                'state_entropy': float((entropy[side, :n].mean()).cpu()),
                                'stick_speed_posterior_weighted': float(post_stick_speed[side].cpu()),
                                'geometry_trace_cov': float(geom_trace[side].cpu()),
                            })
                        draw_results.append((geometry.detach(), gamma.detach(), xi.detach(), side_values))

                    if condition == 'gt':
                        reference_draws = draw_results
                        ref_q_mu = q_mu.detach().clone()
                    # Re-score the observation under baseline geometry and state
                    # marginals. This separates state reassignment from increased
                    # support-point velocity under the original inferred contacts.
                    for draw, (geometry, gamma, xi, side_values) in enumerate(draw_results):
                        ref_g, _, ref_xi_draw, _ = reference_draws[draw]
                        ref_points = support_point_positions(ankle, toe, ref_g)
                        ref_v = (ref_points[:, 1:] - ref_points[:, :-1])[..., [0, 2]] * FPS
                        ref_speed = torch.linalg.vector_norm(ref_v, dim=-1)
                        ref_stick_weight = (ref_xi_draw[..., 1, 1] + ref_xi_draw[..., 3, 3] + ref_xi_draw[..., 5, 5])
                        fixed_speed = (ref_xi_draw[..., 1, 1] * ref_speed[..., 1] +
                                       ref_xi_draw[..., 3, 3] * ref_speed[..., 1] +
                                       ref_xi_draw[..., 5, 5] * ref_speed[..., 2]).sum(1) / ref_stick_weight.sum(1).clamp_min(1e-8)
                        for side in range(2):
                            posterior_rows.append({
                                'panel_index': panel_i, 'source_id': base_id,
                                'dataset_key': ds.name_list[ds_idx], 'route': route,
                                'condition': condition, 'draw': draw,
                                'side': 'left' if side == 0 else 'right',
                                **side_values[side],
                                'geometry_mean_shift_l2': float(torch.linalg.vector_norm(q_mu[side] - ref_q_mu[side]).cpu()),
                                'fixed_gt_stick_weighted_speed': float(fixed_speed[side].cpu()),
                            })

                    # Rigid-body corruption audit: root/ankle length geometry and root travel.
                    root = joints[0, :n, 0][:, [0, 2]]
                    root_travel = torch.linalg.vector_norm(root[1:] - root[:-1], dim=-1).sum()
                    knee_ankle = torch.linalg.vector_norm(joints[0, :n, [4, 5]] - joints[0, :n, [7, 8]], dim=-1).mean()
                    for side in range(2):
                        metric_rows.append({
                            'panel_index': panel_i, 'source_id': base_id,
                            'dataset_key': ds.name_list[ds_idx], 'route': route,
                            'condition': condition, 'side': 'left' if side == 0 else 'right',
                            'root_travel_m': float(root_travel.cpu()),
                            'mean_knee_ankle_length_m': float(knee_ankle.cpu()),
                            'valid_frames': n,
                        })
        print(f'{panel_i + 1}/{len(selected)} {base_id}: {n} frames', flush=True)

    # Keep a clear schema by writing heterogeneous posterior diagnostics as JSONL.
    write_csv(out / 'motion_geometry_metrics.csv', metric_rows)
    with (out / 'posterior_response.jsonl').open('w') as f:
        for row in posterior_rows:
            f.write(json.dumps(row, allow_nan=True) + '\n')
    manifest = {
        'status': 'complete', 'seed': SEED, 'posterior_geometry_draws': DRAW_COUNT,
        'n_sources': len(panel_manifest), 'conditions': CONDITIONS,
        'base_routes': ['gt', 'ae'], 'fps': FPS,
        'validation_split': str(DATA / 'val.txt'), 'test_partition_accessed': False,
        'posterior_checkpoint': str(P3_CKPT), 'posterior_config': str(P3_CONFIG),
        'posterior_checkpoint_sha256': conditioner.checkpoint_sha256,
        'ae_checkpoint': str(AE_CKPT),
        'ae_checkpoint_sha256': hashlib.sha256(AE_CKPT.read_bytes()).hexdigest(),
        'normalization_mean_sha256': hashlib.sha256((DATA/'Mean.npy').read_bytes()).hexdigest(),
        'normalization_std_sha256': hashlib.sha256((DATA/'Std.npy').read_bytes()).hexdigest(),
        'code_commit_at_run': __import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'corruption_semantics': {
            'root drift': 'world-X root translation ramp, 0.06 or 0.15 m/s; preserves all bone lengths',
            'root jitter': '5 mm world-X sinusoidal root translation at 3 Hz; preserves all bone lengths',
            'heading drift': '0.20 rad linear yaw drift over the sequence; preserves bone lengths',
            'root raise': '30 mm rigid vertical shift applied to root-height and all non-root RIC joint-Y channels; preserves bone lengths',
        },
        'limitations': [
            'Rigid root perturbations alter both feet and all joints together. This is an observation-robustness probe, not a unilateral foot-slip intervention.',
            'Posterior source ancestry includes the saved omega_weak=10 fit with the historical path_log_prob batch-indexing defect; see POSTERIOR_PROVENANCE_AUDIT.md.',
            'P3 is a provisional adapted posterior, not the historical B6 teacher or an exact Eq. 86 posterior.',
        ],
        'panel': panel_manifest,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'status': 'complete', 'output': str(out), 'n_sources': len(panel_manifest)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
