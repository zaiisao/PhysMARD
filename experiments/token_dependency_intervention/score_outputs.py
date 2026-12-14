#!/usr/bin/env python3
"""Score decoded intervention outputs with independent geometry, B6, and CLIP."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from utils.motion_process import recover_from_ric
from models.foot_contact.inference import load_model as load_b6_model
from models.foot_contact.source.model import GEOMETRY_DIM, chain_marginals

DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
B6_CHECKPOINT = Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
EVAL_CHECKPOINT_ROOT = Path('/disk1/jaehoon/MARDM')
FPS = 20.0
GEOMETRY_SAMPLES = 16


def smooth5(q):
    if len(q) < 5:
        return q.copy()
    half = 2
    left = np.stack([q[0] - (half-i) * (q[1]-q[0]) for i in range(half)])
    right = np.stack([q[-1] + (i+1) * (q[-1]-q[-2]) for i in range(half)])
    p = np.concatenate([left, q, right], axis=0)
    cs = np.concatenate([np.zeros((1, q.shape[1])), np.cumsum(p, axis=0)], axis=0)
    return (cs[5:] - cs[:-5]) / 5.0


def batch_contact_probabilities(joints, b6, seed):
    """Vectorized B6 posterior marginals for [B,T,22,3] joint batches."""
    device = next(b6.parameters()).device
    b, frames = joints.shape[:2]
    tensor = torch.as_tensor(joints, dtype=torch.float32, device=device)
    ankles = tensor[:, :, [7, 8], :].permute(0, 2, 1, 3).reshape(b * 2, frames, 3)
    toes = tensor[:, :, [10, 11], :].permute(0, 2, 1, 3).reshape(b * 2, frames, 3)
    lengths = torch.full((b * 2,), frames, dtype=torch.long, device=device)
    side_index = torch.tensor([0, 1], device=device).repeat(b)
    posterior = b6.encode(ankles, toes, lengths)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn((GEOMETRY_SAMPLES, b * 2, GEOMETRY_DIM), generator=generator,
                        device=device, dtype=ankles.dtype)
    geometry, _ = b6.geometry_posterior.sample_and_kl(
        posterior, b6.geometry_mean[side_index], b6.geometry_cov[side_index], noise
    )
    ankle_rep = ankles.unsqueeze(0).expand(GEOMETRY_SAMPLES, -1, -1, -1).reshape(-1, frames, 3)
    toe_rep = toes.unsqueeze(0).expand(GEOMETRY_SAMPLES, -1, -1, -1).reshape(-1, frames, 3)
    length_rep = lengths.repeat(GEOMETRY_SAMPLES)
    init, state_edge = b6.state_prior_log_potentials(length_rep, frames)
    frame, emission_edge = b6.foot_contact_emission(
        ankle_rep, toe_rep, geometry.reshape(-1, GEOMETRY_DIM), length_rep
    )
    marginal, _ = chain_marginals(init, frame, state_edge + emission_edge, length_rep)
    return marginal.reshape(GEOMETRY_SAMPLES, b, 2, frames, -1).mean(0).cpu().numpy()


def _episode_drift(joints, state):
    supports = np.stack([joints[:, [7, 8]], joints[:, [10, 11]]], axis=2)  # [T,side,support,xyz]
    drifts = []
    for side in range(2):
        labels = state[side]
        support_ids = np.full(len(labels), -1, dtype=int)
        support_ids[np.isin(labels, [1, 3])] = 0
        support_ids[labels == 5] = 1
        start = 0
        while start < len(labels):
            sid = support_ids[start]
            end = start + 1
            while end < len(labels) and support_ids[end] == sid:
                end += 1
            if sid >= 0 and end - start >= 4:
                path = supports[start:end, side, sid, :][:, (0, 2)]
                drifts.append(float(np.linalg.norm(path[-1] - path[0])))
            start = end
    return float(np.mean(drifts)) if drifts else 0.0


def metrics_for_one(joints, probs):
    frames = len(joints)
    root = joints[:, 0]
    feet = joints[:, [7, 8, 10, 11]]
    root_v = np.diff(root[:, (0, 2)], axis=0) * FPS
    foot_v = np.diff(feet, axis=0) * FPS
    near = np.minimum(feet[:-1, :, 1], feet[1:, :, 1]) <= .05
    foot_speed = np.linalg.norm(foot_v[..., (0, 2)], axis=-1)
    q = feet[..., (0, 2)].reshape(frames, 8)
    hf = q - smooth5(q)
    grounded_frames = feet[..., 1] <= .05
    lag = np.linalg.norm(feet[4:, :, (0, 2)] - feet[:-4, :, (0, 2)], axis=-1)
    lag_near = grounded_frames[4:] & grounded_frames[:-4]
    episode_drift = []
    for sidefoot in range(4):
        active = grounded_frames[:, sidefoot]
        start = 0
        while start < frames:
            if not active[start]:
                start += 1; continue
            end = start + 1
            while end < frames and active[end]: end += 1
            if end-start >= 4:
                episode_drift.append(float(np.linalg.norm(feet[end-1, sidefoot, (0,2)] - feet[start, sidefoot, (0,2)])))
            start = end

    # B6 state order: air, stick/slide pad variants, stick/slide tip.
    stick_pad = probs[:, :, 1] + probs[:, :, 3]
    slide_pad = probs[:, :, 2] + probs[:, :, 4]
    stick_tip = probs[:, :, 5]
    slide_tip = probs[:, :, 6]
    grounded = probs[:, :, 1:].sum(axis=-1)
    stick = np.stack([stick_pad, stick_tip], axis=-1)  # [side,T,support]
    slide = np.stack([slide_pad, slide_tip], axis=-1)
    support_xyz = np.stack([joints[:, [7, 8]], joints[:, [10, 11]]], axis=2)
    support_v = np.diff(support_xyz[..., (0, 2)], axis=0) * FPS
    support_speed = np.linalg.norm(support_v, axis=-1)
    weights = stick[:, :-1].transpose(1, 0, 2) * stick[:, 1:].transpose(1, 0, 2)
    root_rel = support_xyz[..., (0, 2)] - root[:, None, None, (0, 2)]
    rel_v = np.diff(root_rel, axis=0) * FPS
    world_v = support_v
    denom = np.linalg.norm(root_v[:, None, None], axis=-1) + np.linalg.norm(rel_v, axis=-1) + 1e-8
    cancel = (denom - np.linalg.norm(world_v, axis=-1)) / denom
    state_map = probs.argmax(axis=-1)
    contact_changes = np.abs(np.diff(grounded, axis=1)).sum()  # posterior mass transitions
    return {
        'root_travel_m': float(np.linalg.norm(np.diff(root[:, (0, 2)], axis=0), axis=-1).sum()),
        'root_speed_m_s_mean': float(np.linalg.norm(root_v, axis=-1).mean()),
        'foot_joint_speed_m_s_mean': float(np.linalg.norm(foot_v, axis=-1).mean()),
        'near_floor_foot_speed_m_s': float(foot_speed[near].mean()) if near.any() else 0.0,
        'near_floor_foot_frame_fraction': float(grounded_frames.mean()),
        'ground_penetration_fraction': float((feet[..., 1] < -.005).mean()),
        'ground_penetration_depth_m': float(np.maximum(-feet[..., 1], 0).mean()),
        'high_frequency_foot_jitter_rms_m': float(np.sqrt(np.mean(np.sum(hf**2, axis=-1)))),
        'near_ground_lag4_displacement_m': float(lag[lag_near].mean()) if lag_near.any() else 0.0,
        'sustained_near_ground_displacement_m': float(np.mean(episode_drift)) if episode_drift else 0.0,
        'pose_amplitude_root_relative_rms_m': float(np.sqrt(np.mean((joints[:, 1:] - root[:, None])**2))),
        'swing_foot_speed_m_s': float((support_speed * (1.0 - stick[:, :-1].transpose(1,0,2)).clip(0,1)).mean()),
        'b6_grounded_probability_mean': float(grounded.mean()),
        'b6_sticking_probability_mean': float(stick.mean()),
        'b6_sliding_probability_mean': float(slide.mean()),
        'b6_contact_transition_mass': float(contact_changes),
        'b6_sticking_episode_drift_m': _episode_drift(joints, state_map),
        'b6_sticking_weighted_ankle_toe_proxy_speed_m_s': float((support_speed * weights).sum() / max(weights.sum(), 1e-12)),
        'b6_sticking_weighted_root_foot_cancellation_efficiency': float((cancel * weights).sum() / max(weights.sum(), 1e-12)),
        'root_velocity_energy_m2_s2': float(np.mean(root_v**2)),
        'relative_support_velocity_energy_m2_s2': float(np.mean(rel_v**2)),
        'world_support_velocity_energy_m2_s2': float(np.mean(world_v**2)),
        'root_relative_velocity_cross_term_m2_s2': float(2*np.mean(root_v[:,None,None]*rel_v)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-root', type=Path, default=Path('/disk4/jaehoon/MARDM/token_dependency_intervention'))
    ap.add_argument('--device', default='cuda:2')
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU substitution for batch B6 inference')
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    b6 = load_b6_model(device, checkpoint=B6_CHECKPOINT).eval().requires_grad_(False)

    # Use the repository's frozen MotionCLIP evaluator for text consistency and
    # within-caption motion embeddings. Its checkpoints are the standard t2m
    # evaluation assets; no generated motion is used to train it.
    os.chdir(str(EVAL_CHECKPOINT_ROOT))
    from utils.evaluators import Evaluators
    evaluator = Evaluators('t2m', device)
    clip_model = evaluator.contrast_model.eval()
    eval_mean = torch.as_tensor(np.load(Path(__file__).resolve().parents[2] / 'utils/eval_mean_std/t2m/eval_mean.npy'), dtype=torch.float32, device=device)
    eval_std = torch.as_tensor(np.load(Path(__file__).resolve().parents[2] / 'utils/eval_mean_std/t2m/eval_std.npy'), dtype=torch.float32, device=device)

    decoded_path = args.output_root / 'decoded_motions.npz'
    assignment_path = args.output_root / 'intervention_assignments.npz'
    decoded = np.load(decoded_path, allow_pickle=False)
    assignments = np.load(assignment_path, allow_pickle=False)
    lengths = decoded['lengths'].astype(int)
    captions = decoded['captions'].astype(str)
    keys = decoded['motion_keys'].astype(str)
    categories = decoded['categories'].astype(str)

    records = []
    per_caption_diversity = {}
    valid_conditions = []
    for archive_key in decoded.files:
        if not archive_key.startswith('c') or '__' not in archive_key:
            continue
        ci = int(archive_key[1:3]); condition = archive_key.split('__', 1)[1]
        # Sham outputs are exact whole-sequence permutations and are derived
        # from the baseline metrics below, not decoded a second time.
        if condition.endswith('_sham'):
            continue
        valid_conditions.append((ci, condition, archive_key))

    with torch.no_grad():
        for ci, condition, archive_key in valid_conditions:
            length = int(lengths[ci])
            feat = decoded[archive_key][:, :length].astype(np.float32)
            physical = torch.as_tensor(feat, dtype=torch.float32, device=device)
            eval_motion = (physical - eval_mean) / eval_std
            lens = torch.full((len(feat),), length, dtype=torch.long, device=device)
            motion_embed, clip_embed = evaluator.get_motion_embeddings(eval_motion, lens)
            motion_embed = torch.nn.functional.normalize(motion_embed, dim=-1)
            text_embed = torch.nn.functional.normalize(clip_model.encode_text([captions[ci]] * len(feat)), dim=-1)
            clip_alignment = (clip_embed * text_embed).sum(-1).cpu().numpy()
            pairwise = 1.0 - motion_embed @ motion_embed.T
            diversity = float(pairwise[np.triu_indices(len(feat), 1)].mean().cpu())
            per_caption_diversity[f'{ci}:{condition}'] = diversity

            joints = recover_from_ric(torch.as_tensor(feat, dtype=torch.float32), 22).cpu().numpy()
            contact_seed = int(hashlib.sha256(f'b6:{keys[ci]}'.encode()).hexdigest()[:8], 16)
            probs = batch_contact_probabilities(joints, b6, contact_seed)
            for si in range(len(feat)):
                m = metrics_for_one(joints[si], probs[si])
                records.append({'caption_index': ci, 'sample_index': si,
                                'source_sample_index': si, 'motion_key': keys[ci],
                                'category': categories[ci], 'caption': captions[ci],
                                'length_frames': length, 'condition': condition,
                                'permutation_seed': _seed_from_condition(condition),
                                'clip_alignment': float(clip_alignment[si]),
                                'within_caption_diversity': diversity, **m})
            print(json.dumps({'caption_index': ci, 'condition': condition,
                              'metrics_samples': len(feat), 'device': torch.cuda.get_device_name(device)}), flush=True)

    # Sham outputs are the same 32 trajectories as the baseline, only reindexed
    # by a single whole-sequence permutation. Reindex each baseline row using
    # the exact stored assignment, preserving sample-level paired records.
    lookup = {(r['caption_index'], r['condition'], r['sample_index']): r for r in records}
    for row in range(len(assignments['assignment'])):
        ci = int(assignments['caption_index'][row]); seed = int(assignments['seed'][row])
        name = str(assignments['intervention'][row])
        if name not in ('mar1_sham', 'mar18_sham'):
            continue
        base = 'mar1_original' if name.startswith('mar1_') else 'mar18_original'
        for sample in range(32):
            source_id = int(assignments['assignment'][row, sample, 0])
            src = lookup[(ci, base, source_id)]
            copied = dict(src)
            copied['sample_index'] = sample
            copied['source_sample_index'] = source_id
            copied['condition'] = f'{name}_seed{seed - 1009*ci}'
            copied['permutation_seed'] = seed - 1009*ci
            records.append(copied)

    outcsv = args.output_root / 'per_motion_metrics.csv'
    fields = list(records[0])
    with outcsv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(records)
    (args.output_root / 'semantic_diversity.json').write_text(json.dumps({
        'metric': 'MotionCLIP cosine similarity of generated motion and the matching caption; diversity is mean pairwise cosine distance of frozen motion embeddings within a caption ensemble.',
        'per_caption_diversity': per_caption_diversity,
        'conditions_scored': len(valid_conditions), 'per_motion_rows': len(records),
        'b6_checkpoint_sha256': hashlib.sha256(B6_CHECKPOINT.read_bytes()).hexdigest(),
        'device': torch.cuda.get_device_name(device),
    }, indent=2) + '\n')
    print(json.dumps({'complete': True, 'conditions': len(valid_conditions), 'rows': len(records),
                      'csv': str(outcsv)}), flush=True)


def _seed_from_condition(condition):
    import re
    m = re.search(r'_seed(\d+)', condition)
    return int(m.group(1)) if m else None


if __name__ == '__main__':
    main()
