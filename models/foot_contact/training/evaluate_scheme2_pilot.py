"""Paired, validation-only generation and contact controllability for Scheme 2."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from models.AE import AE_models
from models.PhysMARD import PhysMARD, physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner, sha256_file
from models.foot_contact.source.model import (
    flat_ankle_to_toe_angle, foot_frame, support_point_positions,
)
from utils.glove import GloVe
from utils.eval_utils import (
    calculate_activation_statistics, calculate_diversity,
    calculate_frechet_distance, calculate_R_precision, euclidean_distance_matrix,
)
from utils.evaluators import Evaluators
from utils.motion_process import recover_from_ric


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def state_dict(path: Path, key: str, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if key in checkpoint:
        return checkpoint[key]
    if key == 'ema_mardm' and 'mardm' in checkpoint:
        return checkpoint['mardm']
    raise KeyError(f'{path} has no {key} weights')


def build_models(args, device):
    ae = AE_models['AE_Model'](input_width=67)
    decoder = torch.load(args.decoder_checkpoint, map_location='cpu', weights_only=False)
    ae.load_state_dict(decoder['ae'], strict=True)
    ae.eval().requires_grad_(False).to(device)
    models = {}
    paths = {
        '48k_reference': (Path(args.initializer), 'ema_mardm'),
        'S2-A': (Path(args.run_root) / 't2m/S2-A/model/it003000.tar', 'ema_mardm'),
        'S2-B': (Path(args.run_root) / 't2m/S2-B/model/it003000.tar', 'ema_mardm'),
    }
    for name, (path, key) in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'required endpoint checkpoint is missing: {path}')
        model = physmard_manuscript(
            ae_dim=ae.output_emb_width, cond_mode='text', prediction='xstart', use_kl=False,
            contact_conditioning=True, physics_weighting='inverse_variance',
            physics_mask='full', physics_ddim_steps=0, c_pidm=0.0,
            use_penetration=False,
        )
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        weights = checkpoint.get(key)
        if weights is None and name == '48k_reference':
            weights = checkpoint.get('mardm')
        if weights is None:
            raise KeyError(f'{path} has no {key} or mardm weights')
        missing, unexpected = model.load_state_dict(weights, strict=False)
        allowed = ('clip_model.', 'contact_adapter.')
        if name == '48k_reference':
            bad = [k for k in missing if not k.startswith(allowed)
                   and '.geometry_cross_attn.' not in k and '.contact_cross_attn.' not in k]
        else:
            bad = [k for k in missing if not k.startswith('clip_model.')]
        if unexpected or bad:
            raise RuntimeError(f'checkpoint mismatch for {name}: missing={bad}, unexpected={unexpected}')
        model.eval().to(device)
        models[name] = model
    return ae, models, paths


def get_eval_tokens(item, vectorizer, max_text_len=20):
    tokens = list(item['tokens'])
    if len(tokens) < max_text_len:
        tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
        sent_len = len(tokens)
        tokens += ['unk/OTHER'] * (max_text_len + 2 - sent_len)
    else:
        tokens = ['sos/OTHER'] + tokens[:max_text_len] + ['eos/OTHER']
        sent_len = len(tokens)
    pairs = [vectorizer[token] for token in tokens]
    word = np.concatenate([pair[0][None] for pair in pairs], axis=0)
    pos = np.concatenate([pair[1][None] for pair in pairs], axis=0)
    return word.astype(np.float32), pos.astype(np.float32), sent_len


def paired_conditions(args, panel, references, model_for_text, conditioner,
                      train_mean, train_std, eval_mean, eval_std, device):
    n = len(panel['items'])
    max_frames = references.shape[1]
    eval_mean_t = torch.as_tensor(eval_mean, dtype=torch.float32, device=device)
    eval_std_t = torch.as_tensor(eval_std, dtype=torch.float32, device=device)
    train_mean_t = torch.as_tensor(train_mean, dtype=torch.float32, device=device)
    train_std_t = torch.as_tensor(train_std, dtype=torch.float32, device=device)
    geometry = np.zeros((n, 12), dtype=np.float32)
    states = np.zeros((n, 2, max_frames), dtype=np.int64)
    lengths = np.asarray([item['frames'] for item in panel['items']], dtype=np.int64)
    seed_groups = {}
    for i, row in enumerate(panel['items']):
        seed_groups.setdefault(int(row['generation_batch']), []).append(i)
    for batch_id, indices in seed_groups.items():
        rows = [panel['items'][i] for i in indices]
        lens = torch.tensor([row['frames'] for row in rows], dtype=torch.long, device=device)
        eval_motion = torch.as_tensor(references[indices], dtype=torch.float32, device=device)
        physical = eval_motion * eval_std_t[None, None] + eval_mean_t[None, None]
        train_motion = (physical - train_mean_t[None, None]) / train_std_t[None, None]
        captions = [row['caption'] for row in rows]
        with torch.no_grad():
            text = model_for_text.encode_text(captions)
            seed_all(args.condition_seed + batch_id)
            geom, path = conditioner.sample(train_motion, lens, text, train_mean_t, train_std_t)
        geometry[indices] = geom.cpu().numpy()
        states[indices] = path.cpu().numpy()
    return geometry, states, lengths


def decode_batch(model, ae, captions, lengths, geometry, states, seed, device):
    seed_all(seed)
    frame_lengths = torch.as_tensor(lengths, dtype=torch.long, device=device)
    geometry_t = torch.as_tensor(geometry, dtype=torch.float32, device=device)
    states_t = torch.as_tensor(states, dtype=torch.long, device=device)
    # The panels use lengths rounded to the four-frame HumanML3D AE unit.
    latent = model.generate(
        captions, frame_lengths // 4, timesteps=18, cond_scale=4.5, temperature=1.0,
        geometry=geometry_t, contact_states=states_t,
    )
    decoded = PhysMARD.decoder_time_major(ae.decode(latent)).float()
    return decoded.detach().cpu().numpy()


def natural_generations(args, panel, references, geometry, states, lengths, ae, models,
                        train_mean, train_std, device, output):
    batch_rows = {}
    for i, item in enumerate(panel['items']):
        batch_rows.setdefault(int(item['generation_batch']), []).append(i)
    all_outputs = {}
    for name, model in models.items():
        generated = np.zeros_like(references, dtype=np.float32)
        for batch_id, indices in batch_rows.items():
            rows = [panel['items'][i] for i in indices]
            max_len = int(max(lengths[indices]))
            required_frames = int(max(lengths[indices]))
            cond_states = states[indices, :, :required_frames]
            decoded = decode_batch(
                model, ae, [row['caption'] for row in rows], lengths[indices],
                geometry[indices], cond_states,
                int(rows[0]['paired_generation_seed']), device,
            )
            if decoded.shape[1] < max_len:
                raise RuntimeError(f'decoder returned {decoded.shape[1]} frames for target {max_len}')
            for local, panel_index in enumerate(indices):
                n = int(lengths[panel_index])
                # The decoder returns HumanML3D train-normalized RIC values.
                # Persist physical RIC values so geometry metrics and rendering
                # use meters/radians; quality metrics renormalize with eval stats.
                generated[panel_index, :n] = decoded[local, :n] * train_std + train_mean
        path = output / f'natural_{name}.npz'
        np.savez_compressed(
            path, generated_physical=generated,
            motion_ids=np.asarray([row['motion_id'] for row in panel['items']]),
            target_lengths=lengths.astype(np.int32),
            generation_seeds=np.asarray([row['paired_generation_seed'] for row in panel['items']],dtype=np.int64),
            p3_geometry=geometry.astype(np.float32),
            p3_contact_states=states.astype(np.int64),
        )
        all_outputs[name] = generated
        print(f'saved natural {name}: {path}', flush=True)
    return all_outputs


def counterfactual_paths(natural, n, kind, geom):
    path = natural[:, :n].copy()
    center = n // 2
    if kind == 'airborne':
        width = max(8, min(20, (n // 8) // 2 * 2))
        start = max(2, center - width // 2)
        stop = min(n - 2, start + width)
        path[:, start:stop] = 0
        return path, [start, stop]

    width = max(10, min(24, n // 4))
    if kind == 'flat_stick':
        pattern = [2] * 2 + [1] * max(6, width - 4) + [2] * 2
    elif kind == 'flat_slide':
        pattern = [1] * 2 + [2] * max(6, width - 4) + [1] * 2
    elif kind == 'toe_tip_stick':
        pattern = [0] * 2 + [6] * 2 + [5] * max(4, width - 8) + [6] * 2 + [0] * 2
    else:
        raise ValueError(kind)
    if len(pattern) > n - 4:
        pattern = pattern[:max(1, n - 4)]
    start = max(2, min(n - len(pattern) - 2, center - len(pattern) // 2))
    # Apply a deterministic left-foot intervention; the other foot retains its
    # natural posterior path, so the counterfactual changes one contact channel.
    path[0, start:start + len(pattern)] = pattern
    return path, [start, start + len(pattern)]


def intervention_generations(panel, geometry, states, lengths, ae, models, device, output,
                              train_mean, train_std, representative_indices=(31, 20, 73, 88)):
    kinds = ('natural', 'flat_stick', 'flat_slide', 'toe_tip_stick', 'airborne')
    names = list(models)
    item_ids = list(representative_indices)
    frames = int(max(lengths[item_ids]))
    arrays = np.zeros((len(names), len(item_ids), len(kinds), frames, 67), dtype=np.float32)
    path_array=np.zeros((len(item_ids),len(kinds),2,frames),dtype=np.int64)
    descriptions = []
    for ei, panel_index in enumerate(item_ids):
        item = panel['items'][panel_index]
        n = int(lengths[panel_index])
        natural_path = states[panel_index, :, :n]
        for ci, kind in enumerate(kinds):
            if kind == 'natural':
                path = natural_path.copy()
                segment = None
            else:
                path, segment = counterfactual_paths(natural_path, n, kind, geometry[panel_index])
            padded = np.zeros((1, 2, 4 * ((n + 3) // 4)), dtype=np.int64)
            padded[0, :, :n] = path[:, :n]
            path_array[ei,ci,:,:n]=path[:,:n]
            for mi, name in enumerate(names):
                decoded = decode_batch(
                    models[name], ae, [item['caption']], [n], geometry[panel_index:panel_index + 1],
                    padded, int(item['paired_generation_seed']) + 911, device,
                )[0]
                arrays[mi, ei, ci, :n] = decoded[:n] * train_std + train_mean
            descriptions.append({
                'panel_index': panel_index, 'motion_id': item['motion_id'],
                'caption': item['caption'], 'category': item['category'],
                'target_length': n,
                'condition': kind, 'intervention_segment_start_end_frames': segment,
                'intervened_feet': ['left', 'right'] if kind == 'airborne' else ['left'],
                'path_states_left': path[0].tolist(), 'path_states_right': path[1].tolist(),
                'geometry': geometry[panel_index].tolist(),
                'paired_generation_seed': int(item['paired_generation_seed']) + 911,
            })
    np.savez_compressed(output / 'contact_interventions.npz',
                        generated_physical=arrays, panel_indices=np.asarray(item_ids),
                        motion_ids=np.asarray([panel['items'][i]['motion_id'] for i in item_ids]),
                        target_lengths=lengths[list(item_ids)].astype(np.int32),
                        generation_seeds=np.asarray([panel['items'][i]['paired_generation_seed']+911
                                                     for i in item_ids],dtype=np.int64),
                        p3_geometry=geometry[item_ids].astype(np.float32),
                        contact_states=path_array,
                        model_names=np.asarray(names), condition_names=np.asarray(kinds))
    (output / 'contact_interventions.json').write_text(json.dumps(descriptions, indent=2) + '\n')
    return arrays, names, kinds, item_ids, descriptions


def physical_item_metrics(motion, geometry, states, length):
    device = torch.device('cpu')
    n = int(length)
    x = torch.as_tensor(motion[:n], dtype=torch.float32)[None]
    joints = recover_from_ric(x, 22)[0]
    ankle = joints[:, [7, 8]]
    toe = joints[:, [10, 11]]
    flat_ankle, flat_toe = ankle.transpose(0, 1), toe.transpose(0, 1)
    geom = torch.as_tensor(geometry, dtype=torch.float32).view(2, 6)
    valid_states = torch.as_tensor(states[:, :n], dtype=torch.long)
    foot_joint_y = joints[:, [7, 10, 8, 11], 1].flatten().numpy()
    penetration_mm = np.maximum(-foot_joint_y, 0.0) * 1000.0
    # A generated foot is counted airborne only when both its ankle and toe
    # clear the fixed Y=0 ground by at least 5 cm. This output-derived measure
    # is kept separate from the P3 state-plan occupancy below.
    foot_clearance = np.stack((
        np.minimum(joints[:, 7, 1].numpy(), joints[:, 10, 1].numpy()),
        np.minimum(joints[:, 8, 1].numpy(), joints[:, 11, 1].numpy()),
    ), axis=1)
    foot_airborne = foot_clearance >= 0.05
    measured_air_durations, measured_air_max_clearance = [], []
    for side in range(2):
        start = 0
        while start < n:
            if not foot_airborne[start, side]:
                start += 1
                continue
            end = start + 1
            while end < n and foot_airborne[end, side]:
                end += 1
            measured_air_durations.append(end - start)
            measured_air_max_clearance.append(float(foot_clearance[start:end, side].max()))
            start = end

    points = support_point_positions(flat_ankle, flat_toe, geom).numpy()  # [2,F,3,3]
    state_np = valid_states.numpy()
    point_idx = np.where(state_np >= 5, 2, 1)
    selected = points[np.arange(2)[:, None], np.arange(n)[None, :], point_idx]
    heights = selected[..., 1]
    support_pen_mm = np.maximum(-heights, 0.0) * 1000.0
    target_h = np.where(state_np == 0, 0.1011781394481659, 0.0)
    height_error = heights - target_h

    _, _, _, pitch = foot_frame(flat_ankle, flat_toe)
    pitch = pitch.squeeze(-1).numpy()
    flat_target = flat_ankle_to_toe_angle(geom).squeeze(-1).numpy()[:, None]
    pitch_target = np.where(np.isin(state_np, (1, 2)), flat_target, -0.31079715490341187)
    pitch_error = pitch - pitch_target
    support_finite = np.isfinite(heights)
    pitch_finite = np.isfinite(pitch_error)
    penetration_finite = np.isfinite(foot_joint_y)

    stick_speeds, stick_segment_displacements, state_durations = [], [], []
    state_frame_counts=np.bincount(state_np.reshape(-1),minlength=7)
    single_frame_sliding_segments=0;sliding_segments=0
    air_durations, max_foot_heights, max_both_air = [], [], 0.0
    for side in range(2):
        s = state_np[side]
        v = np.linalg.norm(np.diff(selected[side][:, (0, 2)], axis=0), axis=-1) / 0.05
        stick = np.isin(s[:-1], (1, 3, 5)) & (s[:-1] == s[1:])
        stick_speeds.extend(v[stick].tolist())
        start = 0
        while start < n:
            end = start + 1
            while end < n and s[end] == s[start]:
                end += 1
            duration = end - start
            state_durations.append({'state': int(s[start]), 'frames': duration})
            if s[start] in (2,4,6):
                sliding_segments+=1
                single_frame_sliding_segments+=int(duration==1)
            if s[start] in (1, 3, 5) and duration >= 2:
                displacement = float(np.linalg.norm(
                    selected[side, end - 1, (0, 2)] - selected[side, start, (0, 2)]
                ))
                stick_segment_displacements.append(displacement)
            start = end
    max_both_air = float(np.mean((state_np[0] == 0) & (state_np[1] == 0)))
    root = joints[:, 0].detach().numpy()
    root_y_disp = float(root[:, 1].max() - root[:, 1].min())
    root_xz = root[:, (0, 2)]
    root_path = float(np.linalg.norm(np.diff(root_xz, axis=0), axis=-1).sum())
    root_range = float(np.linalg.norm(root_xz.max(0) - root_xz.min(0)))
    ankle_toe = torch.linalg.vector_norm(flat_toe - flat_ankle, dim=-1).numpy()
    foot_heights = joints[:, [7, 10, 8, 11], 1].detach().numpy().reshape(-1)
    return {
        'joint_penetration_mm': penetration_mm,
        'joint_penetration_rate_gt_1mm': float(np.mean(penetration_mm[penetration_finite] > 1)) if penetration_finite.any() else float('nan'),
        'joint_penetration_rate_gt_5mm': float(np.mean(penetration_mm[penetration_finite] > 5)) if penetration_finite.any() else float('nan'),
        'joint_penetration_rate_gt_10mm': float(np.mean(penetration_mm[penetration_finite] > 10)) if penetration_finite.any() else float('nan'),
        'joint_penetration_rate_gt_20mm': float(np.mean(penetration_mm[penetration_finite] > 20)) if penetration_finite.any() else float('nan'),
        'joint_penetration_positive_mm': penetration_mm[penetration_finite & (penetration_mm > 0)],
        'joint_penetration_max_mm': float(np.nanmax(penetration_mm)) if penetration_finite.any() else float('nan'),
        'support_penetration_mm': support_pen_mm[support_finite],
        'support_penetration_rate_gt_1mm': float(np.mean(support_pen_mm[support_finite] > 1)) if support_finite.any() else float('nan'),
        'support_penetration_rate_gt_5mm': float(np.mean(support_pen_mm[support_finite] > 5)) if support_finite.any() else float('nan'),
        'contact_height_abs_error_m': np.abs(height_error[(state_np != 0) & support_finite]),
        'planned_air_support_point_height_m': heights[(state_np == 0) & support_finite],
        'pitch_abs_error_rad': np.abs(pitch_error[(state_np != 0) & pitch_finite]),
        'airborne_pitch_abs_error_rad': np.abs(pitch_error[(state_np == 0) & pitch_finite]),
        'near_floor_support_fraction_abs_height_le_10mm': float(np.mean(np.abs(heights[support_finite]) <= 0.01)) if support_finite.any() else float('nan'),
        'nonfinite_support_frame_fraction': float(np.mean(~support_finite)),
        'nonfinite_pitch_frame_fraction': float(np.mean(~pitch_finite)),
        'nonfinite_joint_position_fraction': float(1.0 - penetration_finite.mean()),
        'support_clearance_m': heights[support_finite],
        'foot_height_m': foot_heights,
        'persistent_sticking_speed_mps': np.asarray(stick_speeds),
        'persistent_sticking_segment_displacement_m': np.asarray(stick_segment_displacements),
        'air_interval_duration_frames': np.asarray(measured_air_durations),
        'air_interval_max_height_m': np.asarray(measured_air_max_clearance),
        'both_feet_airborne_fraction': float(np.mean(foot_airborne.all(axis=1))),
        'single_foot_airborne_fraction': float(np.mean(foot_airborne.sum(axis=1) == 1)),
        'per_foot_airborne_fraction': float(np.mean(foot_airborne)),
        'airborne_fraction': float(np.mean(foot_airborne.any(axis=1))),
        'planned_both_feet_airborne_fraction': max_both_air,
        'planned_airborne_fraction': float(np.mean(state_np == 0)),
        'airborne_clearance_threshold_m': 0.05,
        'state_durations': state_durations,
        'state_frame_counts': state_frame_counts.tolist(),
        'single_frame_sliding_segment_fraction': (
            float(single_frame_sliding_segments/sliding_segments) if sliding_segments else 0.0),
        'sliding_segment_count': sliding_segments,
        'flat_stick_height_m': heights[(state_np==1)&support_finite],
        'flat_stick_fraction_support_height_gt_20mm': (
            float(np.mean(heights[(state_np==1)&support_finite]>0.02))
            if np.any((state_np==1)&support_finite) else float('nan')),
        'foot_height_percentiles_m': np.nanpercentile(joints[:, [7, 10, 8, 11], 1], [5, 50, 95, 99]).tolist(),
        'max_foot_height_m': float(np.nanmax(joints[:, [7, 10, 8, 11], 1])),
        'root_vertical_displacement_m': root_y_disp,
        'root_horizontal_path_m': root_path,
        'root_horizontal_range_m': root_range,
        'motion_amplitude_ric_rms': float(np.sqrt(np.mean(np.square(x.numpy())))),
        'ankle_to_toe_length_m_min': float(ankle_toe.min()),
        'ankle_to_toe_length_m_max': float(ankle_toe.max()),
    }


def summarize_physical(panel, motions, geometry, states, lengths):
    summary = {}
    item_metrics = {}
    for model_name, arr in motions.items():
        rows = [physical_item_metrics(arr[i], geometry[i], states[i], lengths[i])
                for i in range(len(panel['items']))]
        item_metrics[model_name] = rows
        out = {}
        array_fields = (
            'joint_penetration_mm', 'joint_penetration_positive_mm', 'support_penetration_mm',
            'contact_height_abs_error_m', 'planned_air_support_point_height_m', 'pitch_abs_error_rad',
            'airborne_pitch_abs_error_rad', 'persistent_sticking_speed_mps',
            'persistent_sticking_segment_displacement_m', 'air_interval_duration_frames',
            'air_interval_max_height_m', 'support_clearance_m', 'foot_height_m',
            'flat_stick_height_m',
        )
        for field in array_fields:
            parts = [row[field] for row in rows if row[field].size]
            if not parts:
                out[field] = {'n': 0, 'mean': None, 'p50': None, 'p90': None,
                              'p95': None, 'p99': None, 'max': None}
                continue
            values = np.concatenate(parts)
            values = values[np.isfinite(values)]
            if values.size:
                out[field] = {'n': int(values.size), 'mean': float(values.mean()),
                              'p50': float(np.percentile(values, 50)),
                              'p90': float(np.percentile(values, 90)),
                              'p95': float(np.percentile(values, 95)),
                              'p99': float(np.percentile(values, 99)),
                              'max': float(values.max())}
        scalar_fields = [key for key, value in rows[0].items() if np.isscalar(value)]
        for field in scalar_fields:
            values = np.asarray([row[field] for row in rows], dtype=float)
            values = values[np.isfinite(values)]
            if not values.size:
                out[field] = None
                continue
            out[field] = {'mean': float(values.mean()), 'p50': float(np.percentile(values, 50)),
                          'p95': float(np.percentile(values, 95)), 'max': float(values.max())}
        out['joint_penetration_threshold_rates'] = {
            key.replace('joint_penetration_rate_', ''): float(np.mean([r[key] for r in rows]))
            for key in ('joint_penetration_rate_gt_1mm', 'joint_penetration_rate_gt_5mm',
                        'joint_penetration_rate_gt_10mm', 'joint_penetration_rate_gt_20mm')}
        durations_by_state = {}
        labels = ('air', 'flat_stick', 'flat_slide', 'forefoot_stick',
                  'forefoot_slide', 'toe_tip_stick', 'toe_tip_slide')
        for state_code, label in enumerate(labels):
            durations = np.asarray([segment['frames'] for row in rows for segment in row['state_durations']
                                    if segment['state'] == state_code], dtype=float)
            if durations.size:
                durations_by_state[str(state_code)] = {
                    'label': label, 'n_contiguous_segments': int(durations.size),
                    'mean_frames': float(durations.mean()),
                    'p50_frames': float(np.percentile(durations, 50)),
                    'p90_frames': float(np.percentile(durations, 90)),
                }
        out['contiguous_contact_state_durations'] = durations_by_state
        state_counts=np.sum([r['state_frame_counts'] for r in rows],axis=0)
        out['contact_state_frame_occupancy']={
            str(i):{'label':labels[i],'frames':int(state_counts[i]),
                    'fraction':float(state_counts[i]/state_counts.sum())}
            for i in range(7)}
        category_out = {}
        for category in sorted(set(item['category'] for item in panel['items'])):
            idx = [i for i, item in enumerate(panel['items']) if item['category'] == category]
            air_durations=np.concatenate([rows[i]['air_interval_duration_frames'] for i in idx
                                          if rows[i]['air_interval_duration_frames'].size]) if any(
                rows[i]['air_interval_duration_frames'].size for i in idx) else np.asarray([])
            skate_speeds=np.concatenate([rows[i]['persistent_sticking_speed_mps'] for i in idx
                                         if rows[i]['persistent_sticking_speed_mps'].size]) if any(
                rows[i]['persistent_sticking_speed_mps'].size for i in idx) else np.asarray([])
            category_max_heights=np.asarray([rows[i]['max_foot_height_m'] for i in idx],dtype=float)
            category_out[category] = {
                'n_items': len(idx),
                'n_unique_motion_ids': len({panel['items'][i]['motion_id'] for i in idx}),
                'airborne_fraction': float(np.mean([rows[i]['airborne_fraction'] for i in idx])),
                'both_feet_airborne_fraction': float(np.mean([rows[i]['both_feet_airborne_fraction'] for i in idx])),
                'root_vertical_displacement_m': float(np.mean([rows[i]['root_vertical_displacement_m'] for i in idx])),
                'root_horizontal_path_m': float(np.mean([rows[i]['root_horizontal_path_m'] for i in idx])),
                'motion_amplitude_ric_rms': float(np.mean([rows[i]['motion_amplitude_ric_rms'] for i in idx])),
                'max_foot_height_m_mean':float(category_max_heights.mean()),
                'max_foot_height_m_p95_across_motion_ids':float(np.percentile(category_max_heights,95)),
                'air_interval_duration_frames_mean':float(air_durations.mean()) if air_durations.size else None,
                'air_interval_duration_frames_p95':float(np.percentile(air_durations,95)) if air_durations.size else None,
                'persistent_sticking_speed_mps_mean':float(skate_speeds.mean()) if skate_speeds.size else None,
                'persistent_sticking_speed_mps_p95':float(np.percentile(skate_speeds,95)) if skate_speeds.size else None,
                'contact_state_duration_frames':{
                    labels[state_code]:{
                        'n_segments':int(sum(1 for i in idx for segment in rows[i]['state_durations']
                                             if segment['state']==state_code)),
                        'mean':float(np.mean([segment['frames'] for i in idx for segment in rows[i]['state_durations']
                                             if segment['state']==state_code])) if any(
                            segment['state']==state_code for i in idx for segment in rows[i]['state_durations']) else None,
                    } for state_code in range(7)
                },
            }
        out['caption_category_summary'] = category_out
        summary[model_name] = out
    return summary, item_metrics


def motion_quality(args, panel, references, generated, lengths, eval_mean, eval_std, device):
    wrapper = Evaluators('t2m', device)
    vectorizer = GloVe('./glove', 'our_vab')
    order = list(range(len(panel['items'])))
    groups = [order[i:i + 32] for i in range(0, len(order), 32)]
    features = {}
    output = {}
    for name, physical_array in [('recorded_reference', references), *generated.items()]:
        eval_normalized = (physical_array - eval_mean[None, None]) / eval_std[None, None]
        text_embeddings, motion_embeddings, clip_texts, clip_motions = [], [], [], []
        for indices in groups:
            rows = [panel['items'][i] for i in indices]
            words, poss, lens = zip(*(get_eval_tokens(row, vectorizer) for row in rows))
            sort_order = np.argsort(-np.asarray(lens), kind='stable')
            inverse_order = np.argsort(sort_order)
            word_t = torch.as_tensor(np.stack(words)[sort_order], device=device)
            pos_t = torch.as_tensor(np.stack(poss)[sort_order], device=device)
            cap_lens = torch.tensor(np.asarray(lens)[sort_order], dtype=torch.long)
            motion_t = torch.as_tensor(eval_normalized[indices][sort_order], dtype=torch.float32, device=device)
            frame_lens = torch.as_tensor(lengths[indices][sort_order], dtype=torch.long, device=device)
            (et, em), (et_clip, em_clip) = wrapper.get_co_embeddings(
                word_t, pos_t, cap_lens, [rows[i]['caption'] for i in sort_order], motion_t, frame_lens,
            )
            text_embeddings.append(et[inverse_order].cpu().numpy())
            motion_embeddings.append(em[inverse_order].cpu().numpy())
            clip_texts.append(et_clip[inverse_order].cpu().numpy())
            clip_motions.append(em_clip[inverse_order].cpu().numpy())
        text = np.concatenate(text_embeddings)
        motion = np.concatenate(motion_embeddings)
        clip_text = np.concatenate(clip_texts)
        clip_motion = np.concatenate(clip_motions)
        distance = euclidean_distance_matrix(text, motion)
        rp = calculate_R_precision(text, motion, top_k=3, sum_all=True) / len(order)
        motion_mu, motion_cov = calculate_activation_statistics(motion)
        np.random.seed(20261210)
        output[name] = {
            'fid_vs_recorded_reference': 0.0 if name == 'recorded_reference' else None,
            'r_precision_top1_top2_top3': rp.tolist(),
            'matching_distance': float(np.diag(distance).mean()),
            'clip_alignment_cosine': float(np.sum(clip_text * clip_motion, axis=-1).mean()),
            'diversity': float(calculate_diversity(motion, 100)),
        }
        features[name] = {'motion': motion, 'mu': motion_mu, 'cov': motion_cov}
    ref = features['recorded_reference']
    for name in generated:
        output[name]['fid_vs_recorded_reference'] = float(calculate_frechet_distance(
            ref['mu'], ref['cov'], features[name]['mu'], features[name]['cov']))
    return output


def bootstrap_paired_differences(panel, items, reference_name='recorded_reference', reps=2000, seed=20261210):
    rng = np.random.default_rng(seed)
    result = {}
    fields = ('airborne_fraction', 'both_feet_airborne_fraction', 'root_vertical_displacement_m',
              'root_horizontal_path_m', 'root_horizontal_range_m', 'motion_amplitude_ric_rms',
              'joint_penetration_rate_gt_1mm', 'joint_penetration_rate_gt_5mm',
              'joint_penetration_rate_gt_10mm', 'joint_penetration_rate_gt_20mm')
    for model in items:
        if model == reference_name:
            continue
        result[model] = {}
        for field in fields:
            differences = np.asarray([items[model][i][field] - items[reference_name][i][field]
                                      for i in range(len(panel['items']))], dtype=float)
            by_motion = {}
            for i, row in enumerate(panel['items']):
                by_motion.setdefault(row['motion_id'], []).append(differences[i])
            motion_differences = np.asarray([np.mean(values) for values in by_motion.values()], dtype=float)
            draws = np.empty(reps, dtype=float)
            for r in range(reps):
                draws[r] = rng.choice(motion_differences, len(motion_differences), replace=True).mean()
            result[model][field] = {
                'paired_mean_difference': float(motion_differences.mean()),
                'motion_bootstrap_95pct_interval': np.percentile(draws, [2.5, 97.5]).tolist(),
                'uncertainty_unit': f'{len(motion_differences)} unique validation motion IDs (duplicate caption items averaged within motion); not independent training-seed replication',
            }
    return result


def summarize_interventions(panel, arrays, geometry, names, kinds, item_ids, descriptions):
    path_map={(row['panel_index'],row['condition']):row['path_states_left']
              for row in descriptions}
    right_map={(row['panel_index'],row['condition']):row['path_states_right']
               for row in descriptions}
    result={}
    selected={panel_index:e for e,panel_index in enumerate(item_ids)}
    for mi,name in enumerate(names):
        result[name]={}
        for ci,kind in enumerate(kinds):
            rows=[]
            for panel_index,ei in selected.items():
                n=int(panel['items'][panel_index]['frames'])
                states=np.asarray([path_map[(panel_index,kind)],right_map[(panel_index,kind)]],dtype=np.int64)
                m=physical_item_metrics(arrays[mi,ei,ci], geometry[panel_index], states, n)
                rows.append({
                    'motion_id':panel['items'][panel_index]['motion_id'],
                    'category':panel['items'][panel_index]['category'],
                    'caption':panel['items'][panel_index]['caption'],
                    'joint_penetration_max_mm':m['joint_penetration_max_mm'],
                    'joint_penetration_rate_gt_1mm':m['joint_penetration_rate_gt_1mm'],
                    'joint_penetration_rate_gt_5mm':m['joint_penetration_rate_gt_5mm'],
                    'support_penetration_mean_mm':float(m['support_penetration_mm'].mean()) if m['support_penetration_mm'].size else None,
                    'contact_height_abs_error_mean_m':float(m['contact_height_abs_error_m'].mean()) if m['contact_height_abs_error_m'].size else None,
                    'contact_pitch_abs_error_mean_rad':float(m['pitch_abs_error_rad'].mean()) if m['pitch_abs_error_rad'].size else None,
                    'airborne_interval_duration_frames':m['air_interval_duration_frames'].tolist(),
                    'planned_air_support_height_mean_m':float(m['planned_air_support_point_height_m'].mean()) if m['planned_air_support_point_height_m'].size else None,
                    'airborne_foot_height_p95_m':float(np.percentile(m['foot_height_m'],95)),
                    'both_feet_airborne_fraction':m['both_feet_airborne_fraction'],
                    'single_frame_sliding_segment_fraction':m['single_frame_sliding_segment_fraction'],
                    'flat_stick_fraction_support_height_gt_20mm':m['flat_stick_fraction_support_height_gt_20mm'],
                    'persistent_sticking_speed_mean_mps':float(m['persistent_sticking_speed_mps'].mean()) if m['persistent_sticking_speed_mps'].size else None,
                    'persistent_sticking_segment_displacement_m':m['persistent_sticking_segment_displacement_m'].tolist(),
                    'motion_amplitude_ric_rms':m['motion_amplitude_ric_rms'],
                    'root_vertical_displacement_m':m['root_vertical_displacement_m'],
                    'root_horizontal_path_m':m['root_horizontal_path_m'],
                    'contiguous_state_durations':m['state_durations'],
                })
            result[name][kind]=rows
    return result


def main(args):
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for evaluation; refusing CPU fallback')
    torch.cuda.set_device(device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    panel_path, reference_path = Path(args.panel), Path(args.references)
    panel = json.loads(panel_path.read_text())
    if panel.get('split') != 'HumanML3D/val.txt' or panel.get('item_count') != 256:
        raise ValueError('expected the immutable HumanML3D validation 256-item panel')
    val_ids = set(Path(args.dataset_dir, 'HumanML3D/val.txt').read_text().splitlines())
    ids = [row['motion_id'] for row in panel['items']]
    panel_indices = [row.get('panel_index') for row in panel['items']]
    # A fixed item is a caption/segment pair. HumanML3D may contribute more
    # than one eligible caption segment for a motion, so motion IDs can repeat;
    # preserve those items and account for dependence by motion in uncertainty.
    if len(set(panel_indices)) != 256 or set(panel_indices) != set(range(256)) or not set(ids) <= val_ids:
        raise ValueError('fixed-panel split provenance check failed')
    if sha256_file(Path(args.dataset_dir, 'HumanML3D/val.txt')) != panel['split_sha256']:
        raise ValueError('validation split hash differs from the immutable panel manifest')
    archive = np.load(reference_path)
    references = archive['normalized_motions'].astype(np.float32)
    if references.shape[0] != 256 or references.shape[-1] != 67:
        raise ValueError(f'unexpected fixed reference shape: {references.shape}')
    eval_mean = np.load(args.eval_mean).astype(np.float32)
    eval_std = np.load(args.eval_std).astype(np.float32)
    train_mean = np.load(Path(args.dataset_dir, 'HumanML3D/Mean.npy')).astype(np.float32)
    train_std = np.load(Path(args.dataset_dir, 'HumanML3D/Std.npy')).astype(np.float32)
    manifest = {
        'status': 'generation_started', 'panel': str(panel_path), 'panel_sha256': sha256_file(panel_path),
        'reference_array': str(reference_path), 'reference_array_sha256': sha256_file(reference_path),
        'split': 'HumanML3D validation only', 'validation_split_sha256': panel['split_sha256'],
        'test_partition_accessed': False, 'item_count': 256,
        'models': {}, 'generation': {'steps': 18, 'cfg': 4.5, 'temperature': 1.0,
                                     'paired_batch_seed_source': 'immutable panel generation_batch and paired_generation_seed',
                                     'posterior_condition_seed_base': args.condition_seed,
                                     'one_common_P3_geometry_and_FFBS_path_per_item': True},
        'panel_items': panel['items'],
        'posterior': {'identity': 'P3_label_free_anatomically_anchored_adaptation',
                      'checkpoint_sha256': sha256_file(args.posterior_checkpoint),
                      'calibration_identity': 'P3_update64_frozen_checkpoint_scales_no_Eq45_recalibration'},
    }
    run_root = Path(args.run_root)
    arm_a_manifest = json.loads((run_root / 't2m/S2-A/model/scheme2_manifest.json').read_text())
    arm_b_manifest = json.loads((run_root / 't2m/S2-B/model/scheme2_manifest.json').read_text())
    registered = {
        Path(args.initializer): {
            'sha256': arm_a_manifest['initializer_sha256'],
            'bytes': Path(args.initializer).stat().st_size,
            'identity_source': 'S2-A run manifest; initializer hash was verified before training',
        },
        run_root / 't2m/S2-A/model/it003000.tar': {
            **arm_a_manifest['checkpoint_artifacts']['it003000.tar'],
            'identity_source': 'S2-A run manifest; endpoint hash verified after training',
        },
        run_root / 't2m/S2-B/model/it003000.tar': {
            **arm_b_manifest['checkpoint_artifacts']['it003000.tar'],
            'identity_source': 'S2-B run manifest; endpoint hash verified after training',
        },
    }
    for p, identity in registered.items():
        if p.stat().st_size != identity['bytes']:
            raise ValueError(f'registered model checkpoint size changed: {p}')
        manifest['models'][str(p)] = identity
    (output / 'evaluation_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    seed_all(args.condition_seed)
    ae, models, model_paths = build_models(args, device)
    conditioner = P3PosteriorConditioner(args.posterior_checkpoint, args.posterior_config, device)
    geom, state, lengths = paired_conditions(
        args, panel, references, models['48k_reference'], conditioner, train_mean, train_std,
        eval_mean, eval_std, device,
    )
    np.savez_compressed(output / 'p3_conditions.npz', geometry=geom, contact_states=state,
                        lengths=lengths, motion_ids=np.asarray(ids))
    ref_physical = references * eval_std[None, None] + eval_mean[None, None]
    generated = natural_generations(args, panel, references, geom, state, lengths, ae, models,
                                    train_mean, train_std, device, output)
    interventions, names, kinds, representative_indices, intervention_descriptions = intervention_generations(
        panel, geom, state, lengths, ae, models, device, output, train_mean, train_std,
    )
    natural_all = {'recorded_reference': ref_physical, **generated}
    physical_summary, physical_items = summarize_physical(panel, natural_all, geom, state, lengths)
    quality = motion_quality(args, panel, ref_physical, generated, lengths, eval_mean, eval_std, device)
    paired = bootstrap_paired_differences(panel, physical_items)
    report = {
        'evaluation_manifest': manifest,
        'model_quality': quality,
        'physical_summary': physical_summary,
        'paired_motion_bootstrap': paired,
        'representative_interventions': {
            'panel_indices': representative_indices,
            'model_names': names, 'condition_names': kinds,
            'captions': [panel['items'][i]['caption'] for i in representative_indices],
            'metrics_included_below': True,
            'array_shape': list(interventions.shape),
        },
        'contact_intervention_metrics': summarize_interventions(
            panel,interventions,geom,names,kinds,representative_indices,intervention_descriptions),
        'uncertainty_note': 'Motion-level/generation-paired resampling only; no independent training-seed replication.',
        'small_panel_fid_note': '256-item validation FID is a development diagnostic, not a standard full-dataset benchmark.',
        'test_partition_accessed': False,
    }
    (output / 'summary.json').write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + '\n')
    manifest['status'] = 'complete'
    manifest['outputs'] = {
        'summary': str(output / 'summary.json'), 'P3_conditions': str(output / 'p3_conditions.npz'),
        'interventions': str(output / 'contact_interventions.npz'),
    }
    (output / 'evaluation_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'status': 'complete', 'output': str(output), 'quality': quality}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dataset-dir', default='/disk4/jaehoon')
    parser.add_argument('--panel', default='private/experiments/recovery_closeout_20261203/dev_panel_256.json')
    parser.add_argument('--references', default='/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
    parser.add_argument('--eval-mean', default='utils/eval_mean_std/t2m/eval_mean.npy')
    parser.add_argument('--eval-std', default='utils/eval_mean_std/t2m/eval_std.npy')
    parser.add_argument('--initializer', default='/disk4/jaehoon/MARDM/analysis/xstart_pilot/runs/xstart_ext2/init_z0_48k_ema.tar')
    parser.add_argument('--decoder-checkpoint', default='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
    parser.add_argument('--posterior-checkpoint', default='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
    parser.add_argument('--posterior-config', default='configs/physmard_p3_scheme2_adaptation.json')
    parser.add_argument('--run-root', default='/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs')
    parser.add_argument('--condition-seed', type=int, default=20261209)
    main(parser.parse_args())
