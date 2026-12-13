#!/usr/bin/env python3
"""B6-independent trajectory scoring for the paired Stage 6 generation screen."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.motion_process import recover_from_ric
from experiments.from_scratch.scripts.run_representation_diagnostic import smooth_linear_extrap

PILOT = Path('/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6')
REF = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
DATA = Path('/disk4/jaehoon/HumanML3D')
THRESHOLDS_MM = [5, 10, 20, 40, 60]
FEET = [7, 8, 10, 11]


def runs(mask):
    d = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def robust(values):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not len(a):
        return {'n': 0, 'mean': None, 'median': None, 'p90': None, 'p95': None}
    return {'n': int(len(a)), 'mean': float(a.mean()), 'median': float(np.median(a)),
            'p90': float(np.percentile(a, 90)), 'p95': float(np.percentile(a, 95))}


def score_motion(features, length):
    x = torch.as_tensor(features[:length], dtype=torch.float32)[None]
    with torch.no_grad():
        joints = recover_from_ric(x, 22)[0].cpu().numpy().astype(np.float64)
    feet = joints[:, FEET]
    root = joints[:, 0]
    dt = 1 / 20.0
    dy = feet[..., 1]
    vel = np.diff(feet, axis=0) / dt
    root_v = np.diff(root, axis=0) / dt
    rel = feet - root[:, None]
    rel_v = np.diff(rel, axis=0) / dt
    world_h = vel[..., [0, 2]]
    root_h = root_v[:, None, [0, 2]]
    rel_h = rel_v[..., [0, 2]]
    # Exact decomposition check in horizontal world coordinates.
    residual = world_h - root_h - rel_h
    world_energy = float(np.mean(np.sum(world_h ** 2, axis=-1)))
    root_energy = float(np.mean(np.sum(root_h ** 2, axis=-1)))
    rel_energy = float(np.mean(np.sum(rel_h ** 2, axis=-1)))
    cross = float(2 * np.mean(np.sum(root_h * rel_h, axis=-1)))
    # Five-frame moving average isolates a descriptive high-frequency residual.
    foot_h = feet[..., [0, 2]].reshape(length, 8)
    smooth = smooth_linear_extrap(foot_h, 5).reshape(length, 4, 2)
    hp = (feet[..., [0, 2]] - smooth) * 100.0
    clearance = dy
    out = {
        'signed_clearance_mm': robust((clearance * 1000).reshape(-1)),
        'penetration_depth_mm': robust((np.maximum(-clearance, 0) * 1000).reshape(-1)),
        'penetration_fraction': float(np.mean(clearance < 0)),
        'penetration_fraction_gt_5mm': float(np.mean(clearance < -0.005)),
        'root_horizontal_speed_cm_s': robust(np.linalg.norm(root_v[:, [0, 2]], axis=-1) * 100),
        'foot_horizontal_speed_cm_s': robust(np.linalg.norm(world_h, axis=-1).reshape(-1) * 100),
        'foot_vertical_speed_cm_s': robust(np.abs(vel[..., 1]).reshape(-1) * 100),
        'high_frequency_foot_position_rms_cm': float(np.sqrt(np.mean(np.sum(hp ** 2, axis=-1)))),
        'root_relative_horizontal_speed_cm_s': robust(np.linalg.norm(rel_h, axis=-1).reshape(-1) * 100),
        'root_foot_decomposition': {
            'root_velocity_energy_m2_s2': root_energy,
            'root_relative_foot_velocity_energy_m2_s2': rel_energy,
            'twice_cross_moment_m2_s2': cross,
            'world_foot_velocity_energy_m2_s2': world_energy,
            'identity_residual_max_m_s': float(np.max(np.abs(residual))),
            'cancellation_efficiency': float(1 - world_energy / max(root_energy + rel_energy, 1e-12)),
        },
        'root_foot_cancellation_efficiency': float(1 - world_energy / max(root_energy + rel_energy, 1e-12)),
        'root_velocity_energy_m2_s2': root_energy,
        'root_relative_foot_velocity_energy_m2_s2': rel_energy,
        'world_foot_velocity_energy_m2_s2': world_energy,
        'root_net_displacement_cm': float(np.linalg.norm(root[-1, [0, 2]] - root[0, [0, 2]]) * 100),
        'root_relative_pose_amplitude_rms_cm': float(np.sqrt(np.mean((rel - rel.mean(axis=0, keepdims=True)) ** 2)) * 100),
        'joint_acceleration_rms_m_s2': float(np.sqrt(np.mean((np.diff(joints, n=2, axis=0) * 400.0) ** 2))),
        'ground_proximity_sensitivity': {},
    }
    pair_clear = (clearance[1:] + clearance[:-1]) / 2
    speed = np.linalg.norm(world_h, axis=-1) * 100
    for mm in THRESHOLDS_MM:
        prox = pair_clear <= mm / 1000
        all_speed = speed[prox]
        episode_nets, episode_durations = [], []
        for foot in range(4):
            for a, b in runs(clearance[:, foot] <= mm / 1000):
                if b - a < 2:
                    continue
                episode_nets.append(float(np.linalg.norm(feet[b - 1, foot, [0, 2]] - feet[a, foot, [0, 2]]) * 100))
                episode_durations.append((b - a) / 20.)
        out['ground_proximity_sensitivity'][f'{mm}mm'] = {
            'frame_transition_coverage': float(prox.mean()),
            'near_plane_horizontal_speed_cm_s': robust(all_speed),
            'episode_count': len(episode_nets),
            'episode_duration_s': robust(episode_durations),
            'episode_net_displacement_cm': robust(episode_nets),
            'interpretation': 'geometric proximity proxy; not verified load-bearing contact',
        }
    return out


def bootstrap_delta(rows_a, rows_b, key, seed=3407, n=5000):
    pairs = [(a['motion_id'], a[key], b[key]) for a, b in zip(rows_a, rows_b)
             if a.get(key) is not None and b.get(key) is not None]
    if not pairs:
        return {'n': 0}
    ids = sorted({x[0] for x in pairs})
    groups = {m: [(a, b) for mid, a, b in pairs if mid == m] for m in ids}
    delta = np.mean([a - b for _, a, b in pairs])
    rng = np.random.default_rng(seed)
    boots = np.empty(n)
    for i in range(n):
        pick = rng.choice(ids, len(ids), replace=True)
        boots[i] = np.mean([a - b for m in pick for a, b in groups[m]])
    return {'mean_delta': float(delta), 'ci95': np.percentile(boots, [2.5, 97.5]).tolist(),
            'n_motion_rows': len(pairs), 'n_motion_clusters': len(ids)}


def main():
    panel = json.loads((ROOT / 'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json').read_text())
    items = panel
    ref = np.load(REF, allow_pickle=False)
    ix = [int(r['panel_index']) for r in items]
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')
    train_mean, train_std = np.load(DATA / 'Mean.npy'), np.load(DATA / 'Std.npy')
    ref_world_features = ref['normalized_motions'][ix] * eval_std + eval_mean
    ref_lengths = ref['lengths'][ix].astype(int)

    # Decode the frozen AE reconstruction of the same recorded references.
    from models.AE import AE_models
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    ae = AE_models['AE_Model'](input_width=67).to(dev)
    ae.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar', map_location='cpu', weights_only=False)['ae'])
    ae.eval().requires_grad_(False)
    with torch.no_grad():
        x_np = ((ref_world_features - train_mean) / train_std).astype(np.float32)
        for i, n in enumerate(ref_lengths):
            x_np[i, int(n):] = 0.0
        x = torch.as_tensor(x_np, device=dev, dtype=torch.float32)
        z = ae.encode(x)
        ae_features = (ae.decode(z).cpu().numpy() * train_std + train_mean)

    references = {}
    for name, feat in [('recorded', ref_world_features), ('ae_reconstruction', ae_features)]:
        references[name] = [score_motion(feat[i], int(ref_lengths[i])) for i in range(len(items))]

    all_results = {}
    for cfg in ['mar1_cfg1', 'mar1_cfg4.5', 'mar18_cfg1', 'mar18_cfg4.5']:
        gd = PILOT / 'generation_eval' / cfg / 'generations'
        result = {}
        for path in sorted(gd.glob('*.npz')):
            if path.name.endswith('_latents.npz'):
                continue
            tag = path.stem
            d = np.load(path, allow_pickle=False)
            feats = d['train_normalized_motions'] * train_std + train_mean
            rows = []
            for i, item in enumerate(items):
                row = {'motion_id': item['motion_id'], 'category': item['category'], 'panel_index': int(item['panel_index'])}
                row.update(score_motion(feats[i], int(ref_lengths[i])))
                rows.append(row)
            result[tag] = rows
        all_results[cfg] = result

    summaries = {}
    for cfg, models in all_results.items():
        summaries[cfg] = {}
        for tag, rows in models.items():
            summaries[cfg][tag] = {
                metric: robust([r[metric]['median'] if isinstance(r[metric], dict) else r[metric] for r in rows])
                for metric in ['signed_clearance_mm', 'penetration_fraction', 'penetration_fraction_gt_5mm',
                               'root_horizontal_speed_cm_s', 'foot_horizontal_speed_cm_s',
                               'foot_vertical_speed_cm_s', 'high_frequency_foot_position_rms_cm',
                               'root_foot_cancellation_efficiency', 'root_velocity_energy_m2_s2',
                               'root_relative_foot_velocity_energy_m2_s2', 'world_foot_velocity_energy_m2_s2',
                               'root_net_displacement_cm', 'root_relative_pose_amplitude_rms_cm',
                               'joint_acceleration_rms_m_s2']
            }
            for category in ['walking', 'stationary', 'running', 'jumping', 'dancing']:
                sub = [r for r in rows if r['category'] == category]
                if sub:
                    summaries[cfg][tag][f'category_{category}_root_speed_cm_s'] = robust([r['root_horizontal_speed_cm_s']['median'] for r in sub])
                    summaries[cfg][tag][f'category_{category}_foot_speed_cm_s'] = robust([r['foot_horizontal_speed_cm_s']['median'] for r in sub])
            summaries[cfg][tag]['proximity_sensitivity'] = {
                th: {
                    'coverage': robust([r['ground_proximity_sensitivity'][th]['frame_transition_coverage'] for r in rows]),
                    'near_plane_speed_cm_s': robust([r['ground_proximity_sensitivity'][th]['near_plane_horizontal_speed_cm_s']['median'] for r in rows]),
                    'episode_net_displacement_cm': robust([r['ground_proximity_sensitivity'][th]['episode_net_displacement_cm']['median'] for r in rows]),
                } for th in [f'{x}mm' for x in THRESHOLDS_MM]
            }

    comparisons = {}
    for cfg, models in all_results.items():
        base_key = 'baseline_101000_ema_mardm'
        for tag, rows in models.items():
            if tag == base_key:
                continue
            comparisons[f'{cfg}:{tag}-baseline-EMA'] = {
                key: bootstrap_delta(
                    [{'motion_id': r['motion_id'], key: (r[key]['median'] if isinstance(r[key], dict) else r[key])} for r in rows],
                    [{'motion_id': r['motion_id'], key: (r[key]['median'] if isinstance(r[key], dict) else r[key])} for r in models[base_key]],
                    key,
                ) for key in ['penetration_fraction', 'penetration_fraction_gt_5mm', 'root_horizontal_speed_cm_s',
                              'foot_horizontal_speed_cm_s', 'foot_vertical_speed_cm_s', 'high_frequency_foot_position_rms_cm',
                              'root_foot_cancellation_efficiency', 'root_velocity_energy_m2_s2',
                              'root_relative_foot_velocity_energy_m2_s2', 'world_foot_velocity_energy_m2_s2',
                              'root_net_displacement_cm', 'root_relative_pose_amplitude_rms_cm',
                              'joint_acceleration_rms_m_s2']
            }

    out = {'coordinate_convention': 'HumanML3D RIC world coordinates, metres, Y-up; support plane y=0, 20 Hz',
           'notes': ['B6-independent skeletal joint-center geometry; heel/PAD/TOE_TIP surface geometry is not available here.',
                     'Ground proximity is a threshold sensitivity proxy, never verified load-bearing contact.',
                     'Root/relative-foot decomposition uses measured world-space velocities; algebraic identity residual is reported per motion.',
                     'Recorded and frozen-AE reconstruction distributions use the exact matched 64-item reference panel.'],
           'thresholds_mm': THRESHOLDS_MM, 'references': references,
           'per_motion': all_results, 'summary': summaries, 'paired_bootstrap_vs_baseline_ema': comparisons}
    dst = PILOT / 'generation_eval' / 'stage6_geometric_metrics.json'
    dst.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(dst), 'configurations': list(all_results), 'model_tags': list(next(iter(all_results.values())).keys())}, indent=2))


if __name__ == '__main__':
    main()
