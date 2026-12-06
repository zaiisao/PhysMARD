#!/usr/bin/env python3
"""Physical-coordinate diagnostics for saved validation generations only."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.motion_process import recover_from_ric

DATA = Path('/disk4/jaehoon/HumanML3D')
REFERENCE = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')


def summary(v):
    a = np.asarray(v, dtype=np.float64)
    return {'mean': float(np.mean(a)), 'median': float(np.median(a)),
            'p90': float(np.percentile(a, 90)), 'p95': float(np.percentile(a, 95)),
            'max': float(np.max(a))}


def recover(feature):
    with torch.no_grad():
        return recover_from_ric(torch.from_numpy(feature.astype(np.float32))[None], 22)[0].numpy()


def motion_metrics(features, nframes):
    pos = recover(features[:nframes])
    # HumanML3D T2M joint indices: 7/8 are ankle joint centers; 10/11 are
    # distal foot joint centers. These are skeletal points, not plantar geometry.
    feet = pos[:, [7, 8, 10, 11], :]
    y = feet[..., 1]
    penetration = np.maximum(-y, 0.0)
    dt = 1.0 / 20.0
    vel = np.diff(feet, axis=0) / dt if nframes > 1 else np.zeros((0, 4, 3))
    root = pos[:, 0]
    root_vel = np.diff(root, axis=0) / dt if nframes > 1 else np.zeros((0, 3))
    # Geometric-only candidate interval: a low distal foot joint with little
    # vertical velocity. This is a heuristic proxy, never a contact label.
    distal_y = pos[:, [10, 11], 1]
    if nframes > 1:
        distal_v = np.diff(pos[:, [10, 11]], axis=0) / dt
        low = distal_y[1:] < 0.08
        slow_vertical = np.abs(distal_v[..., 1]) < 0.10
        candidate = low & slow_vertical
        horizontal_speed = np.linalg.norm(distal_v[..., [0, 2]], axis=-1)
        skating = horizontal_speed[candidate]
    else:
        candidate = np.zeros((0, 2), dtype=bool); skating = np.array([])
    # Heights are measured against the HumanML3D floor-aligned y=0 plane.
    ankle_y = pos[:, [7, 8], 1]
    both_distal_clear = np.all(distal_y > 0.10, axis=1)
    rel = pos[:, 1:] - root[:, None, :]
    body_amp = np.linalg.norm(rel, axis=-1)
    foot_rel = pos[:, [10, 11]] - root[:, None, :]
    root_speed = np.linalg.norm(root_vel[:, [0, 2]], axis=-1)
    metrics = {
        'joint_center_penetration_rate_any_ankle_or_distal_foot': float(np.mean(y < 0)),
        'joint_center_penetration_rate_ankle': float(np.mean(ankle_y < 0)),
        'joint_center_penetration_depth_m': summary(penetration[penetration > 0] if np.any(penetration > 0) else [0.0]),
        'joint_center_penetration_threshold_rate': {f'>{mm}mm': float(np.mean(penetration > mm/1000)) for mm in [1, 5, 10, 20]},
        'ankle_height_m': summary(ankle_y.ravel()),
        'distal_foot_joint_height_m': summary(distal_y.ravel()),
        'near_floor_distal_foot_fraction_y_le_50mm': float(np.mean(distal_y <= 0.05)),
        'both_distal_foot_joints_clearance_proxy_fraction_y_gt_100mm': float(np.mean(both_distal_clear)),
        'root_horizontal_speed_m_s': summary(root_speed if len(root_speed) else [0.0]),
        'root_horizontal_path_m': float(np.sum(np.linalg.norm(np.diff(root[:, [0, 2]], axis=0), axis=-1))),
        'root_vertical_displacement_range_m': float(np.ptp(root[:, 1])),
        'body_joint_radius_from_root_m': summary(body_amp.ravel()),
        'distal_foot_radius_from_root_m': summary(np.linalg.norm(foot_rel, axis=-1).ravel()),
        'geometric_low_and_slow_candidate_fraction': float(np.mean(candidate)) if candidate.size else 0.0,
        'candidate_distal_foot_horizontal_speed_m_s': summary(skating if skating.size else [0.0]),
        'candidate_definition': 'distal joint (10/11) y<0.08m and |vertical speed|<0.10m/s; heuristic only',
        'airborne_definition': 'both distal foot joint centers (10/11) y>0.10m; clearance proxy only, not inferred contact state',
        'coordinate_convention': 'HumanML3D recovered RIC, Y-up, floor-aligned y=0, 20Hz',
    }
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--reference-only', action='store_true')
    args = p.parse_args()
    panel_path = ROOT/'experiments/from_scratch/manifests/dev_panel_256.json'
    panel = json.loads(panel_path.read_text())['items']
    n = len(panel)
    ref = np.load(REFERENCE)
    frames = ref['lengths'].astype(int)
    eval_mean = np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
    ref_features = ref['normalized_motions'] * eval_std + eval_mean
    ref_rows = [motion_metrics(ref_features[i], int(frames[i])) for i in range(n)]
    if args.reference_only:
        pred_rows = None
        pred_name = None
    else:
        archive = np.load(ROOT/f'experiments/from_scratch/generations/{args.name}/generated_dev_panel_256.npz')
        if len(archive['lengths']) != n or not np.array_equal(archive['lengths'], frames):
            raise ValueError('generated array does not match the fixed validation panel')
        train_mean = np.load(DATA/'Mean.npy'); train_std = np.load(DATA/'Std.npy')
        gen_features = archive['train_normalized_motions'] * train_std + train_mean
        # Assert that evaluator normalization maps back to the same recovered features.
        eval_roundtrip = archive['normalized_motions'] * eval_std + eval_mean
        max_delta = float(max(np.max(np.abs(gen_features[i, :int(frames[i])] - eval_roundtrip[i, :int(frames[i])]))
                              for i in range(n)))
        if max_delta > 2e-4:
            raise ValueError(f'coordinate recovery paths differ ({max_delta:g})')
        pred_rows = [motion_metrics(gen_features[i], int(frames[i])) for i in range(n)]
        pred_name = args.name
    out = ROOT/'experiments/from_scratch/generations'/((pred_name or 'reference_panel') if pred_rows is not None else 'reference_panel')
    out.mkdir(parents=True, exist_ok=True)
    per = []
    for i, r in enumerate(panel):
        rec = {'panel_index': int(r['panel_index']), 'motion_id': r['motion_id'], 'category': r['category'],
               'length': int(frames[i]), 'reference': ref_rows[i]}
        if pred_rows is not None:
            rec['generated'] = pred_rows[i]
        per.append(rec)
    (out/f'{args.name if pred_rows is not None else "reference"}_physical_per_item.json').write_text(json.dumps(per, indent=2)+'\n')
    metrics = ['joint_center_penetration_rate_any_ankle_or_distal_foot', 'near_floor_distal_foot_fraction_y_le_50mm',
               'both_distal_foot_joints_clearance_proxy_fraction_y_gt_100mm', 'root_horizontal_speed_m_s',
               'root_horizontal_path_m', 'root_vertical_displacement_range_m', 'body_joint_radius_from_root_m',
               'distal_foot_radius_from_root_m', 'geometric_low_and_slow_candidate_fraction']
    agg = {'panel_sha256': __import__('hashlib').sha256(panel_path.read_bytes()).hexdigest(),
           'reference_file': str(REFERENCE), 'reference_split': 'HumanML3D validation only',
           'metrics_are_joint_center_or_geometric_proxies': True,
           'reference': {m: summary([x[m] if isinstance(x[m], (float, int)) else x[m]['mean'] for x in ref_rows]) for m in metrics}}
    if pred_rows is not None:
        agg['generated'] = {m: summary([x[m] if isinstance(x[m], (float, int)) else x[m]['mean'] for x in pred_rows]) for m in metrics}
        agg['paired_motion_differences_generated_minus_reference'] = {
            m: summary([(pred_rows[i][m] if isinstance(pred_rows[i][m], (float, int)) else pred_rows[i][m]['mean']) -
                        (ref_rows[i][m] if isinstance(ref_rows[i][m], (float, int)) else ref_rows[i][m]['mean']) for i in range(n)])
            for m in metrics}
        agg['feature_coordinate_roundtrip_max_abs'] = max_delta
    (out/f'{args.name if pred_rows is not None else "reference"}_physical_metrics.json').write_text(json.dumps(agg, indent=2)+'\n')
    print(json.dumps(agg, indent=2))


if __name__ == '__main__':
    main()
