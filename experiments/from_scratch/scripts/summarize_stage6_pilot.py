#!/usr/bin/env python3
"""Aggregate matched Stage 6 logs, per-motion bootstrap contrasts, and update size."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
PILOT = Path('/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6')


def src_id(s):
    return re.sub(r'^M', '', str(s))


def cluster_boot(a, b, key, n_boot=5000, seed=20481208):
    pairs = []
    for ra, rb in zip(a, b):
        va, vb = ra.get(key), rb.get(key)
        if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb):
            pairs.append((src_id(ra['motion_id']), float(va) - float(vb)))
    ids = sorted({m for m, _ in pairs})
    if not ids:
        return {'n': 0}
    by = {m: [d for mid, d in pairs if mid == m] for m in ids}
    delta = float(np.mean([d for _, d in pairs]))
    rng = np.random.default_rng(seed)
    boot = [np.mean([d for m in rng.choice(ids, len(ids), replace=True) for d in by[m]]) for _ in range(n_boot)]
    return {'mean_delta': delta, 'ci95': np.percentile(boot, [2.5, 97.5]).tolist(),
            'n_motion_rows': len(pairs), 'n_source_clusters': len(ids)}


def movement_delta(a, b, key, cfg, n_boot=5000):
    # Every list is in the fixed panel order; the bootstrap unit is the source ID.
    return cluster_boot(a, b, key, n_boot=n_boot, seed=3407 + sum(map(ord, cfg + key)))


def weight_delta(base, model, name_key):
    sq = 0.0; base_sq = 0.0; n = 0; groups = {}
    for k, v in model.items():
        if k not in base or not torch.is_floating_point(v):
            continue
        dv = v.detach().cpu().float() - base[k].detach().cpu().float()
        a = float(dv.double().square().sum()); b = float(base[k].detach().cpu().double().square().sum())
        sq += a; base_sq += b; n += v.numel()
        if k.startswith('Transformer') or '.Transformer.' in k or k.startswith('transformer'):
            g = 'Transformer'
        elif 'DiffMLPs' in k or 'diffusion' in k.lower():
            g = 'DiffMLP'
        elif 'out' in k.lower() or 'final' in k.lower():
            g = 'prediction_output'
        else:
            g = 'other'
        groups[g] = groups.get(g, 0.0) + a
    return {'parameter_count': n, 'delta_l2': float(np.sqrt(sq)),
            'relative_l2_to_start': float(np.sqrt(sq) / max(np.sqrt(base_sq), 1e-30)),
            'group_delta_l2': {k: float(np.sqrt(v)) for k, v in groups.items()}}


def main():
    metrics = {
        'contact_motion_speed_cm_s': 'B6 posterior-weighted support-point speed',
        'ep_net_disp_cm': 'mean B6 posterior-thresholded episode net displacement',
        'ep_fast_jitter_rms_cm': 'mean B6 posterior-thresholded high-frequency episode residual',
        'coverage_fraction': 'B6 contact coverage',
        'ep_duration_s': 'B6 posterior-thresholded episode duration',
        'root_speed_cm_s': 'root horizontal speed',
        'swing_speed_cm_s': 'B6-inferred airborne swing-foot speed',
        'fixed_floor_positive_separation_mm': 'B6 support-point clearance',
        'penetration_gt1mm': 'B6 support geometry penetration frequency >1mm',
        'penetration_gt5mm': 'B6 support geometry penetration frequency >5mm',
        'penetration_mean_mm': 'B6 support geometry penetration depth',
    }
    training = {}
    for arm in 'ABCD':
        d = PILOT / f'arm_{arm}'
        cfg = json.loads((d / 'config.json').read_text())
        train = [json.loads(x) for x in (d / 'train.jsonl').read_text().splitlines() if x.strip()]
        val = [json.loads(x) for x in (d / 'validation.jsonl').read_text().splitlines() if x.strip()]
        training[arm] = {'resolved_config': cfg, 'updates': 300,
                         'train_loss_mean_window_means': float(np.mean([x['train_loss_mean50'] for x in train])),
                         'grad_norm_mean_window_means': float(np.mean([x['grad_norm_mean50'] for x in train])),
                         'grad_norm_p95_window_means': float(np.percentile([x['grad_norm_mean50'] for x in train], 95)),
                         'updates_per_second_mean': float(np.mean([x['updates_per_sec'] for x in train])),
                         'peak_gpu_memory_gb': float(max(x['gpu_memory_peak_bytes'] for x in train) / 1e9),
                         'validation_vlb_at_101112': val[-1] if val else None,
                         'complete': json.loads((d / 'status.json').read_text())['step'] == 101300}

    stream_checks = {}
    for file in ['sample_stream.sha256', 'stochastic_stream.sha256']:
        streams = {a: (PILOT / f'arm_{a}' / file).read_text().splitlines() for a in 'ABCD'}
        stream_checks[file] = {'line_counts': {a: len(v) for a, v in streams.items()},
                               'matches': {f'{a}=={b}': streams[a] == streams[b] for a,b in [('A','B'),('A','C'),('A','D'),('B','D'),('C','D')]}}
    stream_checks['interpretation'] = ('sample_stream hashes cover ordered records/captions/lengths/crops and match for every update. '
                                       'stochastic_stream hashes also include deterministic B6 teacher geometry/episodes, so A/C and B/D are the relevant exact comparisons; '
                                       'cross-pair timestep/mask/noise draws are generated from restored common RNG states, with CPU teacher RNG isolated.')

    results = {}
    pairwise = {}
    quality = {}
    for cfg in ['mar1_cfg1', 'mar1_cfg4.5', 'mar18_cfg1', 'mar18_cfg4.5']:
        folder = PILOT / 'generation_eval' / cfg
        s = json.loads((folder / 'phase6_eval_summary.json').read_text())
        pm = json.loads((folder / 'phase6_per_motion.json').read_text())
        results[cfg] = s['summaries']
        quality[cfg] = {tag: val['quality'] for tag, val in s['summaries'].items()}
        arms = {x: pm[f'{x}_101300_ema_mardm'] for x in 'ABCD'}
        baseline = pm['baseline_101000_ema_mardm']
        pairwise[cfg] = {}
        for x, y in [('A','baseline'),('B','baseline'),('C','baseline'),('D','baseline'),
                     ('B','A'),('C','A'),('D','B'),('D','C')]:
            left = arms[x] if x != 'baseline' else baseline
            right = arms[y] if y != 'baseline' else baseline
            pairwise[cfg][f'{x}-{y}'] = {k: movement_delta(left, right, k, cfg) for k in metrics}

    # Export raw and EMA cumulative update magnitudes relative to the shared start.
    start = torch.load('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar', map_location='cpu', weights_only=False)
    update_magnitudes = {}
    for arm in 'ABCD':
        ck = torch.load(PILOT / f'arm_{arm}/latest.tar', map_location='cpu', weights_only=False)
        update_magnitudes[arm] = {
            'raw': weight_delta(start['mardm'], ck['mardm'], 'mardm'),
            'ema': weight_delta(start['ema_mardm'], ck['ema_mardm'], 'ema_mardm'),
        }
        del ck

    out = {'training': training, 'stream_reproducibility': stream_checks,
           'motion_quality_global_metrics': quality,
           'motion_quality_and_physics_summaries': results,
           'paired_motion_bootstrap': pairwise,
           'cumulative_parameter_update_magnitude': update_magnitudes,
           'metric_definitions': metrics,
           'limitations': ['one 300-update continuation seed', '64-motion diagnostic panel; FID is screening-scale',
                           'all arms fork from the same C-directory 101k checkpoint whose historical runtime objective is not recorded',
                           'EMA decay 0.9999 gives only small changes over 300 updates; raw/EMA both reported']}
    dst = PILOT / 'stage6_summary.json'
    dst.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(dst), 'training_grad_norm_mean': {a: training[a]['grad_norm_mean_window_means'] for a in 'ABCD'},
                      'raw_update_relative_l2': {a: update_magnitudes[a]['raw']['relative_l2_to_start'] for a in 'ABCD'}}, indent=2))


if __name__ == '__main__':
    main()
