#!/usr/bin/env python3
"""Aggregate paired training, denoising, native-generation and trace results."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import ARTIFACT_ROOT, ROOT


METRICS = [
    'near_floor_foot_speed_m_s', 'high_frequency_foot_jitter_rms_m',
    'b6_sticking_weighted_ankle_toe_proxy_speed_m_s',
    'b6_sticking_weighted_root_foot_cancellation_efficiency',
    'b6_grounded_probability_mean', 'b6_sticking_probability_mean',
    'root_travel_m', 'root_speed_m_s_mean', 'pose_amplitude_root_relative_rms_m',
    'foot_joint_speed_m_s_mean', 'joint_acceleration_m_s2_mean',
    'foot_joint_penetration_below_5mm_fraction', 'near_floor_foot_frame_fraction',
]


def read_rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def cluster_bootstrap_diffs(a, b, metric, n_boot=5000, seed=321):
    left = {(r['motion_id'], r['seed']): r for r in a}
    right = {(r['motion_id'], r['seed']): r for r in b}
    diffs = defaultdict(list)
    for key in left.keys() & right.keys():
        av, bv = left[key].get(metric, ''), right[key].get(metric, '')
        try:
            av, bv = float(av), float(bv)
        except (TypeError, ValueError):
            continue
        if np.isfinite(av) and np.isfinite(bv):
            diffs[key[0]].append(av - bv)
    if not diffs:
        return None
    ids = sorted(diffs)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sampled = rng.choice(ids, len(ids), replace=True)
        values = [v for mid in sampled for v in diffs[mid]]
        boots.append(float(np.mean(values)))
    values = [v for group in diffs.values() for v in group]
    return {'mean_a_minus_b': float(np.mean(values)), 'median_a_minus_b': float(np.median(values)),
            'ci95_motion_cluster_bootstrap': np.percentile(boots, [2.5, 97.5]).tolist(),
            'paired_motion_seeds': len(values), 'motion_clusters': len(diffs)}


def generation_inventory():
    inventory = []
    metrics_root = ARTIFACT_ROOT / 'metrics'
    for folder in ['step100', 'step300', 'step1000']:
        d = metrics_root / folder
        if not d.exists():
            continue
        for path in sorted(d.glob('*_per_motion.csv')):
            m = re.match(r'(.+)_per_motion\.csv$', path.name)
            if not m:
                continue
            stem = m.group(1)
            match = re.match(r'(?P<arm>base|T0|T1)_step(?P<step>\d+)_(?P<weight>raw|ema)_mar(?P<mar>\d+)_cfg(?P<cfg>[\d.]+)_seed(?P<seed>\d+)_n(?P<n>\d+)', stem)
            if not match:
                continue
            meta = match.groupdict()
            rows = read_rows(path)
            meta.update({'step': int(meta['step']), 'mar': int(meta['mar']), 'cfg': float(meta['cfg']),
                         'seed': str(meta['seed']), 'n': int(meta['n']), 'file': str(path), 'rows': rows})
            inventory.append(meta)
    return inventory


def main():
    out = ROOT / 'experiments/temporal_diffusion_head/results'
    out.mkdir(parents=True, exist_ok=True)
    inv = generation_inventory()
    conditions = {}
    for item in inv:
        key = (item['step'], item['arm'], item['weight'], item['mar'], item['cfg'])
        conditions.setdefault(key, []).extend(item['rows'])
    summary_rows, contrasts = [], []
    steps = sorted({k[0] for k in conditions})
    for key, rows in sorted(conditions.items()):
        step, arm, weight, mar, cfg = key
        summary_rows.append({'step': step, 'arm': arm, 'weight': weight, 'mar': mar, 'cfg': cfg,
                             'motions_and_seeds': len(rows),
                             **{metric: float(np.nanmean([float(r[metric]) for r in rows
                                                         if r.get(metric, '') not in ('', 'None')]))
                                for metric in METRICS
                                if any(r.get(metric, '') not in ('', 'None') for r in rows)}})
    contrast_pairs = [('T1', 'T0'), ('T0', 'base'), ('T1', 'base')]
    for step in steps:
        weights = sorted({k[2] for k in conditions if k[0] == step})
        mars = sorted({k[3] for k in conditions if k[0] == step})
        cfgs = sorted({k[4] for k in conditions if k[0] == step})
        for weight in weights:
            for mar in mars:
                for cfg in cfgs:
                    for a_arm, b_arm in contrast_pairs:
                        ka = (step, a_arm, weight if a_arm != 'base' else 'raw', mar, cfg)
                        kb = (step, b_arm, weight if b_arm != 'base' else 'raw', mar, cfg)
                        if ka not in conditions or kb not in conditions:
                            continue
                        for metric in METRICS:
                            stat = cluster_bootstrap_diffs(conditions[ka], conditions[kb], metric,
                                                           seed=10000 + step + int(cfg * 10) + mar)
                            if stat:
                                contrasts.append({'step': step, 'weight': weight, 'mar': mar,
                                                  'cfg': cfg, 'contrast': f'{a_arm}_minus_{b_arm}',
                                                  'metric': metric, **stat})
    with (out / 'native_generation_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0])); writer.writeheader(); writer.writerows(summary_rows)
    with (out / 'native_paired_contrasts.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(contrasts[0])); writer.writeheader(); writer.writerows(contrasts)
    (out / 'generation_manifest.json').write_text(json.dumps([
        {k: v for k, v in item.items() if k != 'rows'} for item in inv], indent=2) + '\n')

    # Held-out denoiser summaries and paired contrasts preserve the same
    # validation batch and noise/mask streams across weights and milestones.
    heldout = json.loads((ARTIFACT_ROOT / 'metrics/heldout_denoising/summary.json').read_text())
    context = json.loads((ARTIFACT_ROOT / 'metrics/context_noise/summary.json').read_text())
    cross = json.loads((ARTIFACT_ROOT / 'metrics/cross_token_jacobian/input_token_to_epsilon.json').read_text())
    quality = {}
    for folder in ['quality_step100', 'quality_step300', 'quality_step1000']:
        p = ARTIFACT_ROOT / 'metrics' / folder / 'quality_summary.json'
        if p.exists():
            quality[folder] = json.loads(p.read_text())
    (out / 'mechanistic_summary.json').write_text(json.dumps({
        'heldout_denoising': heldout,
        'context_noise_factorial': context,
        'cross_token_jacobian': cross,
        'quality': quality,
    }, indent=2) + '\n')

    # Compact learning curves: per-update objective and adapter magnitude.
    train_log = [json.loads(line) for line in (out / 'training.jsonl').read_text().splitlines() if line.strip()]
    curve_rows = []
    for r in train_log:
        for arm in ['T0', 'T1']:
            p = r['pair'][arm]
            curve_rows.append({'step': r['step'], 'arm': arm, 'loss': p['loss'],
                               'gradient_norm': p['grad_norm'], 'parameter_norm': p['parameter_norm'],
                               'adapter_output_ratio': p['adapter_to_epsilon_ratio'],
                               'elapsed_seconds': r['elapsed_seconds'],
                               'gpu_peak_memory_mb': r['gpu_peak_memory_mb']})
    with (out / 'training_curves.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0])); writer.writeheader(); writer.writerows(curve_rows)

    try:
        import matplotlib.pyplot as plt
        plots = out / 'plots'; plots.mkdir(exist_ok=True)
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.7))
        for arm, color in [('T0', '#3178b5'), ('T1', '#d77b20')]:
            rows = [r for r in curve_rows if r['arm'] == arm]
            axs[0].plot([r['step'] for r in rows], [r['loss'] for r in rows], label=arm, color=color, alpha=.85)
            axs[1].plot([r['step'] for r in rows], [r['gradient_norm'] for r in rows], label=arm, color=color)
            axs[2].plot([r['step'] for r in rows], [r['adapter_output_ratio'] for r in rows], label=arm, color=color)
        axs[0].set(title='Paired training epsilon MSE', xlabel='update', ylabel='MSE')
        axs[1].set(title='Adapter gradient norm', xlabel='update', ylabel='L2')
        axs[2].set(title='Adapter / base epsilon RMS', xlabel='update', ylabel='ratio')
        for ax in axs: ax.grid(alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(plots / 'training_curves.png', dpi=150); plt.close(fig)

        # Primary native MAR=1, CFG=1 physical metrics by milestone.
        for metric in ['near_floor_foot_speed_m_s', 'high_frequency_foot_jitter_rms_m',
                       'b6_sticking_weighted_ankle_toe_proxy_speed_m_s']:
            fig, ax = plt.subplots(figsize=(6, 4))
            for arm, color in [('base', '#333333'), ('T0', '#3178b5'), ('T1', '#d77b20')]:
                xs, ys = [], []
                for s in [100, 300, 1000]:
                    if arm == 'base': weight='raw'
                    else: weight='ema'
                    key=(s,arm,weight,1,1.0)
                    if key in conditions:
                        vals=[float(r[metric]) for r in conditions[key] if r.get(metric,'') not in ('','None')]
                        xs.append(s); ys.append(float(np.mean(vals)))
                if xs: ax.plot(xs,ys,'o-',label=f'{arm} ({"EMA" if arm!="base" else "base"})',color=color)
            ax.set(xlabel='adapter optimizer updates', ylabel=metric, title=metric.replace('_',' '))
            ax.set_xscale('log'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
            fig.savefig(plots / f'primary_{metric}.png', dpi=150); plt.close(fig)

        # Denoiser Jacobian interaction magnitude versus offset at the final step.
        fig, ax = plt.subplots(figsize=(6, 4))
        for arm, color in [('T0', '#3178b5'), ('T1', '#d77b20')]:
            rows = [r for r in cross['results'] if r['arm']==arm and r['step']==1000]
            offsets = rows[0]['distance_offsets']
            means=[]
            for j,o in enumerate(offsets):
                v=[r['input_gradient_l2_by_offset'][j] for r in rows if r['input_gradient_l2_by_offset'][j] is not None]
                means.append(float(np.mean(v)))
            ax.plot(offsets,means,'o-',label=arm,color=color)
        ax.set(xlabel='input token offset from output token',ylabel='Jacobian-vector response L2',
               title='Learned cross-token denoiser coupling (+1,000)')
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(plots/'cross_token_jacobian.png',dpi=150); plt.close(fig)
    except Exception as e:
        (out / 'plot_error.txt').write_text(repr(e) + '\n')
    print(json.dumps({'generation_rows': len(summary_rows), 'paired_contrasts': len(contrasts),
                      'output': str(out)}))


if __name__ == '__main__':
    main()
