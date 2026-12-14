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


def quality_inventory():
    inventory = []
    metrics_root = ARTIFACT_ROOT / 'metrics'
    for folder in ['quality_step100', 'quality_step300', 'quality_step1000']:
        d = metrics_root / folder
        if not d.exists():
            continue
        for path in sorted(d.glob('*_quality_per_motion.csv')):
            stem = path.name[:-len('_quality_per_motion.csv')]
            match = re.match(r'(?P<arm>base|T0|T1)_step(?P<step>\d+)_(?P<weight>raw|ema)_mar(?P<mar>\d+)_cfg(?P<cfg>[\d.]+)_seed(?P<seed>\d+)_n(?P<n>\d+)', stem)
            if not match:
                continue
            meta = match.groupdict()
            rows = read_rows(path)
            meta.update({'step': int(meta['step']), 'mar': int(meta['mar']), 'cfg': float(meta['cfg']),
                         'seed': str(meta['seed']), 'n': int(meta['n']), 'file': str(path), 'rows': rows})
            for row in rows:
                row.setdefault('seed', meta['seed'])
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
                                                         if r.get(metric) is not None and r.get(metric, '') not in ('', 'None')]))
                                for metric in METRICS
                                if any(r.get(metric) is not None and r.get(metric, '') not in ('', 'None') for r in rows)}})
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

    # Per-motion semantic contrasts retain motion and seed pairing. FID is
    # distribution-level and stays in quality_summary.json.
    qinv = quality_inventory()
    qconditions = {}
    for item in qinv:
        key = (item['step'], item['arm'], item['weight'], item['mar'], item['cfg'])
        qconditions.setdefault(key, []).extend(item['rows'])
    qmetrics = ['r_precision_top1', 'r_precision_top2', 'r_precision_top3',
                'matching_distance', 'clip_alignment']
    qcontrasts = []
    for step in sorted({k[0] for k in qconditions}):
        for weight in sorted({k[2] for k in qconditions if k[0] == step and k[1] != 'base'}):
            for mar in sorted({k[3] for k in qconditions if k[0] == step}):
                for cfg in sorted({k[4] for k in qconditions if k[0] == step}):
                    for a_arm, b_arm in [('T1', 'T0'), ('T0', 'base'), ('T1', 'base')]:
                        ka = (step, a_arm, weight if a_arm != 'base' else 'raw', mar, cfg)
                        kb = (step, b_arm, weight if b_arm != 'base' else 'raw', mar, cfg)
                        if ka not in qconditions or kb not in qconditions:
                            continue
                        for metric in qmetrics:
                            stat = cluster_bootstrap_diffs(qconditions[ka], qconditions[kb], metric,
                                                           seed=20000 + step + int(cfg * 10) + mar)
                            if stat:
                                qcontrasts.append({'step': step, 'weight': weight, 'mar': mar,
                                                   'cfg': cfg, 'contrast': f'{a_arm}_minus_{b_arm}',
                                                   'metric': metric, **stat})
    if qcontrasts:
        with (out / 'quality_paired_contrasts.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(qcontrasts[0])); writer.writeheader(); writer.writerows(qcontrasts)

    # Point estimate of the baseline MAR=1 to MAR=18 benefit recovered at
    # MAR=1 by each adapter. The denominator is not a paired causal estimate.
    recovery = []
    for step in sorted({k[0] for k in conditions}):
        for weight in ['ema', 'raw']:
            for arm in ['T0', 'T1']:
                for metric in METRICS:
                    keys = [(step, 'base', 'raw', 1, 1.0), (step, 'base', 'raw', 18, 1.0),
                            (step, arm, weight, 1, 1.0)]
                    if not all(k in conditions for k in keys):
                        continue
                    means = [float(np.nanmean([float(r[metric]) for r in conditions[k]
                                               if r.get(metric) is not None and r.get(metric, '') not in ('', 'None')])) for k in keys]
                    denom = means[0] - means[1]
                    recovery.append({'step': step, 'arm': arm, 'weight': weight, 'metric': metric,
                                     'baseline_mar1_mean': means[0], 'baseline_mar18_mean': means[1],
                                     'adapter_mar1_mean': means[2],
                                     'fraction_of_mar_benefit_recovered': (means[0]-means[2])/denom if abs(denom) > 1e-12 else None})
    if recovery:
        with (out / 'mar_benefit_recovery.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(recovery[0])); writer.writeheader(); writer.writerows(recovery)

    # Held-out denoiser summaries and paired contrasts preserve the same
    # validation batch and noise/mask streams across weights and milestones.
    heldout = json.loads((ARTIFACT_ROOT / 'metrics/heldout_denoising/summary.json').read_text())
    context = json.loads((ARTIFACT_ROOT / 'metrics/context_noise/summary.json').read_text())
    cross = json.loads((ARTIFACT_ROOT / 'metrics/cross_token_jacobian/input_token_to_epsilon.json').read_text())
    cross_rows = []
    for arm in ['T0', 'T1']:
        for step in sorted({r['step'] for r in cross['results'] if r['arm'] == arm}):
            for timestep in sorted({r['timestep'] for r in cross['results'] if r['arm'] == arm and r['step'] == step}):
                rows = [r for r in cross['results'] if r['arm'] == arm and r['step'] == step and r['timestep'] == timestep]
                offsets = rows[0]['distance_offsets']
                for j, offset in enumerate(offsets):
                    vals = [r['input_gradient_l2_by_offset'][j] for r in rows
                            if r['input_gradient_l2_by_offset'][j] is not None]
                    if vals:
                        cross_rows.append({'arm': arm, 'step': step, 'timestep': timestep,
                                           'offset': offset, 'mean_jacobian_response_l2': float(np.mean(vals))})
    if cross_rows:
        with (out / 'cross_token_timestep_summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(cross_rows[0])); writer.writeheader(); writer.writerows(cross_rows)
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
                        vals=[float(r[metric]) for r in conditions[key] if r.get(metric) is not None and r.get(metric,'') not in ('','None')]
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
        fig, ax = plt.subplots(figsize=(7, 4))
        for arm, color in [('T0', '#3178b5'), ('T1', '#d77b20')]:
            for distance, style in [(0, '-'), (1, '--'), (2, ':')]:
                rows = [r for r in cross_rows if r['arm'] == arm and r['step'] == 1000
                        and abs(r['offset']) == distance]
                by_t = defaultdict(list)
                for r in rows: by_t[int(r['timestep'])].append(r['mean_jacobian_response_l2'])
                ts = sorted(by_t)
                if ts:
                    ax.plot(ts, [np.mean(by_t[t]) for t in ts], linestyle=style, marker='o',
                            color=color, label=f'{arm}, |offset|={distance}')
        ax.set(xlabel='diffusion timestep', ylabel='input-to-epsilon Jacobian response L2',
               title='Cross-token coupling by noise level (+1,000)')
        ax.grid(alpha=.25); ax.legend(ncol=2, fontsize=8); fig.tight_layout()
        fig.savefig(plots / 'cross_token_by_timestep.png', dpi=150); plt.close(fig)

        # Compare adapter milestones separately under native MAR=1 and MAR=18.
        for metric in ['near_floor_foot_speed_m_s', 'high_frequency_foot_jitter_rms_m',
                       'b6_sticking_weighted_ankle_toe_proxy_speed_m_s']:
            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            for ax, mar in zip(axs, [1, 18]):
                for arm, color in [('base', '#333333'), ('T0', '#3178b5'), ('T1', '#d77b20')]:
                    xs, ys = [], []
                    for s in [100, 300, 1000]:
                        key = (s, arm, 'raw' if arm == 'base' else 'ema', mar, 1.0)
                        if key in conditions:
                            vals = [float(r[metric]) for r in conditions[key] if r.get(metric) is not None and r.get(metric, '') not in ('', 'None')]
                            xs.append(s); ys.append(float(np.mean(vals)))
                    if xs: ax.plot(xs, ys, 'o-', label=arm, color=color)
                ax.set_xscale('log'); ax.set_title(f'MAR={mar}, CFG=1, EMA'); ax.grid(alpha=.25)
                ax.set_xlabel('adapter updates'); ax.set_ylabel(metric.replace('_', ' ')); ax.legend()
            fig.tight_layout(); fig.savefig(plots / f'mar1_mar18_{metric}.png', dpi=150); plt.close(fig)

        # Trace progression: index zero is the noisiest clean estimate.
        trace_path = out / 'traces/trace_physical_metrics.jsonl'
        if trace_path.exists():
            trace_rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
            for metric in ['near_floor_foot_speed_m_s', 'high_frequency_foot_jitter_rms_m',
                           'ground_penetration_fraction']:
                fig, ax = plt.subplots(figsize=(7, 4))
                for arm, weight, color, label in [('base', 'raw', '#333333', 'base'),
                                                   ('T0', 'ema', '#3178b5', 'T0 EMA'),
                                                   ('T1', 'ema', '#d77b20', 'T1 EMA')]:
                    rows = [r for r in trace_rows if r['arm'] == arm and r['weights'] == weight]
                    groups = defaultdict(list)
                    for r in rows:
                        value = r.get(metric)
                        if value is not None and np.isfinite(float(value)):
                            groups[int(r['reverse_index'])].append(float(value))
                    indices = sorted(groups)
                    if indices: ax.plot(indices, [np.mean(groups[i]) for i in indices], label=label, color=color)
                ax.set(xlabel='reverse index (0 = highest noise; 49 = final)', ylabel=metric.replace('_', ' '),
                       title='MAR=1 representative clean-estimate progression')
                ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
                fig.savefig(plots / f'reverse_diffusion_{metric}.png', dpi=150); plt.close(fig)

        # Compare physical metrics with semantic alignment and pose amplitude
        # at step 1,000. Marker shape distinguishes MAR configurations.
        qsummary_path = ARTIFACT_ROOT / 'metrics/quality_step1000/quality_summary.json'
        phys_path = ARTIFACT_ROOT / 'metrics/step1000/summary.json'
        if qsummary_path.exists() and phys_path.exists():
            qsummary = json.loads(qsummary_path.read_text()).get('generations', {})
            psummary = json.loads(phys_path.read_text()).get('archives', {})
            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            for arm, color in [('base', '#333333'), ('T0', '#3178b5'), ('T1', '#d77b20')]:
                for mar in [1, 18]:
                    for seed in [7011, 7012]:
                        weight = 'raw' if arm == 'base' else 'ema'
                        tag = f'{arm}_step1000_{weight}_mar{mar}_cfg1_seed{seed}_n64'
                        if tag not in qsummary or tag not in psummary: continue
                        clip = qsummary[tag]['clip_alignment']
                        speed_stat = psummary[tag].get('near_floor_foot_speed_m_s')
                        if clip is None or speed_stat is None or speed_stat.get('mean') is None: continue
                        speed = speed_stat['mean']
                        amp = psummary[tag]['pose_amplitude_root_relative_rms_m']['mean']
                        axs[0].scatter(clip, speed, color=color, marker='o' if mar == 1 else 's',
                                       label=f'{arm} MAR={mar}' if seed == 7011 else None)
                        axs[1].scatter(amp, speed, color=color, marker='o' if mar == 1 else 's',
                                       label=f'{arm} MAR={mar}' if seed == 7011 else None)
            axs[0].set(xlabel='CLIP alignment', ylabel='near-floor foot speed (m/s)', title='Physical metric vs text alignment')
            axs[1].set(xlabel='root-relative pose amplitude RMS (m)', ylabel='near-floor foot speed (m/s)',
                       title='Physical metric vs motion amplitude')
            for ax in axs: ax.grid(alpha=.25); ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(plots / 'physical_semantic_amplitude.png', dpi=150); plt.close(fig)
    except Exception as e:
        (out / 'plot_error.txt').write_text(repr(e) + '\n')
    print(json.dumps({'generation_rows': len(summary_rows), 'paired_contrasts': len(contrasts),
                      'output': str(out)}))


if __name__ == '__main__':
    main()
