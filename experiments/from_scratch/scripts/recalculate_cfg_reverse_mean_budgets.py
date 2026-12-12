#!/usr/bin/env python3
"""Offline reanalysis of saved stage CFG displacement with DDPM mean coefficient.

No generation occurs here. Stage sums remain aggregate over selected tokens; the
script explicitly retains those counts and reports both total and per-token views.
"""
import gzip, json
from pathlib import Path

import numpy as np
from diffusions.diffusion import create_diffusion

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / 'experiments/from_scratch/diagnostics/cfg_scheduling/results/generation_manifest.json'
METRICS = ROOT / 'experiments/from_scratch/diagnostics/cfg_scheduling/results/metrics_per_motion.json.gz'
OUT = ROOT / 'experiments/from_scratch/diagnostics/cfg_causal_intervention/corrected_budget_reanalysis.json'


def mean_or_none(values):
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(x.mean()) if x.size else None


def source_cluster_mean(physical, metric):
    clusters = {}
    for item in physical:
        value = item
        for part in metric.split('.'):
            if isinstance(value,dict): value=value.get(part)
            else: value=None;break
        if value is None or not np.isfinite(value):
            continue
        motion_id = str(item['motion_id'])
        cluster = motion_id.split('_')[-1].lstrip('M')
        clusters.setdefault(cluster, []).append(float(value))
    return mean_or_none([np.mean(values) for values in clusters.values()])


def main():
    manifest = json.loads(MANIFEST.read_text())
    metric_cache = json.loads(gzip.decompress(METRICS.read_bytes()))
    panel_rows=json.loads(Path(manifest['panel_path']).read_text())
    valid_tokens=sum(int(row['frames'])//4 for row in panel_rows)
    diffusion = create_diffusion('50', noise_schedule='cosine', predict_xstart=True)
    coef_t = np.asarray(diffusion.posterior_mean_coef1, dtype=np.float64)
    assert len(coef_t) == 50
    assert abs(coef_t[-1] - 0.03113283632546369) < 1e-12
    assert abs(coef_t[0] - 1.0) < 1e-12

    rows, by_cell = [], {}
    for cell in manifest['cells']:
        budget = cell.get('guidance_budget')
        if budget is None:
            continue
        stages = []
        total_old = total_corrected = total_nominal_grid = total_nominal_token = 0.0
        count_total = 0
        corrected_intervals = {'highest_noise_third': 0.0, 'middle_third': 0.0, 'lowest_noise_third': 0.0}
        old_intervals = dict.fromkeys(corrected_intervals, 0.0)
        corrected_by_mar = np.zeros(18, dtype=np.float64)
        old_by_mar = np.zeros(18, dtype=np.float64)
        count_by_mar = np.zeros(18, dtype=np.int64)
        for s in budget['stages']:
            r, k = int(s['reverse_index']), int(s['mar_index'])
            # reverse_index 0 is the highest-noise transition, corresponding to t=49.
            a = float(coef_t[49-r])
            old = float(s['additional_cfg_displacement_sum'])
            nominal=(float(s['scale'])-1.0)
            total_nominal_grid += nominal
            total_nominal_token += nominal*int(s['selected_tokens'])
            corrected = a * old
            interval = ('highest_noise_third' if r < 17 else
                        'middle_third' if r < 33 else 'lowest_noise_third')
            stages.append({**s, 'a_t': a, 'original_budget': old,
                           'reverse_mean_budget': corrected,
                           'mean_original_per_selected_token': old / max(1, int(s['selected_tokens'])),
                           'mean_reverse_mean_per_selected_token': corrected / max(1, int(s['selected_tokens'])),
                           'interval': interval})
            total_old += old; total_corrected += corrected
            count_total += int(s['selected_tokens'])
            old_intervals[interval] += old; corrected_intervals[interval] += corrected
            old_by_mar[k] += old; corrected_by_mar[k] += corrected
            count_by_mar[k] += int(s['selected_tokens'])
        key = f"{cell['model']}|{cell['label']}|seed{cell['seed']}"
        physical = metric_cache.get(key, {}).get('physical', [])
        physical_metrics = {}
        metric_names = ('phase8d.contact_motion_speed_cm_s','phase8d.coverage_fraction',
                        'contact_low_frequency_drift_cm_s', 'contact_high_frequency_jitter_cm',
                        'all_grounded_horizontal_speed_mps', 'near_plane_penetration_gt5mm_fraction',
                        'near_plane.20mm.horizontal_speed_mps','grounded_geometry.grounded_weighted_below_5mm_fraction',
                        'contact_episode_net_displacement_cm', 'root_speed_mps', 'swing_foot_speed_mps',
                        'joint_acceleration_mps2', 'airborne_coverage')
        for name in metric_names:
            physical_metrics[name] = source_cluster_mean(physical, name)
        semantic = metric_cache.get(key, {}).get('semantic', {})
        physical_metrics['fid'] = semantic.get('fid')
        physical_metrics['diversity'] = semantic.get('diversity')
        physical_metrics['clip_alignment'] = mean_or_none(semantic.get('per_motion', {}).get('clip_alignment', []))
        row = {'model': cell['model'], 'label': cell['label'], 'schedule': cell.get('schedule'),
               'scale': cell.get('scale'), 'seed': cell['seed'],
               'nominal_grid_budget':total_nominal_grid,
               'nominal_selected_token_budget':total_nominal_token,
               'original_budget': total_old, 'reverse_mean_budget': total_corrected,
               'selected_token_events': count_total,
               'valid_panel_tokens_once':valid_tokens,
               'selected_token_event_resampling_multiplier':count_total/max(valid_tokens,1),
               'original_per_selected_token_event': total_old / max(1, count_total),
               'reverse_mean_per_selected_token_event': total_corrected / max(1, count_total),
               'original_by_reverse_interval': old_intervals,
               'reverse_mean_by_reverse_interval': corrected_intervals,
               'reverse_interval_fraction': {k: v / total_corrected if total_corrected else None
                                             for k, v in corrected_intervals.items()},
               'original_by_mar_iteration': old_by_mar.tolist(),
               'reverse_mean_by_mar_iteration': corrected_by_mar.tolist(),
               'selected_token_events_by_mar_iteration': count_by_mar.tolist(),
               'stage_rows': stages, 'final_metrics': physical_metrics}
        rows.append(row); by_cell[(cell['model'], cell['label'], str(cell['seed']))] = row

    # Exploratory schedule-level correlations: 8 conditions x 2 repeated seeds;
    # summarized per condition below so no motion-level causal interpretation is implied.
    correlations = {}
    for model in ('B_VLB', 'C_VLB_physics'):
        labels = [f'schedule_{s}' for s in manifest['schedules'] if s != 'constant']
        labels += ['schedule_constant']
        model_rows = [r for r in rows if r['model'] == model and r['label'] in labels]
        summaries = []
        for label in labels:
            these = [r for r in model_rows if r['label'] == label]
            if not these: continue
            summaries.append({'label': label,
                              'nominal_grid_budget': mean_or_none([r['nominal_grid_budget'] for r in these]),
                              'nominal_selected_token_budget': mean_or_none([r['nominal_selected_token_budget'] for r in these]),
                              'original_budget': mean_or_none([r['original_budget'] for r in these]),
                              'reverse_mean_budget': mean_or_none([r['reverse_mean_budget'] for r in these]),
                              'final_metrics': {m: mean_or_none([r['final_metrics'].get(m) for r in these])
                                                for m in metric_names + ('fid','diversity','clip_alignment')}})
        corr = {}
        for budget_name in ('nominal_grid_budget','nominal_selected_token_budget','original_budget', 'reverse_mean_budget'):
            for metric in metric_names + ('fid','diversity','clip_alignment'):
                pairs = [(r[budget_name], r['final_metrics'].get(metric)) for r in summaries
                         if r[budget_name] is not None and r['final_metrics'].get(metric) is not None]
                if len(pairs) >= 3:
                    x, y = np.asarray(pairs, dtype=np.float64).T
                    corr[f'{budget_name}__{metric}'] = {
                        'n_conditions': len(pairs), 'pearson_r': float(np.corrcoef(x,y)[0,1]),
                        'spearman_r': float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0,1])}
        correlations[model] = {'condition_means': summaries, 'exploratory_correlations': corr,
                               'warning': 'Only 8 condition means including constant 4.5; schedules alter trajectories and the direction vectors are aggregated. Descriptive association, not causal identification.'}

    out = {'formula': 'Delta_mu_t = posterior_mean_coef1[t] * (w-1) * (z0_cond-z0_uncond)',
           'sampler': '50-step directly-spaced cosine diffusion; reverse_index 0 maps to training-array t=49',
           'a_t': {'reverse_index_0_high_noise': float(coef_t[-1]),
                   'reverse_index_49_low_noise': float(coef_t[0]),
                   'ascending_t': coef_t.tolist()},
           'data_limitations': ['guidance direction norms are saved aggregated across panel tokens at each MAR/DDPM stage',
                                'per-motion and per-seed final metrics exist, but guidance displacement cannot be joined to individual motions',
                                'selected-token counts account for sequence length and repeated MAR resampling only in aggregate',
                                'direction norms and future trajectories vary by schedule; corrected sum is a local absolute displacement proxy'],
           'cells': rows, 'exploratory_condition_correlations': correlations}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print('wrote', OUT, 'cells', len(rows), 'a49', coef_t[-1], 'a0', coef_t[0])


if __name__ == '__main__': main()
