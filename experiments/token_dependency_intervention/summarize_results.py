#!/usr/bin/env python3
"""Caption-paired summaries, stratified bootstrap CIs, and gap recovery."""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

LOWER_BETTER = {
    'high_frequency_foot_jitter_rms_m', 'near_floor_foot_speed_m_s',
    'near_ground_lag4_displacement_m', 'sustained_near_ground_displacement_m',
    'b6_sticking_weighted_ankle_toe_proxy_speed_m_s', 'b6_sticking_episode_drift_m',
    'b6_sliding_probability_mean', 'b6_contact_transition_mass',
    'ground_penetration_fraction', 'ground_penetration_depth_m',
}
HIGHER_BETTER = {'b6_sticking_weighted_root_foot_cancellation_efficiency', 'clip_alignment'}
METRICS = sorted(LOWER_BETTER | HIGHER_BETTER | {
    'root_travel_m', 'root_speed_m_s_mean', 'foot_joint_speed_m_s_mean',
    'near_floor_foot_frame_fraction', 'pose_amplitude_root_relative_rms_m',
    'swing_foot_speed_m_s', 'b6_grounded_probability_mean',
    'b6_sticking_probability_mean', 'root_velocity_energy_m2_s2',
    'relative_support_velocity_energy_m2_s2', 'world_support_velocity_energy_m2_s2',
    'root_relative_velocity_cross_term_m2_s2', 'within_caption_diversity',
})


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def stratified_bootstrap(values_by_caption, categories, n_boot=5000, seed=321):
    ids = sorted(values_by_caption)
    if not ids:
        return {'mean': None, 'median': None, 'ci95': [None, None], 'captions': 0}
    vals = np.asarray([values_by_caption[i] for i in ids], float)
    mean = float(vals.mean())
    rng = np.random.default_rng(seed)
    by_cat = defaultdict(list)
    id_to_col = {i: j for j, i in enumerate(ids)}
    for i in ids:
        by_cat[categories[i]].append(i)
    # Draw all category-stratified resamples in vectorized arrays. Each caption
    # is the bootstrap unit; repeated source rows are not treated as independent.
    sample_cols = []
    for members in by_cat.values():
        cols = np.asarray([id_to_col[i] for i in members], dtype=np.int64)
        sample_cols.append(rng.choice(cols, size=(n_boot, len(cols)), replace=True))
    boot_index = np.concatenate(sample_cols, axis=1)
    samples = vals[boot_index].mean(axis=1)
    return {'mean': mean, 'median': float(np.median(vals)),
            'ci95': np.quantile(samples, [.025, .975]).tolist(), 'captions': len(ids),
            'bootstrap': n_boot, 'seed': seed}


def summarize(rows, diversity):
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    categories = {}
    for r in rows:
        ci = int(r['caption_index']); cat = r['category']; categories[ci] = cat
        cond = r['condition']
        for metric in METRICS:
            try: val = float(r[metric])
            except (KeyError, ValueError, TypeError): continue
            if np.isfinite(val): grouped[cond][metric][ci].append(val)
        dkey = f'{ci}:{cond}'
        if dkey in diversity:
            grouped[cond]['within_caption_diversity'][ci].append(float(diversity[dkey]))
    caption_means = {
        cond: {metric: {ci: float(np.mean(v)) for ci, v in cap.items()}
               for metric, cap in metrics.items()}
        for cond, metrics in grouped.items()
    }
    return caption_means, categories


def contrast_stats(caption_means, categories, candidate, reference, metric, seed):
    a = caption_means.get(candidate, {}).get(metric, {})
    b = caption_means.get(reference, {}).get(metric, {})
    ids = sorted(set(a) & set(b))
    diffs = {i: a[i] - b[i] for i in ids}
    return stratified_bootstrap(diffs, categories, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('/disk4/jaehoon/MARDM/token_dependency_intervention'))
    ap.add_argument('--bootstrap', type=int, default=5000)
    args = ap.parse_args()
    rows = read_csv(args.root / 'per_motion_metrics.csv')
    diversity = json.loads((args.root / 'semantic_diversity.json').read_text())['per_caption_diversity']
    cm, categories = summarize(rows, diversity)
    conditions = sorted(cm)
    condition_summary = {}
    for cond, metrics in cm.items():
        condition_summary[cond] = {}
        for metric, values in metrics.items():
            vv = np.asarray(list(values.values()), dtype=float)
            condition_summary[cond][metric] = {
                'caption_equal_mean': float(vv.mean()), 'caption_median': float(np.median(vv)),
                'caption_p10': float(np.quantile(vv, .1)), 'caption_p90': float(np.quantile(vv, .9)),
                'captions': int(len(vv)),
            }

    pairs = []
    # Baseline MAR gap, destruction at MAR18, recovery at MAR1, negative and sham controls.
    for metric in METRICS:
        baselines = [('mar1_original', 'mar18_original', 'mar1_minus_mar18')]
        for s in (31415, 27182, 16180):
            for mar in ('mar1', 'mar18'):
                for block in (1, 2, 4, 8):
                    baselines.append((f'{mar}_mix_b{block}_seed{s}', f'{mar}_original', f'{mar}_mix_b{block}_seed{s}_minus_original'))
            baselines.append((f'mar1_restore_shuffled_template_seed{s}', 'mar1_original', f'negative_restore_seed{s}_minus_mar1'))
            baselines.append((f'mar1_sham_seed{s}', 'mar1_original', f'mar1_sham_seed{s}_minus_original'))
            baselines.append((f'mar18_sham_seed{s}', 'mar18_original', f'mar18_sham_seed{s}_minus_original'))
        baselines.extend([
            ('reference_mar18_original', 'mar18_original', 'independent_mar18_reference_minus_mar18'),
            ('mar1_restore', 'mar1_original', 'mar1_restore_minus_original'),
            ('mar1_restore', 'mar18_original', 'mar1_restore_minus_mar18'),
        ])
        for cand, ref, label in baselines:
            if cand not in cm or ref not in cm: continue
            st = contrast_stats(cm, categories, cand, ref, metric,
                                seed=7800 + len(pairs) + sum(map(ord, metric)))
            pairs.append({'candidate': cand, 'reference': ref, 'contrast': label,
                          'metric': metric, 'difference': 'candidate minus reference', **st})

    # Confidence-gated gap fractions. Positive values mean destruction moved
    # MAR18 toward the worse MAR1 baseline or restoration moved MAR1 toward MAR18.
    ratios = []
    gap_ratio_metrics = sorted(LOWER_BETTER | HIGHER_BETTER)
    for metric in gap_ratio_metrics:
        sign = 1.0 if metric in LOWER_BETTER else -1.0
        mar1 = cm.get('mar1_original', {}).get(metric, {})
        mar18 = cm.get('mar18_original', {}).get(metric, {})
        ids = sorted(set(mar1) & set(mar18))
        if not ids: continue
        gap_by_caption = {i: sign * (mar1[i] - mar18[i]) for i in ids}
        gap_stats = stratified_bootstrap(gap_by_caption, categories,
                                         n_boot=args.bootstrap, seed=91000+len(ratios))
        reliable = gap_stats['ci95'][0] > 0
        if not reliable:
            ratios.append({'metric': metric, 'baseline_gap_direction': 'MAR1 worse than MAR18',
                           'gap_mean': gap_stats['mean'], 'gap_ci95': gap_stats['ci95'],
                           'gap_reliably_positive': False, 'destruction': None, 'restoration': None,
                           'note': 'Gap recovery fractions omitted because the paired baseline gap is not reliably positive.'})
            continue
        group = {'mar18': {}, 'mar1_restore': {}, 'negative_restore': {}}
        for i in ids:
            denom = gap_by_caption[i]
            if denom <= 0: continue
            for block in (1, 2, 4, 8):
                vs=[]
                for seed in (31415,27182,16180):
                    capvals=cm.get(f'mar18_mix_b{block}_seed{seed}',{}).get(metric,{})
                    if i in capvals: vs.append(sign*(capvals[i]-mar18[i])/denom)
                if vs: group['mar18'].setdefault(f'block{block}',{})[i]=float(np.mean(vs))
            if metric in cm.get('mar1_restore',{}):
                rv=cm['mar1_restore'][metric].get(i)
                if rv is not None: group['mar1_restore'][i]=float(sign*(mar1[i]-rv)/denom)
            nvs=[]
            for seed in (31415,27182,16180):
                capvals=cm.get(f'mar1_restore_shuffled_template_seed{seed}',{}).get(metric,{})
                if i in capvals: nvs.append(sign*(mar1[i]-capvals[i])/denom)
            if nvs: group['negative_restore'][i]=float(np.mean(nvs))
        ratio_summary={}
        for group_name, blockgroups in group.items():
            ratio_summary[group_name]={}
            if group_name=='mar18':
                for label, values in blockgroups.items():
                    ratio_summary[group_name][label]=stratified_bootstrap(values,categories,
                        n_boot=args.bootstrap,seed=92000+len(ratios)+int(label[5:]))
            else:
                ratio_summary[group_name]=stratified_bootstrap(blockgroups,categories,
                    n_boot=args.bootstrap,seed=93000+len(ratios))
        ratios.append({'metric':metric,'baseline_gap_direction':'MAR1 worse than MAR18',
                       'gap_mean':gap_stats['mean'],'gap_ci95':gap_stats['ci95'],
                       'gap_reliably_positive':True,'destruction':ratio_summary['mar18'],
                       'restoration':ratio_summary['mar1_restore'],
                       'negative_control_restoration':ratio_summary['negative_restore']})

    # Exact sham invariant at caption means.
    sham_checks=[]
    for mar in ('mar1','mar18'):
        for seed in (31415,27182,16180):
            candidate=f'{mar}_sham_seed{seed}'; reference=f'{mar}_original'
            if candidate not in cm: continue
            for metric in METRICS:
                diffs=[]
                a=cm[candidate].get(metric,{});b=cm[reference].get(metric,{})
                for i in set(a)&set(b): diffs.append(abs(a[i]-b[i]))
                sham_checks.append({'condition':candidate,'metric':metric,
                                   'max_caption_mean_abs_difference':max(diffs) if diffs else None,
                                   'invariant':bool(diffs and max(diffs)<1e-10)})

    overall = {'metric_rows':len(rows),'captions':len(categories),'conditions':conditions,
               'category_counts':dict((c,sum(v==c for v in categories.values())) for c in sorted(set(categories.values()))),
               'condition_summary':condition_summary,'paired_contrasts':pairs,
               'gap_recovery':ratios,'whole_sequence_sham_checks':sham_checks,
               'bootstrap':{'replicates':args.bootstrap,'unit':'caption, stratified within the five motion categories'},
               'all_sham_checks_pass':all(x['invariant'] for x in sham_checks)}
    (args.root/'paired_summary.json').write_text(json.dumps(overall,indent=2)+'\n')
    with (args.root/'paired_contrasts.csv').open('w',newline='') as f:
        fields=['candidate','reference','contrast','metric','difference','mean','median','ci95','captions','bootstrap','seed']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(pairs)
    print(json.dumps({'complete':True,'metric_rows':len(rows),'conditions':len(conditions),
                      'all_sham_checks_pass':overall['all_sham_checks_pass'],
                      'positive_gaps':sum(r['gap_reliably_positive'] for r in ratios)},indent=2))


if __name__=='__main__': main()
