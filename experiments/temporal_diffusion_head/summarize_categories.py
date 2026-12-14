#!/usr/bin/env python3
"""Descriptive physical metric summaries stratified by panel activity."""
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import ARTIFACT_ROOT, ROOT


METRICS = ['near_floor_foot_speed_m_s', 'high_frequency_foot_jitter_rms_m',
           'b6_sticking_weighted_ankle_toe_proxy_speed_m_s',
           'b6_sticking_weighted_root_foot_cancellation_efficiency',
           'root_travel_m', 'pose_amplitude_root_relative_rms_m',
           'joint_acceleration_m_s2_mean']


def main():
    groups = defaultdict(list)
    for folder in ['step100', 'step300', 'step1000']:
        for path in sorted((ARTIFACT_ROOT / 'metrics' / folder).glob('*_per_motion.csv')):
            match = re.match(r'(base|T0|T1)_step(\d+)_(raw|ema)_mar(\d+)_cfg([\d.]+)_seed(\d+)_n(\d+)_per_motion.csv', path.name)
            if not match:
                continue
            arm, step, weight, mar, cfg, seed, n = match.groups()
            with path.open(newline='') as f:
                for row in csv.DictReader(f):
                    key = (int(step), arm, weight, int(mar), float(cfg), row['category'])
                    groups[key].append(row)
    output = []
    for key, rows in sorted(groups.items()):
        step, arm, weight, mar, cfg, category = key
        record = {'step': step, 'arm': arm, 'weight': weight, 'mar': mar,
                  'cfg': cfg, 'category': category, 'motion_seed_records': len(rows),
                  'motion_clusters': len({r['motion_id'] for r in rows})}
        for metric in METRICS:
            values = []
            for row in rows:
                value = row.get(metric)
                if value not in ('', None, 'None'):
                    values.append(float(value))
            if values:
                record[metric + '_mean'] = float(np.mean(values))
                record[metric + '_median'] = float(np.median(values))
                record[metric + '_p90'] = float(np.quantile(values, .9))
        output.append(record)
    out = ROOT / 'experiments/temporal_diffusion_head/results/native_category_summary.csv'
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0])); writer.writeheader(); writer.writerows(output)
    print(f'wrote {len(output)} category-condition summaries to {out}')


if __name__ == '__main__':
    main()
