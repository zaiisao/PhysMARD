#!/usr/bin/env python3
"""Plot the descriptive fraction of baseline MAR benefit recovered at MAR=1."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'experiments/temporal_diffusion_head/results'
METRICS = [
    ('near_floor_foot_speed_m_s', 'Near-floor foot speed'),
    ('high_frequency_foot_jitter_rms_m', 'High-frequency foot jitter'),
    ('b6_sticking_weighted_ankle_toe_proxy_speed_m_s', 'B6 sticking support speed'),
    ('b6_sticking_weighted_root_foot_cancellation_efficiency', 'B6 root-foot cancellation'),
]


def main():
    with (RESULTS / 'mar_benefit_recovery.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    colors = {'T0': '#3178b5', 'T1': '#d77b20'}
    for ax, (metric, label) in zip(axs.flat, METRICS):
        for arm in ['T0', 'T1']:
            rr = [r for r in rows if r['metric'] == metric and r['arm'] == arm and r['weight'] == 'ema']
            rr.sort(key=lambda r: int(r['step']))
            if rr:
                x = np.asarray([int(r['step']) for r in rr])
                y = np.asarray([float(r['fraction_of_mar_benefit_recovered']) for r in rr]) * 100
                ax.plot(x, y, marker='o', label=arm, color=colors[arm])
        ax.axhline(0, color='#555555', lw=1)
        ax.axhline(25, color='#777777', lw=1, ls='--', alpha=.7)
        ax.set_xscale('log'); ax.set_title(label); ax.set_xlabel('adapter updates')
        ax.set_ylabel('base MAR benefit recovered (%)'); ax.grid(alpha=.25); ax.legend()
    fig.suptitle('Descriptive recovery at MAR=1 vs original MAR=1 to MAR=18 gap')
    fig.tight_layout()
    fig.savefig(RESULTS / 'plots/mar_benefit_recovery.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
