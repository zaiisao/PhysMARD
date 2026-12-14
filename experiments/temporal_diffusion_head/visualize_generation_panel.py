#!/usr/bin/env python3
"""Render paired final-checkpoint motions from saved native-generation archives."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch


CHAINS = [[0, 1, 2, 3, 4, 5], [0, 6, 7, 8, 9, 10],
          [0, 11, 12, 13, 14], [11, 15, 16, 17, 18], [11, 19, 20, 21]]
ARMS = [('Original MARDM', 'base_step1000_raw_mar1_cfg1_seed7011_n64.npz'),
        ('T0 token-wise', 'T0_step1000_ema_mar1_cfg1_seed7011_n64.npz'),
        ('T1 temporal', 'T1_step1000_ema_mar1_cfg1_seed7011_n64.npz')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', type=Path, required=True)
    ap.add_argument('--generations', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    import matplotlib.pyplot as plt

    panel = json.loads(args.panel.read_text())['items']
    arrays = {}
    for label, filename in ARMS:
        with np.load(args.generations / filename, allow_pickle=False) as data:
            arrays[label] = (data['recorded_physical'], data['lengths'], data['motion_ids'])
    first_by_category = {}
    for i, row in enumerate(panel):
        if row['category'] in {'stationary', 'walking', 'running', 'jumping', 'dancing'}:
            first_by_category.setdefault(row['category'], (i, row))

    args.output.mkdir(parents=True, exist_ok=True)
    for category, (index, row) in first_by_category.items():
        motions = {}
        coords = []
        for label, (features, lengths, motion_ids) in arrays.items():
            if str(motion_ids[index]) != str(row['motion_id']):
                raise ValueError(f'panel/archive alignment mismatch at {index}: {motion_ids[index]} != {row["motion_id"]}')
            n = int(lengths[index])
            joints = recover_from_ric_torch(torch.from_numpy(features[index, :n])).detach().cpu().numpy()
            motions[label] = joints
            coords.append(joints)
        root_fig, root_ax = plt.subplots(figsize=(6, 5))
        for (label, _), joints in zip(motions.items(), coords):
            root_ax.plot(joints[:, 0, 0], joints[:, 0, 2], label=label)
            root_ax.scatter(joints[0, 0, 0], joints[0, 0, 2], s=20, marker='o')
        root_ax.set_aspect('equal', adjustable='datalim')
        root_ax.set(xlabel='world X (m)', ylabel='world Z (m)',
                    title=f'{category}: root path, seed 7011, MAR=1, CFG=1')
        root_ax.grid(alpha=.25); root_ax.legend(fontsize=8); root_fig.tight_layout()
        root_fig.savefig(args.output / f'{category}_root_trajectory_seed7011.png', dpi=150)
        plt.close(root_fig)

        # Root-center each pose to show limb articulation at a readable scale;
        # root travel is shown separately above.
        motions = {label: joints - joints[:, :1] for label, joints in motions.items()}
        all_xyz = np.concatenate(list(motions.values()), axis=0)
        lo, hi = all_xyz.min(axis=(0, 1)), all_xyz.max(axis=(0, 1))
        center = (lo + hi) / 2
        radius = max(float((hi - lo).max()) / 2, .5) * 1.08
        fig = plt.figure(figsize=(15, 8))
        fig.suptitle(f'{category}: {row["caption"]}\nMotion {row["motion_id"]}, MAR=1, CFG=1, seed=7011, +1,000 updates',
                     fontsize=12)
        for r, (label, joints) in enumerate(motions.items()):
            nframes = len(joints)
            ids = np.unique(np.linspace(0, nframes - 1, 5).round().astype(int))
            for c, frame in enumerate(ids):
                ax = fig.add_subplot(3, 5, r * 5 + c + 1, projection='3d')
                q = joints[frame]
                for chain in CHAINS:
                    pts = q[chain]
                    ax.plot(pts[:, 0], pts[:, 2], pts[:, 1], color='#2458a6', lw=2.2)
                ax.scatter(q[:, 0], q[:, 2], q[:, 1], color='#d1495b', s=5)
                ax.set_xlim(center[0] - radius, center[0] + radius)
                ax.set_ylim(center[2] - radius, center[2] + radius)
                ax.set_zlim(center[1] - radius, center[1] + radius)
                ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=12, azim=-70); ax.set_axis_off()
                if r == 0: ax.set_title(f'frame {frame}', fontsize=9)
                if c == 0: ax.text2D(-.06, .5, label, transform=ax.transAxes, rotation=90, va='center')
        fig.tight_layout(rect=(.02, 0, 1, .92))
        fig.savefig(args.output / f'{category}_seed7011_mar1_cfg1.png', dpi=150)
        plt.close(fig)


if __name__ == '__main__':
    main()
