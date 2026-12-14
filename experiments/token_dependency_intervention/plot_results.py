#!/usr/bin/env python3
"""Create representative world-space trajectories and dependency gap plots."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from utils.motion_process import recover_from_ric

ROOT = Path(__file__).resolve().parent
STORE = Path('/disk4/jaehoon/MARDM/token_dependency_intervention')


def main():
    z = np.load(STORE / 'decoded_motions.npz', allow_pickle=False)
    categories = z['categories'].astype(str)
    captions = z['captions'].astype(str)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    colors = {'mar1_original': '#2673b8', 'mar18_original': '#e67e22', 'mar1_restore': '#24935a'}
    for ax, category in zip(axes.flat, ['stationary','walking','running_or_rapid_locomotion','jumping','dancing']):
        ci = int(np.flatnonzero(categories == category)[0])
        ax.set_title(f'{category}\n{captions[ci][:78]}', fontsize=9)
        for condition, color in colors.items():
            features = z[f'c{ci:02d}__{condition}'][0]
            joints = recover_from_ric(torch.from_numpy(features[None, :int(z['lengths'][ci])]).float(), 22)[0].numpy()
            origin = joints[0, 0, (0, 2)]
            root = joints[:, 0, (0, 2)] - origin
            ax.plot(root[:,0], root[:,1], color=color, lw=1.8, label=f'{condition}: root')
            for joint, label in ((7,'L ankle'),(8,'R ankle')):
                p = joints[:,joint,(0,2)] - origin
                ax.plot(p[:,0], p[:,1], color=color, lw=.9, alpha=.55, ls='--')
        ax.set_aspect('equal', adjustable='datalim'); ax.grid(alpha=.2)
        ax.set_xlabel('world x (m)'); ax.set_ylabel('world z (m)')
    axes.flat[-1].axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower right', fontsize=8)
    fig.suptitle('Representative sample 0: root and ankle paths (MAR1, MAR18, dependency-restored MAR1)', fontsize=13)
    fig.savefig(ROOT / 'results/representative_trajectories.png', dpi=160)
    plt.close(fig)

    summary = json.loads((STORE / 'paired_summary.json').read_text())
    selected = ['high_frequency_foot_jitter_rms_m','near_floor_foot_speed_m_s',
                'near_ground_lag4_displacement_m','b6_sticking_weighted_ankle_toe_proxy_speed_m_s']
    labels = ['Foot jitter','Near-floor speed','Lag-4 displacement','B6 sticking proxy speed']
    fig, axes = plt.subplots(1,4,figsize=(16,4),constrained_layout=True)
    for ax, metric, label in zip(axes,selected,labels):
        row=next(r for r in summary['gap_recovery'] if r['metric']==metric)
        xs=np.arange(5); means=[]; lo=[]; hi=[]
        for b in [1,2,4,8]:
            v=row['destruction'][f'block{b}']; means.append(v['mean']);lo.append(v['ci95'][0]);hi.append(v['ci95'][1])
        r=row['restoration'];means.append(r['mean']);lo.append(r['ci95'][0]);hi.append(r['ci95'][1])
        ax.errorbar(xs,means,yerr=[np.asarray(means)-lo,np.asarray(hi)-means],fmt='o-',capsize=3,color='#6c4ab6')
        ax.axhline(.5,color='#c33',ls=':',lw=1,label='50% gate')
        ax.set_xticks(xs,['B1','B2','B4','B8','Restore']);ax.set_ylim(-.05,1.5)
        ax.set_title(label,fontsize=10);ax.set_ylabel('fraction of MAR1–MAR18 gap')
        ax.grid(alpha=.2)
    fig.suptitle('Dependency destruction on MAR18 and restoration on MAR1\nPositive gap ratios shown only for reliable baseline gaps',fontsize=12)
    fig.savefig(ROOT / 'results/gap_recovery.png',dpi=160)
    plt.close(fig)


if __name__=='__main__': main()
