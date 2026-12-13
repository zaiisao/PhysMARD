#!/usr/bin/env python3
"""Render a prespecified paired animation and synchronized contact plot panel."""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.motion_process import recover_from_ric, t2m_kinematic_chain

PILOT = Path('/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6')
OUT = PILOT / 'generation_eval' / 'representatives'
DATA = Path('/disk4/jaehoon/HumanML3D')
B6_PATH = Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')


def load_ui_and_b6():
    b6repo = '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f'
    b6prov = '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'
    sys.path.extend([b6repo, b6prov])
    from original_raw_B6_source.inference import load_model
    p = Path('/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    spec = importlib.util.spec_from_file_location('stage6_render_ui', p)
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    return ui, load_model('cpu', checkpoint=str(B6_PATH)).eval()


def joints_from_features(features, nframes):
    with torch.no_grad():
        return recover_from_ric(torch.as_tensor(features[:nframes], dtype=torch.float32)[None], 22)[0].cpu().numpy()


def paired_gif(base_joints, new_joints, caption, labels, path):
    n = min(len(base_joints), len(new_joints))
    q = np.stack([base_joints[:n], new_joints[:n]])
    q = q[..., [0, 2, 1]]  # plot horizontal X/Z and vertical Y.
    lo = np.min(q, axis=(0, 1, 2)); hi = np.max(q, axis=(0, 1, 2))
    span = max(hi[0] - lo[0], hi[1] - lo[1], 1.5)
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    fig = plt.figure(figsize=(10, 5), constrained_layout=True)
    axs = [fig.add_subplot(1, 2, i + 1, projection='3d') for i in range(2)]
    colors = ['#cc3433', '#2878b5', '#3a9949', '#8b52a1', '#dd8b22']
    all_lines = []
    for ax, lab, motion in zip(axs, labels, q):
        ax.set_title(lab, fontsize=12)
        ax.set_xlim(cx - span * .55, cx + span * .55)
        ax.set_ylim(cy - span * .55, cy + span * .55)
        ax.set_zlim(max(-0.05, lo[2] - .05), hi[2] + .05)
        ax.set_box_aspect((1, 1, .9)); ax.view_init(elev=12, azim=-70)
        ax.set_xlabel('X (m)'); ax.set_ylabel('Z (m)'); ax.set_zlabel('Y (m)')
        ax.plot([cx-span*.5,cx+span*.5,cx+span*.5,cx-span*.5,cx-span*.5],
                [cy-span*.5,cy-span*.5,cy+span*.5,cy+span*.5,cy-span*.5], [0]*5,
                color='gray', alpha=.35, linewidth=1)
        lines=[]
        for ci, chain in enumerate(t2m_kinematic_chain):
            (line,) = ax.plot([], [], [], color=colors[ci], linewidth=3 if ci < 3 else 2)
            lines.append((line, chain))
        all_lines.append(lines)
    title = fig.suptitle(caption, fontsize=11)
    frames = range(0, n, 2)
    def update(frame):
        for mi, lines in enumerate(all_lines):
            for line, chain in lines:
                d = q[mi, frame, chain]
                line.set_data(d[:, 0], d[:, 1]); line.set_3d_properties(d[:, 2])
        title.set_text(f'{caption}  |  frame {frame}/{n-1}')
        return [line for group in all_lines for line, _ in group]
    anim = FuncAnimation(fig, update, frames=frames, interval=100, blit=False)
    anim.save(path, writer=PillowWriter(fps=10))
    plt.close(fig)


def contact_distribution(features, length, ui, b6, seed):
    joints = joints_from_features(features, length)
    cfg = ui.Config(name='stage6_representative', arm='unrestricted')
    pot = ui.foot_potentials(b6, joints, samples=1, seed=seed)
    res = ui.infer(pot, cfg)
    p = res['state'][:, :length].astype(np.float64)  # [side, frame, 7]
    return joints, {
        'grounded': p[..., 1:].sum(-1).mean(0),
        'sticking': p[..., [1, 3, 5]].sum(-1).mean(0),
        'sliding': p[..., [2, 4, 6]].sum(-1).mean(0),
        'airborne': p[..., 0].mean(0),
        'map_state': p.argmax(-1),
    }


def synchronized_plot(base_joints, new_joints, base_prob, new_prob, length, caption, path):
    t = np.arange(length) / 20.0
    feet_base = base_joints[:length, [7, 8, 10, 11]]
    feet_new = new_joints[:length, [7, 8, 10, 11]]
    colors = ['#c43c39', '#2477a8', '#41a05e', '#9459a5']
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True, constrained_layout=True)
    for f in range(4):
        ax[0].plot(t, feet_base[:, f, 1] * 1000, color=colors[f], alpha=.85, lw=1.1, label=f'base foot{f}')
        ax[0].plot(t, feet_new[:, f, 1] * 1000, color=colors[f], alpha=.85, lw=1.1, ls='--', label=f'D EMA foot{f}')
    ax[0].axhline(0, color='black', lw=.8); ax[0].set_ylabel('Signed clearance (mm)')
    ax[0].legend(ncol=4, fontsize=7)
    for f in range(4):
        d0 = np.linalg.norm(feet_base[:, f, [0, 2]] - feet_base[0, f, [0, 2]], axis=-1) * 100
        d1 = np.linalg.norm(feet_new[:, f, [0, 2]] - feet_new[0, f, [0, 2]], axis=-1) * 100
        ax[1].plot(t, d0, color=colors[f], lw=1.1, label=f'base foot{f}')
        ax[1].plot(t, d1, color=colors[f], lw=1.1, ls='--', label=f'D EMA foot{f}')
    ax[1].set_ylabel('Horizontal displacement from start (cm)')
    ax[1].plot([], [], color='black', label='solid: baseline; dashed: D EMA'); ax[1].legend(ncol=4, fontsize=7)
    for key, color in [('grounded','#3b7ddd'), ('sticking','#3a9c51'), ('sliding','#e39d2d'), ('airborne','#a257a6')]:
        ax[2].plot(t, base_prob[key], color=color, lw=1.5, label=f'base {key}')
        ax[2].plot(t, new_prob[key], color=color, lw=1.5, ls='--', label=f'D EMA {key}')
    ax[2].set_ylim(-.02, 1.02); ax[2].set_ylabel('B6 marginal probability'); ax[2].set_xlabel('Time (s)')
    ax[2].legend(ncol=4, fontsize=8)
    fig.suptitle(caption)
    fig.savefig(path, dpi=140); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subset = json.loads((ROOT / 'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json').read_text())
    ids = [r['motion_id'] for r in subset]
    categories = [r['category'] for r in subset]
    selected = {}
    for cat in ['walking', 'stationary', 'running', 'jumping', 'dancing']:
        found = next((i for i, c in enumerate(categories) if c == cat), None)
        if found is not None: selected[f'first_{cat}'] = found

    ui, b6 = load_ui_and_b6()
    all_selected = []
    for cfg in ['mar1_cfg1', 'mar1_cfg4.5']:
        gd = PILOT / 'generation_eval' / cfg / 'generations'
        base = np.load(gd / 'baseline_101000_ema_mardm.npz', allow_pickle=False)['train_normalized_motions']
        new = np.load(gd / 'D_101300_ema_mardm.npz', allow_pickle=False)['train_normalized_motions']
        metrics = json.load(open(PILOT / 'generation_eval' / cfg / 'phase6_per_motion.json'))
        base_rows = metrics['baseline_101000_ema_mardm']
        finite = [(i, r['ep_net_disp_cm']) for i, r in enumerate(base_rows) if r['ep_net_disp_cm'] is not None and np.isfinite(r['ep_net_disp_cm'])]
        if finite:
            selected[f'{cfg}_highest_B6_episode_drift'] = max(finite, key=lambda z: z[1])[0]
            selected[f'{cfg}_lowest_B6_episode_drift'] = min(finite, key=lambda z: z[1])[0]

        evmean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
        evstd = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')
        trmean = np.load(DATA / 'Mean.npy'); trstd = np.load(DATA / 'Std.npy')
        for name, i in list(selected.items()):
            if name.startswith('mar1_cfg') and name not in {f'{cfg}_highest_B6_episode_drift',f'{cfg}_lowest_B6_episode_drift'}:
                continue
            if i in [x[1] for x in all_selected if x[0] == cfg]:
                continue
            L = int(subset[i]['frames'])
            bf = base[i] * trstd + trmean; nf = new[i] * trstd + trmean
            bj = joints_from_features(bf, L); nj = joints_from_features(nf, L)
            caption = f"{cfg} | {subset[i]['category']} | {ids[i]} | {subset[i]['caption']}"
            safe = ''.join(c if c.isalnum() or c in '-_' else '_' for c in name)
            paired_gif(bj, nj, caption, ['common 101k EMA', 'D 101.3k EMA'], OUT / f'{cfg}_{safe}.gif')
            bp, bprobs = contact_distribution(bf, L, ui, b6, 80000 + int(subset[i]['panel_index']))
            np_, nprobs = contact_distribution(nf, L, ui, b6, 80000 + int(subset[i]['panel_index']))
            synchronized_plot(bp, np_, bprobs, nprobs, L, caption, OUT / f'{cfg}_{safe}_tracks.png')
            all_selected.append((cfg, i))
    manifest = {'selection_rule': 'first panel motion in each available walking/stationary/running/jumping/dancing category, plus largest and smallest baseline B6 mean episode net displacement for each CFG setting',
                'motions': [{'cfg': cfg, 'index': i, 'motion_id': ids[i], 'category': categories[i], 'caption': subset[i]['caption']} for cfg, i in all_selected],
                'comparison': 'native MAR=1 generated motion; common checkpoint EMA vs D EMA; synchronized plots include B6 marginal grounded/sticking/sliding/airborne probabilities and B6-independent world-space clearance/displacement'}
    (OUT / 'representative_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'output': str(OUT), 'n_examples': len(all_selected)}, indent=2))


if __name__ == '__main__':
    main()
