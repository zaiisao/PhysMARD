#!/usr/bin/env python3
"""Phase 8D: Actual foot trajectory analysis on 256-item dev panel (Recorded, AE, A/B/C 101k raw & EMA)."""
import importlib.util
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
sys.path.insert(0, str(ROOT))
sys.path.extend([
    '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f',
    '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance',
])

from original_raw_B6_source.inference import load_model as load_b6_model
from models.AE import AE_models
from experiments.from_scratch.scripts.run_representation_diagnostic import (
    recover_from_ric,
    runs,
    smooth_linear_extrap,
)

AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_PATH = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
REF_NPZ = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
EVAL_OUT = Path('/home/sogang/.codex/worktrees/retrospective-sampler-audit/repro_workspace/.worktrees/contact-aware-physical-evaluation/experiments/contact_aware_evaluation/outputs')
GEN7_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase7_pilot/generations'
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase8d_trajectories'

FPS = 20.0
SUDDEN_STEP_CM = 1.25  # 25 cm/s threshold at 20 Hz


def episode_trajectory_stats(pts_ep: np.ndarray, root_ep: np.ndarray) -> dict:
    """pts_ep: [N, 2] in cm, root_ep: [N, 2] in cm."""
    N = int(pts_ep.shape[0])
    local_ep = pts_ep - root_ep
    diffs = np.diff(pts_ep, axis=0)
    step_norms = np.linalg.norm(diffs, axis=-1)
    path_cm = float(step_norms.sum())
    net_vec = pts_ep[-1] - pts_ep[0]
    net_disp_cm = float(np.linalg.norm(net_vec))
    max_exc_cm = float(np.linalg.norm(pts_ep - pts_ep[0], axis=-1).max())
    dir_consistency = float(net_disp_cm / max(path_cm, 1e-8))

    # Consecutive step cosine alignment
    if N >= 3:
        mags = step_norms[:-1] * step_norms[1:]
        valid = mags > 1e-8
        step_cos = float(np.mean(np.sum(diffs[:-1][valid] * diffs[1:][valid], axis=-1) / mags[valid])) if valid.any() else 0.0
    else:
        step_cos = 0.0

    # Temporal decomposition: slow (<=~4 Hz) vs fast jitter (>~4 Hz)
    win = 5 if N >= 5 else (3 if N >= 3 else 1)
    q_slow = smooth_linear_extrap(pts_ep, win)
    q_fast = pts_ep - q_slow
    fast_jitter_rms_cm = float(np.sqrt(np.mean(np.sum(q_fast ** 2, axis=-1))))

    # Sudden displacement events (> 1.25 cm/frame = 25 cm/s)
    sudden_mask = step_norms > SUDDEN_STEP_CM
    sudden_rate = float(np.mean(sudden_mask))
    sudden_mag = float(np.mean(step_norms[sudden_mask])) if sudden_mask.any() else 0.0

    # Root vs local foot decomposition
    r_net = root_ep[-1] - root_ep[0]
    l_net = local_ep[-1] - local_ep[0]
    r_path = float(np.linalg.norm(np.diff(root_ep, axis=0), axis=-1).sum())
    l_path = float(np.linalg.norm(np.diff(local_ep, axis=0), axis=-1).sum())
    r_net_cm = float(np.linalg.norm(r_net))
    l_net_cm = float(np.linalg.norm(l_net))
    interaction_cm2 = float(2.0 * np.dot(r_net, l_net))

    return {
        'n': N,
        'duration_s': float(N / FPS),
        'net_disp_cm': net_disp_cm,
        'path_cm': path_cm,
        'max_excursion_cm': max_exc_cm,
        'dir_consistency': dir_consistency,
        'step_cos': step_cos,
        'fast_jitter_rms_cm': fast_jitter_rms_cm,
        'sudden_event_frac': sudden_rate,
        'sudden_event_mag_cm': sudden_mag,
        'root_net_cm': r_net_cm,
        'local_net_cm': l_net_cm,
        'root_path_cm': r_path,
        'local_path_cm': l_path,
        'interaction_cm2': interaction_cm2,
    }


def collect_source_episodes(states, points, joints_list, items):
    episodes = []
    for i, item in enumerate(items):
        L = int(item['frames'])
        st = states[i, :, :L].astype(np.float64).transpose(1, 0, 2)
        pt = points[i, :L].astype(np.float64)
        j = joints_list[i][:L].astype(np.float64)
        root_xz = j[:, 0, [0, 2]] * 100.0
        probs = np.stack([st[..., 1:5].sum(-1), st[..., 5:7].sum(-1)], axis=-1)
        xyz = np.stack([pt[:, :, 1], pt[:, :, 2]], axis=2)  # [L, 2, 2, 3]
        for ri, rname in enumerate(['pad', 'toe_tip']):
            for side in range(2):
                for a, b in runs(probs[:, side, ri] >= 0.5):
                    if b - a < 2:
                        continue
                    pts_ep = xyz[a:b, side, ri][:, [0, 2]] * 100.0
                    root_ep = root_xz[a:b]
                    st_ep = episode_trajectory_stats(pts_ep, root_ep)
                    st_ep['category'] = item.get('category', 'other')
                    st_ep['panel_index'] = int(item['panel_index'])
                    st_ep['region'] = rname
                    st_ep['side'] = ['left', 'right'][side]
                    st_ep['start'] = int(a)
                    st_ep['end'] = int(b)
                    episodes.append(st_ep)
    return episodes


def summarize_episodes(eps):
    keys = [
        'duration_s', 'net_disp_cm', 'path_cm', 'max_excursion_cm', 'dir_consistency',
        'step_cos', 'fast_jitter_rms_cm', 'sudden_event_frac', 'sudden_event_mag_cm',
        'root_net_cm', 'local_net_cm', 'root_path_cm', 'local_path_cm', 'interaction_cm2',
    ]
    def agg(sub):
        if not sub:
            return {'n_episodes': 0}
        return {
            'n_episodes': len(sub),
            **{k: float(np.mean([e[k] for e in sub])) for k in keys},
        }
    return {
        'overall': agg(eps),
        'by_activity': {
            'walking': agg([e for e in eps if e['category'] == 'walking']),
            'stationary': agg([e for e in eps if e['category'] == 'stationary']),
        },
        'by_duration': {
            'short_lt_0.5s': agg([e for e in eps if e['n'] < 10]),
            'medium_0.5_to_1.5s': agg([e for e in eps if 10 <= e['n'] < 30]),
            'long_ge_1.5s': agg([e for e in eps if e['n'] >= 30]),
        },
    }


def plot_representative_motion(item, traces, out_path):
    """Plot 5-panel trajectory comparison for one motion (right or left PAD/TOE_TIP primary contact)."""
    p_idx = int(item['panel_index'])
    L = int(item['frames'])
    t = np.arange(L) / FPS

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    colors = {
        'Recorded': '#1f77b4',
        'AE D(E(X))': '#2ca02c',
        'A_101k_ema': '#7f7f7f',
        'B_101k_ema': '#ff7f0e',
        'C_101k_ema': '#d62728',
        'C_101k_raw': '#9467bd',
    }

    # Pick primary side (whichever has more contact frames in Recorded)
    rec_st = traces['Recorded']['state']
    c_l = rec_st[0, :L, 1:7].sum()
    c_r = rec_st[1, :L, 1:7].sum()
    side = 0 if c_l >= c_r else 1
    sname = 'Left' if side == 0 else 'Right'

    # Global spatial limits across all models for consistent scale
    all_xz = []
    for name, tr in traces.items():
        pad_xz = tr['points'][:L, side, 1, [0, 2]] * 100.0
        all_xz.append(pad_xz - pad_xz[0:1])
    cat_xz = np.vstack(all_xz)
    lim = max(float(np.abs(cat_xz).max()) * 1.1, 10.0)

    for name, tr in traces.items():
        col = colors[name]
        pad_xz = tr['points'][:L, side, 1, [0, 2]] * 100.0
        pad_rel = pad_xz - pad_xz[0:1]
        root_xz = tr['joints'][:L, 0, [0, 2]] * 100.0
        root_rel = root_xz - root_xz[0:1]
        local_rel = pad_rel - root_rel

        pad_slow = smooth_linear_extrap(pad_rel, 5)
        pad_fast = pad_rel - pad_slow

        # Panel 1: World-space X-Z trajectory
        axes[0, 0].plot(pad_rel[:, 0], pad_rel[:, 1], label=name, color=col, linewidth=1.3, alpha=0.85)
        # Panel 2: X and Z displacement vs time
        axes[0, 1].plot(t, pad_rel[:, 0], color=col, linewidth=1.2, alpha=0.85)
        axes[0, 2].plot(t, pad_rel[:, 1], color=col, linewidth=1.2, alpha=0.85)
        # Panel 3: Low-freq speed & High-freq jitter norm
        low_spd = np.linalg.norm(np.diff(pad_slow, axis=0), axis=-1) * FPS
        fast_norm = np.linalg.norm(pad_fast, axis=-1)
        axes[1, 0].plot(t[:-1], low_spd, color=col, linewidth=1.1, alpha=0.8)
        axes[1, 1].plot(t, fast_norm, color=col, linewidth=1.1, alpha=0.8)
        # Panel 4: Root vs local displacement norm
        axes[1, 2].plot(t, np.linalg.norm(root_rel, axis=-1), color=col, linestyle='-', linewidth=1.1, alpha=0.85)
        axes[1, 2].plot(t, np.linalg.norm(local_rel, axis=-1), color=col, linestyle='--', linewidth=1.0, alpha=0.7)

    # Shade B6 Recorded sticking/sliding/airborne intervals on time panels
    st_prob = rec_st[side, :L]
    stick_mask = (st_prob[:, 1] + st_prob[:, 3] + st_prob[:, 5]) >= 0.5
    slide_mask = (st_prob[:, 2] + st_prob[:, 4] + st_prob[:, 6]) >= 0.5
    for ax in [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]]:
        for a, b in runs(stick_mask):
            ax.axvspan(a / FPS, b / FPS, color='#2ca02c', alpha=0.10)
        for a, b in runs(slide_mask):
            ax.axvspan(a / FPS, b / FPS, color='#ff7f0e', alpha=0.12)

    axes[0, 0].set_xlim(-lim, lim); axes[0, 0].set_ylim(-lim, lim)
    axes[0, 0].set_aspect('equal')
    axes[0, 0].set_title(f'World X-Z ({sname} PAD, cm)')
    axes[0, 0].set_xlabel('X (cm)'); axes[0, 0].set_ylabel('Z (cm)')
    axes[0, 0].legend(fontsize=7, loc='best')

    axes[0, 1].set_title('X Displacement vs Time (cm)'); axes[0, 1].set_xlabel('Time (s)')
    axes[0, 2].set_title('Z Displacement vs Time (cm)'); axes[0, 2].set_xlabel('Time (s)')
    axes[1, 0].set_title('Low-Freq Speed (<=4 Hz, cm/s)'); axes[1, 0].set_xlabel('Time (s)')
    axes[1, 1].set_title('High-Freq Jitter Norm (>4 Hz, cm)'); axes[1, 1].set_xlabel('Time (s)')
    axes[1, 2].set_title('Root (solid) vs Local Foot (dash) Disp (cm)'); axes[1, 2].set_xlabel('Time (s)')

    fig.suptitle(f"[{item['category']}] panel_idx={p_idx} ({item['motion_id']}): {item['caption'][:70]} | green=stick, orange=slide", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)

    items = json.loads(PANEL_PATH.read_text())['items']
    n_items = len(items)
    train_mean, train_std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')

    ref_npz = np.load(REF_NPZ, allow_pickle=False)
    rec_states = np.load(EVAL_OUT / 'recorded_validation_teacher_probabilities.npz', allow_pickle=False)['b6_state_probability'].astype(np.float32)
    geom_npz = np.load(EVAL_OUT / 'vanilla_b6_geometry_points_followup.npz', allow_pickle=False)
    gidx = {str(x): i for i, x in enumerate(geom_npz['model_names'].astype(str))}
    rec_pts = geom_npz['mean_support_points'][gidx['recorded_reference']]

    # Load B6 & AE
    spec = importlib.util.spec_from_file_location('ui_8d', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_8d', arm='unrestricted')

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval()

    # 1. Recorded joints
    rec_joints = [recover_from_ric(ref_npz['normalized_motions'][i, : int(items[i]['frames'])].astype(np.float32) * eval_std + eval_mean) for i in range(n_items)]

    # 2. AE D(E(X)) joints & geometry points (paired clean-reference contact episodes)
    ae_joints, ae_pts = [], np.full((n_items, 196, 2, 3, 3), np.nan, np.float32)
    for i, item in enumerate(items):
        L = int(item['frames'])
        x_phys = ref_npz['normalized_motions'][i, :L].astype(np.float32) * eval_std + eval_mean
        x_tr = (x_phys - train_mean) / train_std
        pad_len = (4 - (L % 4)) % 4
        x_in = np.pad(x_tr, ((0, pad_len), (0, 0)), mode='edge') if pad_len > 0 else x_tr
        rec_tr = ae.decode(ae.encode(torch.from_numpy(x_in[None, ...]).float())).squeeze(0).numpy()[:L]
        j_ae = recover_from_ric(rec_tr * train_std + train_mean)
        ae_joints.append(j_ae)
        pot = ui.foot_potentials(b6, j_ae, samples=1, seed=734101 + int(item['panel_index']))
        ae_pts[i, :L] = pot['mean_points'].transpose(1, 0, 2, 3).astype(np.float32)
    print(f'Computed AE D(E(X)) for 256 items ({time.time()-t0:.1f}s)', flush=True)

    sources_summary = {
        'Recorded': summarize_episodes(collect_source_episodes(rec_states, rec_pts, rec_joints, items)),
        'AE_reconstructed': summarize_episodes(collect_source_episodes(rec_states, ae_pts, ae_joints, items)),
    }

    # Select 2 systematic walking & 2 systematic stationary items (1st and median-length in Recorded)
    walk_items = sorted([x for x in items if x.get('category') == 'walking'], key=lambda x: int(x['frames']))
    stat_items = sorted([x for x in items if x.get('category') == 'stationary'], key=lambda x: int(x['frames']))
    rep_items = [walk_items[len(walk_items) // 4], walk_items[3 * len(walk_items) // 4], stat_items[len(stat_items) // 4], stat_items[3 * len(stat_items) // 4]]
    rep_idx_set = {int(r['panel_index']) for r in rep_items}
    rep_traces = {int(r['panel_index']): {
        'Recorded': {'state': rec_states[int(r['panel_index'])], 'points': rec_pts[int(r['panel_index'])], 'joints': rec_joints[int(r['panel_index'])]},
        'AE D(E(X))': {'state': rec_states[int(r['panel_index'])], 'points': ae_pts[int(r['panel_index'])], 'joints': ae_joints[int(r['panel_index'])]},
    } for r in rep_items}

    # 3. Generated 101k arrays (A, B, C raw & EMA)
    gen_tags = [
        ('A_101k_raw', 'A_101000_mardm_256.npz'),
        ('A_101k_ema', 'A_101000_ema_mardm_256.npz'),
        ('B_101k_raw', 'B_101000_mardm_256.npz'),
        ('B_101k_ema', 'B_101000_ema_mardm_256.npz'),
        ('C_101k_raw', 'C_101000_mardm_256.npz'),
        ('C_101k_ema', 'C_101000_ema_mardm_256.npz'),
    ]
    for tag, fname in gen_tags:
        z = np.load(GEN7_DIR / fname, allow_pickle=False)
        mots = z['normalized_motions']
        st_all = np.zeros((n_items, 2, 196, 7), np.float32)
        pts_all = np.full((n_items, 196, 2, 3, 3), np.nan, np.float32)
        j_all = []
        for i, item in enumerate(items):
            L = int(item['frames'])
            j_g = recover_from_ric(mots[i, :L].astype(np.float32) * eval_std + eval_mean)
            j_all.append(j_g)
            pot = ui.foot_potentials(b6, j_g, samples=8, seed=734101 + int(item['panel_index']))
            res = ui.infer(pot, ui_cfg)
            st_all[i, :, :L] = res['state'].astype(np.float32)
            pts_all[i, :L] = pot['mean_points'].transpose(1, 0, 2, 3).astype(np.float32)
            if int(item['panel_index']) in rep_idx_set and tag in ('A_101k_ema', 'B_101k_ema', 'C_101k_ema', 'C_101k_raw'):
                rep_traces[int(item['panel_index'])][tag] = {'state': st_all[i], 'points': pts_all[i], 'joints': j_g}
        sources_summary[tag] = summarize_episodes(collect_source_episodes(st_all, pts_all, j_all, items))
        print(f'Analyzed {tag} ({time.time()-t0:.1f}s)', flush=True)

    for r in rep_items:
        p_idx = int(r['panel_index'])
        plot_representative_motion(r, rep_traces[p_idx], OUT_DIR / f"traj_{r['category']}_{p_idx}.png")

    (OUT_DIR / 'phase8d_summary.json').write_text(json.dumps({
        'representative_items': [{'panel_index': int(r['panel_index']), 'motion_id': r['motion_id'], 'category': r['category'], 'frames': int(r['frames']), 'caption': r['caption']} for r in rep_items],
        'sources': sources_summary,
        'runtime_s': time.time() - t0,
    }, indent=2) + '\n')
    print('Saved phase8d_summary.json and 4 trajectory plots')


if __name__ == '__main__':
    main()
