#!/usr/bin/env python3
"""Phase 8D (corrected): Sticking-only & sliding coherent trajectory analysis on 256-item dev panel."""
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
from matplotlib.patches import Patch

ROOT = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
sys.path.insert(0, str(ROOT))
sys.path.extend([
    '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f',
    '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance',
])

from original_raw_B6_source.inference import load_model as load_b6_model
from models.AE import AE_models
from models.endpoint_reconstruction import (
    ffbs_sample_chain,
    support_point_positions_torch,
)
from experiments.from_scratch.scripts.run_representation_diagnostic import (
    recover_from_ric,
    runs,
    smooth_linear_extrap,
)

AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_PATH = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
REF_NPZ = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
GEN7_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase7_pilot/generations'
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase8d_trajectories'

FPS = 20.0
SUDDEN_STEP_CM = 1.25  # 25 cm/s threshold at 20 Hz
PAD_STICK = {1, 3}
TOE_STICK = {5}
PAD_SLIDE = {2, 4}
TOE_SLIDE = {6}


def infer_coherent_paths_and_points(b6_model, ui_module, joints_clean: np.ndarray, cfg, seed: int, geom_override=None):
    """Sample coherent B6 (state_path, level_path, geom) and compute support points [L, 2, 3, 3] in meters."""
    pot = ui_module.foot_potentials(b6_model, joints_clean, samples=1, seed=seed)
    levels, _ = ui_module.candidate_levels(pot['mean_points'], cfg)
    hyps = ui_module.hypotheses(levels, cfg)
    T = pot['frames']
    dev = pot['height'].device

    prior_score = torch.as_tensor([ui_module.log_prior_H(levels, H, cfg) for H in hyps], dtype=torch.float64, device=dev)
    prior_score = prior_score - torch.logsumexp(prior_score, dim=0)

    log_w, aug_pots = [], []
    for i, H in enumerate(hyps):
        init_h, frame_h, edge_h = ui_module.augmented_potentials(pot, [levels[j] for j in H], cfg)
        log_z, _, _ = ui_module.forward_backward(init_h, frame_h, edge_h)
        log_w.append(prior_score[i] + log_z.sum())
        aug_pots.append((H, init_h, frame_h, edge_h))

    w_h = torch.softmax(torch.stack(log_w), dim=0)
    b = ui_module.make_batch(joints_clean, dev)
    if geom_override is None:
        geom_gen = torch.Generator(device=dev).manual_seed(int(seed))
        params = b6_model.encode(b['ankle'], b['toe'], b['lengths'])
        sides = b['sides']
        noise = torch.randn((1, 2, 6), generator=geom_gen, device=dev, dtype=b['ankle'].dtype)
        geom, _ = b6_model.geometry_posterior.sample_and_kl(
            params, b6_model.geometry_mean[sides], b6_model.geometry_cov[sides], noise
        )
        geom = geom.squeeze(0).detach()
    else:
        geom = geom_override

    path_gen = torch.Generator(device=dev).manual_seed(int(seed) + 1)
    h_idx = int(torch.multinomial(w_h, 1, generator=path_gen).item())
    H, init_h, frame_h, edge_h = aug_pots[h_idx]
    kh = len(H)
    K = 7 * kh
    lengths = torch.tensor([T, T], dtype=torch.long, device=dev)
    flat_paths = ffbs_sample_chain(
        init_h.reshape(2, K),
        frame_h.reshape(2, T, K),
        edge_h.reshape(2, T - 1, K, K),
        lengths,
        generator=path_gen,
    ).cpu().numpy()

    st_paths = np.zeros((2, T), dtype=np.int64)
    lv_paths = np.zeros((2, T), dtype=np.int64)
    for side in range(2):
        st_paths[side] = flat_paths[side] // kh
        lv_idx = flat_paths[side] % kh
        lv_paths[side] = np.asarray([H[j] for j in lv_idx], dtype=np.int64)

    pts = support_point_positions_torch(b['ankle'], b['toe'], geom).permute(1, 0, 2, 3).cpu().numpy().astype(np.float32)
    return st_paths, lv_paths, geom, pts


def coherent_episodes_for_states(state_path: np.ndarray, level_path: np.ndarray, pad_states: set, toe_states: set):
    """Extract coherent episodes (landmark_idx, start, end_exclusive) splitting on state/landmark/level changes."""
    T = len(state_path)
    episodes = []
    cur_lm, cur_lv, start = 0, -1, 0
    for t in range(T):
        s = int(state_path[t])
        lv = int(level_path[t])
        lm = 1 if s in pad_states else (2 if s in toe_states else 0)
        if lm == 0:
            if cur_lm != 0:
                episodes.append((cur_lm, start, t))
                cur_lm = 0
        else:
            if cur_lm == 0:
                cur_lm, cur_lv, start = lm, lv, t
            elif lm != cur_lm or lv != cur_lv:
                episodes.append((cur_lm, start, t))
                cur_lm, cur_lv, start = lm, lv, t
    if cur_lm != 0:
        episodes.append((cur_lm, start, T))
    return episodes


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

    if N >= 3:
        mags = step_norms[:-1] * step_norms[1:]
        valid = mags > 1e-8
        step_cos = float(np.mean(np.sum(diffs[:-1][valid] * diffs[1:][valid], axis=-1) / mags[valid])) if valid.any() else 0.0
    else:
        step_cos = 0.0

    # Centered moving-average decomposition (linear boundary extrapolation):
    # win=5 (0.25s at 20 Hz, ~4 Hz cutoff) for N>=5, win=3 for N in {3,4}, win=1 for N=2.
    win = 5 if N >= 5 else (3 if N >= 3 else 1)
    q_slow = smooth_linear_extrap(pts_ep, win)
    q_fast = pts_ep - q_slow
    fast_jitter_rms_cm = float(np.sqrt(np.mean(np.sum(q_fast ** 2, axis=-1))))

    # Sudden displacement events (> 1.25 cm/frame = 25 cm/s at 20 Hz)
    sudden_mask = step_norms > SUDDEN_STEP_CM
    sudden_rate = float(np.mean(sudden_mask))
    sudden_mag = float(np.mean(step_norms[sudden_mask])) if sudden_mask.any() else 0.0

    r_net = root_ep[-1] - root_ep[0]
    l_net = local_ep[-1] - local_ep[0]
    r_path = float(np.linalg.norm(np.diff(root_ep, axis=0), axis=-1).sum())
    l_path = float(np.linalg.norm(np.diff(local_ep, axis=0), axis=-1).sum())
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
        'root_net_cm': float(np.linalg.norm(r_net)),
        'local_net_cm': float(np.linalg.norm(l_net)),
        'root_path_cm': r_path,
        'local_path_cm': l_path,
        'interaction_cm2': interaction_cm2,
    }


def collect_coherent_episodes(st_list, lv_list, pts_list, joints_list, items, pad_states, toe_states):
    """Collect coherent episodes (len>=2) and frame coverage across 256 items."""
    episodes = []
    total_foot_frames = 0
    covered_frames_ge2 = 0
    covered_frames_all = 0
    for i, item in enumerate(items):
        L = int(item['frames'])
        total_foot_frames += 2 * L
        st = st_list[i]   # [2, L]
        lv = lv_list[i]   # [2, L]
        pt = pts_list[i]  # [L, 2, 3, 3]
        root_xz = joints_list[i][:L, 0, [0, 2]].astype(np.float64) * 100.0
        for side in range(2):
            in_target = np.isin(st[side], list(pad_states | toe_states))
            covered_frames_all += int(in_target.sum())
            for lm, a, b in coherent_episodes_for_states(st[side], lv[side], pad_states, toe_states):
                if b - a < 2:
                    continue
                covered_frames_ge2 += (b - a)
                pts_ep = pt[a:b, side, lm][:, [0, 2]].astype(np.float64) * 100.0
                root_ep = root_xz[a:b]
                st_ep = episode_trajectory_stats(pts_ep, root_ep)
                st_ep['category'] = item.get('category', 'other')
                st_ep['panel_index'] = int(item['panel_index'])
                st_ep['region'] = 'pad' if lm == 1 else 'toe_tip'
                st_ep['side'] = ['left', 'right'][side]
                st_ep['start'] = int(a)
                st_ep['end'] = int(b)
                episodes.append(st_ep)
    cov = {
        'total_foot_frames': int(total_foot_frames),
        'covered_frames_all': int(covered_frames_all),
        'covered_frames_ge2': int(covered_frames_ge2),
        'coverage_all': float(covered_frames_all / max(total_foot_frames, 1)),
        'coverage_ge2': float(covered_frames_ge2 / max(total_foot_frames, 1)),
    }
    return episodes, cov


def summarize_episodes(eps, cov=None):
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
    out = {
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
    if cov is not None:
        out['coverage'] = cov
    return out


def paired_motion_bootstrap_ci(eps_c, eps_ref, items, category=None, n_boot=2000, seed=42):
    """Paired motion-level bootstrap 95% CI for (C - ref) over common valid motions."""
    metrics = ['net_disp_cm', 'path_cm', 'max_excursion_cm', 'fast_jitter_rms_cm', 'sudden_event_frac', 'dir_consistency']
    by_m_c, by_m_r = {}, {}
    for e in eps_c:
        if category is None or e['category'] == category:
            by_m_c.setdefault(e['panel_index'], []).append(e)
    for e in eps_ref:
        if category is None or e['category'] == category:
            by_m_r.setdefault(e['panel_index'], []).append(e)

    common = sorted(set(by_m_c.keys()) & set(by_m_r.keys()))
    if not common:
        return {'n_common_motions': 0}

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    res = {'n_common_motions': len(common)}
    for m in metrics:
        diffs = np.array([
            np.mean([e[m] for e in by_m_c[idx]]) - np.mean([e[m] for e in by_m_r[idx]])
            for idx in common
        ], dtype=np.float64)
        bmeans = diffs[boot_idx].mean(axis=1)
        res[m] = {
            'mean_diff': float(diffs.mean()),
            'ci95_low': float(np.percentile(bmeans, 2.5)),
            'ci95_high': float(np.percentile(bmeans, 97.5)),
        }
    return res


def plot_representative_motion(item, traces, out_path):
    """Plot 6 trajectory panels + bottom contact-state strip showing each model's own inferred contact states."""
    p_idx = int(item['panel_index'])
    L = int(item['frames'])
    t = np.arange(L) / FPS

    fig = plt.figure(figsize=(15.5, 10.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.55], hspace=0.35, wspace=0.25)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)])
    ax_st = fig.add_subplot(gs[2, :])

    colors = {
        'Recorded': '#1f77b4',
        'AE D(E(X))': '#2ca02c',
        'A_101k_ema': '#7f7f7f',
        'B_101k_ema': '#ff7f0e',
        'C_101k_ema': '#d62728',
        'C_101k_raw': '#9467bd',
    }

    rec_st = traces['Recorded']['st_path']  # [2, L]
    c_l = int(np.isin(rec_st[0], [1, 2, 3, 4, 5, 6]).sum())
    c_r = int(np.isin(rec_st[1], [1, 2, 3, 4, 5, 6]).sum())
    side = 0 if c_l >= c_r else 1
    sname = 'Left' if side == 0 else 'Right'

    all_xz = []
    for tr in traces.values():
        pad_xz = tr['points'][:L, side, 1, [0, 2]] * 100.0
        all_xz.append(pad_xz - pad_xz[0:1])
    lim = max(float(np.abs(np.vstack(all_xz)).max()) * 1.1, 10.0)

    for name, tr in traces.items():
        col = colors[name]
        pad_xz = tr['points'][:L, side, 1, [0, 2]] * 100.0
        pad_rel = pad_xz - pad_xz[0:1]
        root_xz = tr['joints'][:L, 0, [0, 2]] * 100.0
        root_rel = root_xz - root_xz[0:1]
        local_rel = pad_rel - root_rel

        pad_slow = smooth_linear_extrap(pad_rel, 5)
        pad_fast = pad_rel - pad_slow

        axes[0, 0].plot(pad_rel[:, 0], pad_rel[:, 1], label=name, color=col, linewidth=1.3, alpha=0.85)
        axes[0, 1].plot(t, pad_rel[:, 0], color=col, linewidth=1.2, alpha=0.85)
        axes[0, 2].plot(t, pad_rel[:, 1], color=col, linewidth=1.2, alpha=0.85)
        low_spd = np.linalg.norm(np.diff(pad_slow, axis=0), axis=-1) * FPS
        fast_norm = np.linalg.norm(pad_fast, axis=-1)
        axes[1, 0].plot(t[:-1], low_spd, color=col, linewidth=1.1, alpha=0.8)
        axes[1, 1].plot(t, fast_norm, color=col, linewidth=1.1, alpha=0.8)
        axes[1, 2].plot(t, np.linalg.norm(root_rel, axis=-1), color=col, linestyle='-', linewidth=1.1, alpha=0.85)
        axes[1, 2].plot(t, np.linalg.norm(local_rel, axis=-1), color=col, linestyle='--', linewidth=1.0, alpha=0.7)

    # Bottom contact-state strip: each model's own coherent B6 state_path on primary side
    model_names = list(traces.keys())
    for row_i, name in enumerate(model_names):
        st_s = traces[name]['st_path'][side]
        stick_m = np.isin(st_s, [1, 3, 5])
        slide_m = np.isin(st_s, [2, 4, 6])
        for a, b in runs(stick_m):
            ax_st.barh(row_i, (b - a) / FPS, left=a / FPS, height=0.72, color='#2ca02c', alpha=0.8)
        for a, b in runs(slide_m):
            ax_st.barh(row_i, (b - a) / FPS, left=a / FPS, height=0.72, color='#ff7f0e', alpha=0.85)
    ax_st.set_yticks(range(len(model_names)))
    ax_st.set_yticklabels(model_names, fontsize=8)
    ax_st.set_xlim(0, L / FPS)
    ax_st.invert_yaxis()
    ax_st.set_xlabel('Time (s)')
    ax_st.set_title(f'Own Inferred B6 Contact States ({sname} Foot)', fontsize=9.5)
    ax_st.legend(
        handles=[
            Patch(facecolor='#2ca02c', alpha=0.8, label='Sticking (states 1,3,5)'),
            Patch(facecolor='#ff7f0e', alpha=0.85, label='Sliding (states 2,4,6)'),
            Patch(facecolor='white', edgecolor='#cccccc', label='Airborne (state 0)'),
        ],
        fontsize=7.5, loc='upper right', ncol=3,
    )

    axes[0, 0].set_xlim(-lim, lim); axes[0, 0].set_ylim(-lim, lim); axes[0, 0].set_aspect('equal')
    axes[0, 0].set_title(f'World X-Z ({sname} PAD, cm)')
    axes[0, 0].set_xlabel('X (cm)'); axes[0, 0].set_ylabel('Z (cm)')
    axes[0, 0].legend(fontsize=7, loc='best')

    axes[0, 1].set_title('X Displacement vs Time (cm)'); axes[0, 1].set_xlabel('Time (s)')
    axes[0, 2].set_title('Z Displacement vs Time (cm)'); axes[0, 2].set_xlabel('Time (s)')
    axes[1, 0].set_title('Low-Freq Speed (<=~4 Hz, cm/s)'); axes[1, 0].set_xlabel('Time (s)')
    axes[1, 1].set_title('High-Freq Jitter Norm (>~4 Hz, cm)'); axes[1, 1].set_xlabel('Time (s)')
    axes[1, 2].set_title('Root (solid) vs Local Foot (dash) Disp (cm)'); axes[1, 2].set_xlabel('Time (s)')

    fig.suptitle(f"[{item['category']}] panel_idx={p_idx} ({item['motion_id']}): {item['caption'][:75]}", fontsize=10.5)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)

    # Preserve existing all-contact results if present
    summary_path = OUT_DIR / 'phase8d_summary.json'
    preserved_all_contact = None
    if summary_path.exists():
        old_json = json.loads(summary_path.read_text())
        preserved_all_contact = old_json.get('sources') or old_json.get('all_contact')

    items = json.loads(PANEL_PATH.read_text())['items']
    n_items = len(items)
    train_mean, train_std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')
    ref_npz = np.load(REF_NPZ, allow_pickle=False)

    spec = importlib.util.spec_from_file_location('ui_8d', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_8d', arm='unrestricted')

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval()

    # 1. Recorded & AE paired with identical recorded geometry + coherent contact paths
    rec_joints, ae_joints = [], []
    rec_st, rec_lv, rec_pts, rec_geoms = [], [], [], []
    ae_pts = []
    for i, item in enumerate(items):
        L = int(item['frames'])
        seed = 734101 + int(item['panel_index'])
        x_phys = ref_npz['normalized_motions'][i, :L].astype(np.float32) * eval_std + eval_mean
        j_rec = recover_from_ric(x_phys)
        rec_joints.append(j_rec)
        stp, lvp, geom_rec, pts_rec = infer_coherent_paths_and_points(b6, ui, j_rec, ui_cfg, seed=seed)
        rec_st.append(stp); rec_lv.append(lvp); rec_geoms.append(geom_rec); rec_pts.append(pts_rec)

        x_tr = (x_phys - train_mean) / train_std
        pad_len = (4 - (L % 4)) % 4
        x_in = np.pad(x_tr, ((0, pad_len), (0, 0)), mode='edge') if pad_len > 0 else x_tr
        rec_tr = ae.decode(ae.encode(torch.from_numpy(x_in[None, ...]).float())).squeeze(0).numpy()[:L]
        j_ae = recover_from_ric(rec_tr * train_std + train_mean)
        ae_joints.append(j_ae)
        b_ae = ui.make_batch(j_ae, torch.device('cpu'))
        pts_ae = support_point_positions_torch(b_ae['ankle'], b_ae['toe'], geom_rec).permute(1, 0, 2, 3).cpu().numpy().astype(np.float32)
        ae_pts.append(pts_ae)
    print(f'Computed Recorded & paired AE coherent B6 ({time.time()-t0:.1f}s)', flush=True)

    stick_eps_by_src, slide_eps_by_src = {}, {}
    sticking_summary, sliding_summary = {}, {}

    eps_r_st, cov_r_st = collect_coherent_episodes(rec_st, rec_lv, rec_pts, rec_joints, items, PAD_STICK, TOE_STICK)
    eps_r_sl, cov_r_sl = collect_coherent_episodes(rec_st, rec_lv, rec_pts, rec_joints, items, PAD_SLIDE, TOE_SLIDE)
    stick_eps_by_src['Recorded'] = eps_r_st; slide_eps_by_src['Recorded'] = eps_r_sl
    sticking_summary['Recorded'] = summarize_episodes(eps_r_st, cov_r_st)
    sliding_summary['Recorded'] = summarize_episodes(eps_r_sl, cov_r_sl)

    eps_a_st, cov_a_st = collect_coherent_episodes(rec_st, rec_lv, ae_pts, ae_joints, items, PAD_STICK, TOE_STICK)
    eps_a_sl, cov_a_sl = collect_coherent_episodes(rec_st, rec_lv, ae_pts, ae_joints, items, PAD_SLIDE, TOE_SLIDE)
    stick_eps_by_src['AE_reconstructed'] = eps_a_st; slide_eps_by_src['AE_reconstructed'] = eps_a_sl
    sticking_summary['AE_reconstructed'] = summarize_episodes(eps_a_st, cov_a_st)
    sliding_summary['AE_reconstructed'] = summarize_episodes(eps_a_sl, cov_a_sl)

    walk_items = sorted([x for x in items if x.get('category') == 'walking'], key=lambda x: int(x['frames']))
    stat_items = sorted([x for x in items if x.get('category') == 'stationary'], key=lambda x: int(x['frames']))
    rep_items = [walk_items[len(walk_items) // 4], walk_items[3 * len(walk_items) // 4], stat_items[len(stat_items) // 4], stat_items[3 * len(stat_items) // 4]]
    rep_idx_set = {int(r['panel_index']) for r in rep_items}
    rep_traces = {int(r['panel_index']): {
        'Recorded': {'st_path': rec_st[int(r['panel_index'])], 'points': rec_pts[int(r['panel_index'])], 'joints': rec_joints[int(r['panel_index'])]},
        'AE D(E(X))': {'st_path': rec_st[int(r['panel_index'])], 'points': ae_pts[int(r['panel_index'])], 'joints': ae_joints[int(r['panel_index'])]},
    } for r in rep_items}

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
        st_all, lv_all, pts_all, j_all = [], [], [], []
        for i, item in enumerate(items):
            L = int(item['frames'])
            j_g = recover_from_ric(mots[i, :L].astype(np.float32) * eval_std + eval_mean)
            stp, lvp, _, pts_g = infer_coherent_paths_and_points(b6, ui, j_g, ui_cfg, seed=734101 + int(item['panel_index']))
            st_all.append(stp); lv_all.append(lvp); pts_all.append(pts_g); j_all.append(j_g)
            if int(item['panel_index']) in rep_idx_set and tag in {'A_101k_ema', 'B_101k_ema', 'C_101k_raw', 'C_101k_ema'}:
                rep_traces[int(item['panel_index'])][tag] = {'st_path': stp, 'points': pts_g, 'joints': j_g}

        eps_st, cov_st = collect_coherent_episodes(st_all, lv_all, pts_all, j_all, items, PAD_STICK, TOE_STICK)
        eps_sl, cov_sl = collect_coherent_episodes(st_all, lv_all, pts_all, j_all, items, PAD_SLIDE, TOE_SLIDE)
        stick_eps_by_src[tag] = eps_st; slide_eps_by_src[tag] = eps_sl
        sticking_summary[tag] = summarize_episodes(eps_st, cov_st)
        sliding_summary[tag] = summarize_episodes(eps_sl, cov_sl)
        print(f'Analyzed {tag} ({time.time()-t0:.1f}s)', flush=True)

    # Paired motion-level bootstrap 95% CIs (sticking-only)
    paired_cis = {}
    for pair_name, c_tag, r_tag in [
        ('C_ema_vs_A_ema', 'C_101k_ema', 'A_101k_ema'),
        ('C_ema_vs_B_ema', 'C_101k_ema', 'B_101k_ema'),
        ('C_raw_vs_A_raw', 'C_101k_raw', 'A_101k_raw'),
        ('C_raw_vs_B_raw', 'C_101k_raw', 'B_101k_raw'),
    ]:
        paired_cis[pair_name] = {
            'overall': paired_motion_bootstrap_ci(stick_eps_by_src[c_tag], stick_eps_by_src[r_tag], items, category=None),
            'walking': paired_motion_bootstrap_ci(stick_eps_by_src[c_tag], stick_eps_by_src[r_tag], items, category='walking'),
            'stationary': paired_motion_bootstrap_ci(stick_eps_by_src[c_tag], stick_eps_by_src[r_tag], items, category='stationary'),
        }

    for r in rep_items:
        p_idx = int(r['panel_index'])
        plot_representative_motion(r, rep_traces[p_idx], OUT_DIR / f"traj_{r['category']}_{p_idx}.png")

    out_summary = {
        'representative_items': rep_items,
        'sticking': sticking_summary,
        'sliding': sliding_summary,
        'all_contact': preserved_all_contact,
        'paired_bootstrap_ci_sticking': paired_cis,
        'runtime_s': float(time.time() - t0),
    }
    summary_path.write_text(json.dumps(out_summary, indent=2))
    print(f'Saved corrected phase8d_summary.json and 4 trajectory plots ({time.time()-t0:.1f}s)')


if __name__ == '__main__':
    main()
