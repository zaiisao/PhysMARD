#!/usr/bin/env python3
"""Phase 2: Contact instability and representation diagnostic (evaluation-only)."""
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
REPRO = Path('/home/sogang/jaehoon/MARDM/repro_workspace')
EVAL_OUT = Path('/home/sogang/.codex/worktrees/retrospective-sampler-audit/repro_workspace/.worktrees/contact-aware-physical-evaluation/experiments/contact_aware_evaluation/outputs')
B6ROOT = Path('/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance/original_raw_B6_source')
B6CK = Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
UI_PATH = Path('/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
MODELREPO = Path('/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_PATH = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
REF_NPZ = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
GEN_96K_NPZ = REPRO / 'experiments/from_scratch/generations/C_DDPM_Z0_u096000_ema_native/generated_dev_panel_256.npz'
GEN_191K_NPZ = REPRO / 'experiments/from_scratch/generations/C_DDPM_Z0_u191500_ema_native/generated_dev_panel_256.npz'

OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/representation_diagnostic'
FPS = 20.0
DT = 1.0 / FPS


def recover_from_ric(data: np.ndarray) -> np.ndarray:
    d = torch.as_tensor(data, dtype=torch.float32)
    rot = d[..., 0]
    ang = torch.zeros_like(rot)
    ang[..., 1:] = rot[..., :-1]
    ang = torch.cumsum(ang, -1)
    quat = torch.zeros(d.shape[:-1] + (4,), dtype=d.dtype)
    quat[..., 0] = torch.cos(ang)
    quat[..., 2] = torch.sin(ang)
    root = torch.zeros(d.shape[:-1] + (3,), dtype=d.dtype)
    root[..., 1:, [0, 2]] = d[..., :-1, 1:3]

    def qrot(q, v):
        shape = v.shape
        q = q.contiguous().view(-1, 4)
        v = v.contiguous().view(-1, 3)
        qv = q[:, 1:]
        uv = torch.cross(qv, v, dim=1)
        uuv = torch.cross(qv, uv, dim=1)
        return (v + 2 * (q[:, :1] * uv + uuv)).view(shape)

    mask = torch.ones_like(quat)
    mask[..., 1:] = -1
    root = qrot(quat * mask, root)
    root = torch.cumsum(root, dim=-2)
    root[..., 1] = d[..., 3]
    pos = d[..., 4:64].view(d.shape[:-1] + (-1, 3))
    qi = quat.clone()
    qi[..., 1:] *= -1
    pos = qrot(qi[..., None, :].expand(pos.shape[:-1] + (4,)), pos)
    pos[..., 0] += root[..., 0:1]
    pos[..., 2] += root[..., 2:3]
    return torch.cat((root.unsqueeze(-2), pos), dim=-2).cpu().numpy()


def runs(mask):
    e = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))


def wmean(a, w):
    q = np.isfinite(a) & np.isfinite(w) & (w > 0)
    return float(np.sum(a[q] * w[q]) / np.sum(w[q])) if q.any() else None


def smooth_linear_extrap(q: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average with linear-extrapolated boundary padding.
    Preserves linear drift exactly (fast residual = 0 for constant or linear trajectories).
    """
    N = q.shape[0]
    if window <= 1 or N <= 2:
        return q.copy()
    half = window // 2
    left = [q[0] - (half - i) * (q[1] - q[0]) for i in range(half)]
    right = [q[-1] + (i + 1) * (q[-1] - q[-2]) for i in range(half)]
    padded = np.vstack([left, q, right])
    cs = np.cumsum(np.vstack([np.zeros((1, q.shape[1])), padded]), axis=0)
    return (cs[window:] - cs[:-window]) / float(window)


def episode_instability_metrics(q_cm: np.ndarray) -> dict:
    """Compute contact-episode instability metrics for 2D horizontal trajectory q_cm [N, 2] in cm."""
    N = int(q_cm.shape[0])
    assert N >= 2 and q_cm.shape[1] == 2
    diffs = np.diff(q_cm, axis=0)
    step_dists = np.linalg.norm(diffs, axis=-1)
    path_cm = float(step_dists.sum())
    net_disp_cm = float(np.linalg.norm(q_cm[-1] - q_cm[0]))
    max_excursion_cm = float(np.linalg.norm(q_cm - q_cm[0], axis=-1).max())
    mean_speed_cm_s = float(step_dists.mean() * FPS)

    q_mean = q_cm.mean(axis=0, keepdims=True)
    rms_dev_cm = float(np.sqrt(np.mean(np.sum((q_cm - q_mean) ** 2, axis=-1))))

    t = np.arange(N, dtype=np.float64)
    if N == 2:
        detrended_rms_cm = 0.0
    else:
        t_c = t - t.mean()
        denom = float(np.sum(t_c ** 2))
        slope = np.sum(t_c[:, None] * (q_cm - q_mean), axis=0) / denom
        q_hat = q_mean + t_c[:, None] * slope[None, :]
        detrended_rms_cm = float(np.sqrt(np.mean(np.sum((q_cm - q_hat) ** 2, axis=-1))))

    # Temporal decomposition at 20 Hz: W=5 (0.25s) for N>=5, W=3 (0.15s) for N in {3,4}, exact for N=2.
    is_short = N < 5
    win = 5 if N >= 5 else (3 if N >= 3 else 1)
    q_slow = smooth_linear_extrap(q_cm, win)
    q_fast = q_cm - q_slow
    slow_diffs = np.diff(q_slow, axis=0)
    slow_path_cm = float(np.linalg.norm(slow_diffs, axis=-1).sum())
    slow_speed_cm_s = float(np.linalg.norm(slow_diffs, axis=-1).mean() * FPS)
    fast_jitter_rms_cm = float(np.sqrt(np.mean(np.sum(q_fast ** 2, axis=-1))))

    if N >= 3:
        acc = (q_cm[2:] - 2.0 * q_cm[1:-1] + q_cm[:-2]) / (DT ** 2)
        accel_cm_s2 = float(np.mean(np.linalg.norm(acc, axis=-1)))
    else:
        accel_cm_s2 = None

    return {
        'n_frames': N,
        'duration_s': float(N / FPS),
        'is_short_episode': is_short,
        'path_cm': path_cm,
        'net_disp_cm': net_disp_cm,
        'max_excursion_cm': max_excursion_cm,
        'mean_speed_cm_s': mean_speed_cm_s,
        'rms_dev_cm': rms_dev_cm,
        'detrended_rms_cm': detrended_rms_cm,
        'slow_path_cm': slow_path_cm,
        'slow_speed_cm_s': slow_speed_cm_s,
        'fast_jitter_rms_cm': fast_jitter_rms_cm,
        'accel_cm_s2': accel_cm_s2,
    }


def validate_analytical_trajectories() -> dict:
    """Validate instability metrics on constant, linear-drift, and oscillating trajectories."""
    N = 40  # 2.0 s at 20 Hz
    t = np.arange(N, dtype=np.float64) * DT

    # 1. Constant position
    q_const = np.zeros((N, 2), dtype=np.float64)
    m_const = episode_instability_metrics(q_const)
    assert np.isclose(m_const['path_cm'], 0.0)
    assert np.isclose(m_const['net_disp_cm'], 0.0)
    assert np.isclose(m_const['rms_dev_cm'], 0.0)
    assert np.isclose(m_const['detrended_rms_cm'], 0.0)
    assert np.isclose(m_const['fast_jitter_rms_cm'], 0.0)
    assert np.isclose(m_const['accel_cm_s2'], 0.0)

    # 2. Linear drift: 10 cm/s along x
    q_lin = np.column_stack([10.0 * t, np.zeros(N)])
    m_lin = episode_instability_metrics(q_lin)
    assert np.isclose(m_lin['mean_speed_cm_s'], 10.0, atol=1e-9)
    assert np.isclose(m_lin['slow_speed_cm_s'], 10.0, atol=1e-9)
    assert np.isclose(m_lin['detrended_rms_cm'], 0.0, atol=1e-9)
    assert np.isclose(m_lin['fast_jitter_rms_cm'], 0.0, atol=1e-9)
    assert np.isclose(m_lin['accel_cm_s2'], 0.0, atol=1e-9)
    assert m_lin['rms_dev_cm'] > 5.0

    # 3. Rapid oscillation: 5 Hz sine with 1.0 cm amplitude along x
    f_hz = 5.0
    amp = 1.0
    q_osc = np.column_stack([amp * np.sin(2.0 * np.pi * f_hz * t), np.zeros(N)])
    m_osc = episode_instability_metrics(q_osc)
    assert m_osc['fast_jitter_rms_cm'] > 0.5  # analytical RMS of sin is 1/sqrt(2) ~ 0.707
    assert m_osc['detrended_rms_cm'] > 0.5
    assert m_osc['accel_cm_s2'] > 400.0  # (2*pi*5)^2 * 1 * (2/pi) ~ 628 cm/s^2

    return {'constant': m_const, 'linear_drift': m_lin, 'oscillation_5hz': m_osc}


def compute_motion_metrics(states: np.ndarray, points: np.ndarray, length: int, override_states: np.ndarray = None) -> dict:
    """Compute regional B6 contact metrics and episode instability metrics for one motion.
    states: [2, T_max, 7], points: [T_max, 2, 3, 3]
    If override_states is provided, episodes and contact weights come from override_states (paired eval).
    """
    st = (override_states if override_states is not None else states)[:, :length].astype(np.float64).transpose(1, 0, 2)
    pt = points[:length].astype(np.float64)
    probs = np.stack([st[..., 1:5].sum(-1), st[..., 5:7].sum(-1)], axis=-1)  # [L, 2, 2]
    xyz = np.stack([pt[:, :, 1], pt[:, :, 2]], axis=2)  # [L, 2, 2, 3] (pad, toe_tip)

    vel = np.linalg.norm(np.diff(xyz[..., [0, 2]], axis=0), axis=-1) * FPS * 100.0
    wp = probs[:-1] * probs[1:]
    contact_speed = wmean(vel, wp)
    sep = np.maximum(xyz[..., 1], 0.0) * 1000.0
    contact_sep = wmean(sep, probs)
    coverage = float(probs.sum() / (length * 2.0))

    episodes = []
    region_summary = []
    for ri, rname in enumerate(['pad_support', 'toe_tip_support']):
        c = probs[:, :, ri]
        region_summary.append({
            'region': rname,
            'coverage_fraction': float(c.mean()),
            'contact_motion_speed_cm_s': wmean(vel[:, :, ri], wp[:, :, ri]),
            'fixed_floor_positive_separation_mm': wmean(sep[:, :, ri], c),
        })
        for side in range(2):
            for a, b in runs(c[:, side] >= 0.5):
                if b - a < 2:
                    continue
                q_cm = xyz[a:b, side, ri][:, [0, 2]] * 100.0
                ep = episode_instability_metrics(q_cm)
                ep['region'] = rname
                ep['side'] = ['left', 'right'][side]
                ep['start'] = int(a)
                ep['end_exclusive'] = int(b)
                episodes.append(ep)

    return {
        'length': int(length),
        'duration_s': float(length / FPS),
        'coverage_fraction': coverage,
        'contact_motion_speed_cm_s': contact_speed,
        'fixed_floor_positive_separation_mm': contact_sep,
        'region_metrics': region_summary,
        'episodes': episodes,
    }


def select_stratified_64(items):
    targets = {
        'walking': 20,
        'stationary': 16,
        'deliberate_foot_lift': 8,
        'running': 8,
        'jumping': 6,
        'dancing': 6,
    }
    selected = []
    for cat, k in targets.items():
        pool = [x for x in items if x.get('category') == cat]
        seen_ids = set()
        uniq = []
        for x in pool:
            if x['motion_id'] not in seen_ids:
                seen_ids.add(x['motion_id'])
                uniq.append(x)
        idx = np.linspace(0, len(uniq) - 1, k, dtype=int)
        for i in idx:
            selected.append(uniq[int(i)])
    selected.sort(key=lambda x: int(x['panel_index']))
    assert len(selected) == 64
    return selected


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)

    print('1. Validating analytical trajectories...')
    validation = validate_analytical_trajectories()
    print('   Analytical validation passed:', {k: {m: v[m] for m in ['mean_speed_cm_s', 'detrended_rms_cm', 'fast_jitter_rms_cm', 'accel_cm_s2']} for k, v in validation.items()})

    panel_items = json.loads(PANEL_PATH.read_text())['items']
    subset = select_stratified_64(panel_items)
    subset_indices = [int(x['panel_index']) for x in subset]
    (OUT_DIR / 'subset_64_manifest.json').write_text(json.dumps(subset, indent=2) + '\n')

    # Load normalizers and reference / saved generations
    train_mean = np.load(DATA_ROOT / 'Mean.npy')
    train_std = np.load(DATA_ROOT / 'Std.npy')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')

    ref_npz = np.load(REF_NPZ, allow_pickle=False)
    gen96_npz = np.load(GEN_96K_NPZ, allow_pickle=False)
    gen191_npz = np.load(GEN_191K_NPZ, allow_pickle=False)

    # Cached B6 posteriors & geometry
    rec_states_all = np.load(EVAL_OUT / 'recorded_validation_teacher_probabilities.npz', allow_pickle=False)['b6_state_probability'].astype(np.float32)
    post_npz = np.load(EVAL_OUT / 'vanilla_generation_contact_posteriors.npz', allow_pickle=False)
    geom_npz = np.load(EVAL_OUT / 'vanilla_b6_geometry_points_followup.npz', allow_pickle=False)
    gidx = {str(x): i for i, x in enumerate(geom_npz['model_names'].astype(str))}
    geom_pts = geom_npz['mean_support_points']

    # Load frozen AE for D(E(X))
    sys.path.insert(0, str(ROOT))
    from models.AE import AE_models
    ae = AE_models['AE_Model'](input_width=67)
    ae_ckpt = torch.load(AE_PATH, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ckpt['ae'])
    ae.eval()

    # Load frozen B6 teacher
    sys.path[:0] = [str(MODELREPO), str(B6ROOT.parent)]
    from original_raw_B6_source.inference import load_model
    spec = importlib.util.spec_from_file_location('ui_diag', UI_PATH)
    ui = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ui
    spec.loader.exec_module(ui)
    b6 = load_model('cpu', checkpoint=B6CK).eval()
    b6.requires_grad_(False)
    cfg = ui.Config(name='b6_eval', arm='unrestricted')

    print('2. Running AE D(E(X)) + B6 geometry, and B6 inference for 96k EMA (64 items)...')
    per_motion = []
    for k_idx, item in enumerate(subset):
        p_idx = int(item['panel_index'])
        L = int(item['frames'])
        cat = item['category']
        seed = 734101 + p_idx

        # Original recorded motion (cached B6 state & geometry)
        rec_state = rec_states_all[p_idx]
        rec_pts = geom_pts[gidx['recorded_reference'], p_idx]

        # AE reconstruction D(E(X))
        x_eval = ref_npz['normalized_motions'][p_idx, :L].astype(np.float32)
        x_phys = x_eval * eval_std + eval_mean
        x_train = (x_phys - train_mean) / train_std
        # Pad to multiple of 4 if needed by AE down_t=2
        pad_len = (4 - (L % 4)) % 4
        if pad_len > 0:
            x_in = np.pad(x_train, ((0, pad_len), (0, 0)), mode='edge')
        else:
            x_in = x_train
        with torch.no_grad():
            xt = torch.from_numpy(x_in[None, ...]).float()
            rec_train = ae.decode(ae.encode(xt)).squeeze(0).numpy()[:L]
        rec_phys = rec_train * train_std + train_mean
        joints_ae = recover_from_ric(rec_phys)
        pot_ae = ui.foot_potentials(b6, joints_ae, samples=1, seed=seed)
        ae_pts = np.full((196, 2, 3, 3), np.nan, np.float32)
        ae_pts[:L] = pot_ae['mean_points'].transpose(1, 0, 2, 3).astype(np.float32)

        # 96k EMA saved generation: run B6 inference (samples=8) + mean_points
        g96_phys = gen96_npz['normalized_motions'][p_idx, :L].astype(np.float32) * eval_std + eval_mean
        joints_96 = recover_from_ric(g96_phys)
        pot_96 = ui.foot_potentials(b6, joints_96, samples=8, seed=seed)
        res_96 = ui.infer(pot_96, cfg)
        g96_state = np.zeros((2, 196, 7), np.float32)
        g96_state[:, :L] = res_96['state'].astype(np.float32)
        g96_pts = np.full((196, 2, 3, 3), np.nan, np.float32)
        g96_pts[:L] = pot_96['mean_points'].transpose(1, 0, 2, 3).astype(np.float32)

        # 191.5k EMA saved generation (cached B6 state & geometry)
        g191_state = post_npz['C_DDPM_Z0_u191500_ema_native'][p_idx].astype(np.float32)
        g191_pts = geom_pts[gidx['C_DDPM_Z0_u191500_ema_native'], p_idx]

        m_rec = compute_motion_metrics(rec_state, rec_pts, L)
        m_ae = compute_motion_metrics(rec_state, ae_pts, L, override_states=rec_state)
        m_96 = compute_motion_metrics(g96_state, g96_pts, L)
        m_191 = compute_motion_metrics(g191_state, g191_pts, L)

        per_motion.append({
            'panel_index': p_idx,
            'motion_id': item['motion_id'],
            'category': cat,
            'length': L,
            'recorded': m_rec,
            'ae_reconstructed': m_ae,
            'ddpm_z0_96k_ema': m_96,
            'ddpm_z0_191500_ema': m_191,
        })
        if (k_idx + 1) % 16 == 0:
            print(f'   Processed {k_idx + 1}/64 items ({time.time() - t0:.1f}s)')

    # Aggregate summaries
    ep_keys = ['duration_s', 'path_cm', 'net_disp_cm', 'max_excursion_cm', 'mean_speed_cm_s',
               'rms_dev_cm', 'detrended_rms_cm', 'slow_speed_cm_s', 'fast_jitter_rms_cm', 'accel_cm_s2']
    sources = ['recorded', 'ae_reconstructed', 'ddpm_z0_96k_ema', 'ddpm_z0_191500_ema']
    summary = {'analytical_validation': validation, 'sources': {}, 'paired_ae_minus_recorded': {}, 'by_category': {}}

    for src in sources:
        all_eps = [ep for m in per_motion for ep in m[src]['episodes']]
        summary['sources'][src] = {
            'n_motions': len(per_motion),
            'n_episodes': len(all_eps),
            'n_short_episodes_lt5': sum(1 for ep in all_eps if ep['is_short_episode']),
            'mean_coverage_fraction': float(np.mean([m[src]['coverage_fraction'] for m in per_motion])),
            'mean_contact_speed_cm_s': float(np.nanmean([m[src]['contact_motion_speed_cm_s'] for m in per_motion if m[src]['contact_motion_speed_cm_s'] is not None])),
            'episode_means': {k: float(np.mean([ep[k] for ep in all_eps if ep[k] is not None])) for k in ep_keys},
            'episode_medians': {k: float(np.median([ep[k] for ep in all_eps if ep[k] is not None])) for k in ep_keys},
        }

    # Paired AE minus Recorded at episode level (identical episodes!)
    paired_deltas = {k: [] for k in ep_keys}
    paired_motion_speed = []
    for m in per_motion:
        if m['recorded']['contact_motion_speed_cm_s'] is not None and m['ae_reconstructed']['contact_motion_speed_cm_s'] is not None:
            paired_motion_speed.append(m['ae_reconstructed']['contact_motion_speed_cm_s'] - m['recorded']['contact_motion_speed_cm_s'])
        for er, ea in zip(m['recorded']['episodes'], m['ae_reconstructed']['episodes']):
            assert er['start'] == ea['start'] and er['end_exclusive'] == ea['end_exclusive'] and er['side'] == ea['side']
            for k in ep_keys:
                if er[k] is not None and ea[k] is not None:
                    paired_deltas[k].append(ea[k] - er[k])
    summary['paired_ae_minus_recorded'] = {
        'n_paired_episodes': len(paired_deltas['path_cm']),
        'mean_contact_speed_delta_cm_s': float(np.mean(paired_motion_speed)),
        'episode_mean_deltas': {k: float(np.mean(v)) for k, v in paired_deltas.items()},
        'episode_median_deltas': {k: float(np.median(v)) for k, v in paired_deltas.items()},
    }

    for cat in sorted({m['category'] for m in per_motion}):
        summary['by_category'][cat] = {}
        cm = [m for m in per_motion if m['category'] == cat]
        for src in sources:
            ceps = [ep for m in cm for ep in m[src]['episodes']]
            summary['by_category'][cat][src] = {
                'n_motions': len(cm),
                'n_episodes': len(ceps),
                'mean_coverage_fraction': float(np.mean([m[src]['coverage_fraction'] for m in cm])),
                'mean_contact_speed_cm_s': float(np.nanmean([m[src]['contact_motion_speed_cm_s'] for m in cm if m[src]['contact_motion_speed_cm_s'] is not None])),
                'episode_means': {k: float(np.mean([ep[k] for ep in ceps if ep[k] is not None])) if ceps else None for k in ep_keys},
            }

    (OUT_DIR / 'per_motion_results.json').write_text(json.dumps({'summary': summary, 'per_motion': per_motion}, indent=2) + '\n')
    print('3. Saved per_motion_results.json')

    # Generate diagnostic plots
    labels = ['Recorded', 'AE D(E(X))', 'DDPM z0 96k', 'DDPM z0 191.5k']
    colors = ['#2b5c8f', '#4e9a06', '#e67e22', '#c0392b']

    # Plot 1: Contact speed & Drift vs Jitter decomposition
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    vals_speed = [summary['sources'][s]['mean_contact_speed_cm_s'] for s in sources]
    vals_drift = [summary['sources'][s]['episode_means']['net_disp_cm'] for s in sources]
    vals_jitter = [summary['sources'][s]['episode_means']['fast_jitter_rms_cm'] for s in sources]

    axes[0].bar(labels, vals_speed, color=colors)
    axes[0].set_ylabel('Contact Speed (cm/s)')
    axes[0].set_title('Contact-Conditioned Horizontal Speed')
    axes[0].tick_params(axis='x', rotation=20)

    axes[1].bar(labels, vals_drift, color=colors)
    axes[1].set_ylabel('Net Displacement (cm)')
    axes[1].set_title('Accumulated Episode Drift')
    axes[1].tick_params(axis='x', rotation=20)

    axes[2].bar(labels, vals_jitter, color=colors)
    axes[2].set_ylabel('Fast Jitter RMS (cm)')
    axes[2].set_title('Rapid Positional Jitter (>~4 Hz)')
    axes[2].tick_params(axis='x', rotation=20)

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'contact_instability_comparison.png', dpi=160)
    plt.close(fig)

    # Plot 2: By-category contact speed (walking vs stationary vs others)
    cats = ['walking', 'stationary', 'deliberate_foot_lift', 'running', 'jumping', 'dancing']
    x = np.arange(len(cats))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, (src, lab, col) in enumerate(zip(sources, labels, colors)):
        ys = [summary['by_category'][c][src]['mean_contact_speed_cm_s'] for c in cats]
        ax.bar(x + (i - 1.5) * w, ys, width=w, label=lab, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=15)
    ax.set_ylabel('Mean Contact Speed (cm/s)')
    ax.set_title('Activity-Stratified Contact Speed (64-Item Panel)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'activity_stratified_contact_speed.png', dpi=160)
    plt.close(fig)

    print(f'Done in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
