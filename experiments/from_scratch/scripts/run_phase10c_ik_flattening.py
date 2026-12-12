#!/usr/bin/env python3
"""Phase 10C: Temporal IK flattening on real recorded staircases (009035, 005285) and 256-item dev panel."""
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
from matplotlib.animation import FuncAnimation, PillowWriter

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
    recover_from_ric_torch,
    support_point_positions_torch,
)
from models.flatten_ik import (
    flatten,
    joints_to_hml67_from_reference,
    support_points,
)
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import (
    PAD_STICK,
    TOE_STICK,
    coherent_episodes_for_states,
)

AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_PATH = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
SRC_NPZ = ROOT / 'experiments/from_scratch/diagnostics/phase9_pilot/generations/Q_103000_ema_mardm_256.npz'
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase10c_ik_flattening'

FPS = 20.0
LEG_JOINTS = [1, 2, 4, 5, 7, 8, 10, 11]
UPPER_JOINTS = [0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
HML_CHAINS = [
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
]
BONE_PAIRS = [(c[i], c[i + 1]) for c in HML_CHAINS for i in range(len(c) - 1)]


def infer_b6_with_levels(b6_model, ui_module, joints: np.ndarray, cfg, seed: int):
    """Unrestricted B6 inference returning coherent st_path, lv_idx_path, observed_heights_m [2, T], geom [2, 6], pts."""
    pot = ui_module.foot_potentials(b6_model, joints, samples=1, seed=seed)
    levels_cand, _ = ui_module.candidate_levels(pot['mean_points'], cfg)
    hyps = ui_module.hypotheses(levels_cand, cfg)
    T = pot['frames']
    dev = pot['height'].device

    prior_score = torch.as_tensor([ui_module.log_prior_H(levels_cand, H, cfg) for H in hyps], dtype=torch.float64, device=dev)
    prior_score = prior_score - torch.logsumexp(prior_score, dim=0)

    log_w, aug_pots = [], []
    for i, H in enumerate(hyps):
        init_h, frame_h, edge_h = ui_module.augmented_potentials(pot, [levels_cand[j] for j in H], cfg)
        log_z, _, _ = ui_module.forward_backward(init_h, frame_h, edge_h)
        log_w.append(prior_score[i] + log_z.sum())
        aug_pots.append((H, init_h, frame_h, edge_h))

    w_h = torch.softmax(torch.stack(log_w), dim=0)
    b = ui_module.make_batch(joints, dev)
    geom_gen = torch.Generator(device=dev).manual_seed(int(seed))
    params = b6_model.encode(b['ankle'], b['toe'], b['lengths'])
    sides = b['sides']
    noise = torch.randn((1, 2, 6), generator=geom_gen, device=dev, dtype=b['ankle'].dtype)
    geom, _ = b6_model.geometry_posterior.sample_and_kl(
        params, b6_model.geometry_mean[sides], b6_model.geometry_cov[sides], noise
    )
    geom = geom.squeeze(0).detach()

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

    obs_heights = np.asarray(levels_cand, dtype=np.float64)[lv_paths]
    pts = support_point_positions_torch(b['ankle'], b['toe'], geom).permute(1, 0, 2, 3).cpu().numpy().astype(np.float32)
    return st_paths, lv_paths, obs_heights, geom, pts


def bone_lengths(j: np.ndarray) -> np.ndarray:
    return np.stack([np.linalg.norm(j[:, u] - j[:, v], axis=-1) for u, v in BONE_PAIRS], axis=-1)


def eval_condition(j: np.ndarray, j_ref: np.ndarray, st: np.ndarray, lv: np.ndarray, geom_np: np.ndarray) -> dict:
    T = j.shape[0]
    pts = support_points(j, geom_np)
    lo = pts[..., 1].min(2).T  # [2, T]
    contact = st != 0
    air = ~contact

    vy = np.diff(j[:, 0, 1]) * FPS * 100.0
    ay = np.diff(vy) * FPS
    jy = np.diff(ay) * FPS

    j_diff = np.linalg.norm(j - j_ref, axis=-1) * 100.0  # [T, 22] cm
    bone_diff_mm = float(np.max(np.abs(bone_lengths(j) - bone_lengths(j_ref))) * 1000.0)

    stick_nets, stick_paths = [], []
    for s in range(2):
        for lm, a, b in coherent_episodes_for_states(st[s], lv[s], PAD_STICK, TOE_STICK):
            if b - a >= 2:
                ph = pts[a:b, s, lm][:, [0, 2]] * 100.0
                stick_nets.append(float(np.linalg.norm(ph[-1] - ph[0])))
                stick_paths.append(float(np.linalg.norm(np.diff(ph, axis=0), axis=-1).sum()))

    return {
        'contact_abs_mean_mm': float(np.mean(np.abs(lo[contact])) * 1000.0) if contact.any() else 0.0,
        'contact_abs_max_mm': float(np.max(np.abs(lo[contact])) * 1000.0) if contact.any() else 0.0,
        'all_sole_mean_pen_mm': float(np.maximum(-pts[..., 1], 0.0).mean() * 1000.0),
        'all_sole_max_pen_mm': float(np.maximum(-pts[..., 1], 0.0).max() * 1000.0),
        'bone_length_max_diff_mm': bone_diff_mm,
        'root_vy_mean_cm_s': float(np.abs(vy).mean()) if vy.size else 0.0,
        'root_ay_mean_cm_s2': float(np.abs(ay).mean()) if ay.size else 0.0,
        'root_jy_mean_cm_s3': float(np.abs(jy).mean()) if jy.size else 0.0,
        'stick_net_disp_cm': float(np.mean(stick_nets)) if stick_nets else None,
        'stick_path_cm': float(np.mean(stick_paths)) if stick_paths else None,
        'overall_mpjpe_cm': float(j_diff.mean()),
        'leg_mpjpe_cm': float(j_diff[:, LEG_JOINTS].mean()),
        'upper_body_mpjpe_cm': float(j_diff[:, UPPER_JOINTS].mean()),
        'airborne_coverage': float(air.sum() / (2 * T)),
        'max_airborne_lowest_cm': float(np.max(lo[air]) * 100.0) if air.any() else None,
        'mean_airborne_lowest_cm': float(np.mean(lo[air]) * 100.0) if air.any() else None,
    }


def save_4cond_animation(title: str, jA, jB, jC, jD, geom_np, out_gif: Path):
    T = jA.shape[0]
    t_arr = np.arange(T) / FPS
    pts_list = [support_points(j, geom_np) for j in (jA, jB, jC, jD)]
    min_y_list = [p[..., 1].min(axis=(1, 2)) * 100.0 for p in pts_list]

    all_z = np.concatenate([j[:, :, 2] for j in (jA, jB, jC, jD)])
    all_y = np.concatenate([j[:, :, 1] for j in (jA, jB, jC, jD)])
    z_min, z_max = float(all_z.min()) - 0.3, float(all_z.max()) + 0.3
    y_min, y_max = min(float(all_y.min()) - 0.1, -0.15), max(float(all_y.max()) + 0.15, 1.8)

    fig = plt.figure(figsize=(15.5, 6.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.4, 0.8], hspace=0.35, wspace=0.22)
    skel_axes = [fig.add_subplot(gs[0, c]) for c in range(4)]
    ax_h = fig.add_subplot(gs[1, :])

    titles = ['A: Original', 'B: Global Lowest Sub', 'C: Temporal IK', 'D: IK + AE Round-Trip']
    j_list = [jA, jB, jC, jD]
    lines_by_ax = []
    for ax, ttl in zip(skel_axes, titles):
        ax.axhline(0.0, color='#2ca02c', linestyle='--', lw=1.2)
        ax.set_xlim(z_min, z_max); ax.set_ylim(y_min, y_max); ax.set_aspect('equal')
        ax.set_title(ttl, fontsize=9); ax.set_xlabel('Z (m)'); ax.set_ylabel('Y (m)')
        lines = [ax.plot([], [], '-', lw=1.8, color='#1f77b4')[0] for _ in HML_CHAINS]
        pts_sc = ax.plot([], [], 'o', ms=3.5, color='#d62728')[0]
        lines_by_ax.append((lines, pts_sc))

    cols = ['#7f7f7f', '#ff7f0e', '#1f77b4', '#2ca02c']
    ax_h.axhline(0.0, color='#2ca02c', linestyle='--', lw=1.0)
    for lbl, my, col in zip(['A: Orig', 'B: Global', 'C: IK', 'D: IK+AE'], min_y_list, cols):
        ax_h.plot(t_arr, my, label=lbl, color=col, lw=1.3, alpha=0.9)
    vline = ax_h.axvline(0.0, color='black', lw=1.0)
    ax_h.set_xlim(0, T / FPS)
    ax_h.set_xlabel('Time (s)'); ax_h.set_ylabel('Lowest Sole Y (cm)')
    ax_h.set_title('Lowest B6 Sole Support Height vs. Target Floor (y = 0)', fontsize=9.5)
    ax_h.legend(fontsize=8, loc='upper right')
    fig.suptitle(title, fontsize=10)

    frame_idx = list(range(0, T, 2))
    def update(fi):
        ti = frame_idx[fi]
        for (lines, pts_sc), j_src in zip(lines_by_ax, j_list):
            for ln, ch in zip(lines, HML_CHAINS):
                ln.set_data(j_src[ti, ch, 2], j_src[ti, ch, 1])
            pts_sc.set_data(j_src[ti, [7, 8, 10, 11], 2], j_src[ti, [7, 8, 10, 11], 1])
        vline.set_xdata([t_arr[ti], t_arr[ti]])
        return []

    anim = FuncAnimation(fig, update, frames=len(frame_idx), interval=100, blit=False)
    anim.save(str(out_gif), writer=PillowWriter(fps=10))
    plt.close(fig)


def process_sequence(phys_A: np.ndarray, label: str, category: str, seed: int, b6, ui, ui_cfg, ae, mean, std, device):
    L = int(phys_A.shape[0])
    j_A = recover_from_ric_torch(torch.from_numpy(phys_A)[None].float()).squeeze(0).numpy()
    st_A, lv_A, obs_h_A, geom_A, _ = infer_b6_with_levels(b6, ui, j_A, ui_cfg, seed=seed)
    geom_np = geom_A.cpu().numpy()
    pts_A = support_points(j_A, geom_np)
    lowest_A = pts_A[..., 1].min(axis=(1, 2))

    # B: Global support-height subtraction (per-frame lowest sole subtraction as in physmard_flatten_ik.py)
    j_B = j_A.copy()
    j_B[:, :, 1] -= lowest_A[:, None]

    # C: Temporal IK flattening
    try:
        j_C, ik_info, _ = flatten(j_A, st_A, geom_np, levels=obs_h_A, floor=0.0)
        feasible = True
        infeas_reason = None
    except Exception as exc:
        feasible = False
        infeas_reason = f'{type(exc).__name__}: {exc}'
        return {
            'label': label, 'category': category, 'frames': L,
            'feasible': False, 'infeasible_reason': infeas_reason,
            'obs_height_range_cm': float(np.ptp(obs_h_A[st_A != 0]) * 100.0) if (st_A != 0).any() else 0.0,
        }, None

    def ae_rt(phys_in: np.ndarray) -> np.ndarray:
        x_tr = (phys_in - mean) / std
        pad_len = (4 - (L % 4)) % 4
        x_pad = np.pad(x_tr, ((0, pad_len), (0, 0)), mode='edge') if pad_len > 0 else x_tr
        with torch.no_grad():
            xt = torch.from_numpy(x_pad[None]).to(device=device, dtype=torch.float32)
            rec = ae.decode(ae.encode(xt)).squeeze(0).cpu().numpy()[:L]
        return rec * std + mean

    phys_C = joints_to_hml67_from_reference(phys_A, j_C)
    phys_D = ae_rt(phys_C)
    phys_E = ae_rt(phys_A)
    j_D = recover_from_ric_torch(torch.from_numpy(phys_D)[None].float()).squeeze(0).numpy()
    j_E = recover_from_ric_torch(torch.from_numpy(phys_E)[None].float()).squeeze(0).numpy()

    conds = {'A_orig': j_A, 'B_global': j_B, 'C_ik': j_C, 'D_ik_ae': j_D, 'E_ae_ctrl': j_E}
    frozen_eval, reinfer_eval = {}, {}
    for cname, jj in conds.items():
        frozen_eval[cname] = eval_condition(jj, j_A, st_A, lv_A, geom_np)
        if cname == 'A_orig':
            reinfer_eval[cname] = frozen_eval[cname]
        else:
            st_r, lv_r, _, geom_r, _ = infer_b6_with_levels(b6, ui, jj, ui_cfg, seed=seed)
            reinfer_eval[cname] = eval_condition(jj, j_A, st_r, lv_r, geom_r.cpu().numpy())

    # AE round-trip residual error D vs C
    dc_diff_cm = float(np.linalg.norm(j_D - j_C, axis=-1).mean() * 100.0)
    ea_diff_cm = float(np.linalg.norm(j_E - j_A, axis=-1).mean() * 100.0)

    rec = {
        'label': label,
        'category': category,
        'frames': L,
        'feasible': True,
        'infeasible_reason': None,
        'ik_info': ik_info,
        'obs_height_range_cm': float(np.ptp(obs_h_A[st_A != 0]) * 100.0) if (st_A != 0).any() else 0.0,
        'ae_roundtrip_D_vs_C_mpjpe_cm': dc_diff_cm,
        'ae_roundtrip_E_vs_A_mpjpe_cm': ea_diff_cm,
        'frozen': frozen_eval,
        'reinferred': reinfer_eval,
    }
    traces = {'jA': j_A, 'jB': j_B, 'jC': j_C, 'jD': j_D, 'geom_np': geom_np}
    return rec, traces


def aggregate_records(recs):
    feas = [r for r in recs if r['feasible']]
    infeas = [{'label': r['label'], 'category': r['category'], 'reason': r['infeasible_reason']} for r in recs if not r['feasible']]
    if not feas:
        return {'n_total': len(recs), 'n_feasible': 0, 'n_infeasible': len(infeas), 'infeasible': infeas}
    out = {
        'n_total': len(recs),
        'n_feasible': len(feas),
        'n_infeasible': len(infeas),
        'infeasible': infeas,
        'ae_roundtrip_D_vs_C_mpjpe_cm': float(np.mean([r['ae_roundtrip_D_vs_C_mpjpe_cm'] for r in feas])),
        'ae_roundtrip_E_vs_A_mpjpe_cm': float(np.mean([r['ae_roundtrip_E_vs_A_mpjpe_cm'] for r in feas])),
    }
    for mode in ('frozen', 'reinferred'):
        out[mode] = {}
        for cname in ('A_orig', 'B_global', 'C_ik', 'D_ik_ae', 'E_ae_ctrl'):
            keys = list(feas[0][mode][cname].keys())
            out[mode][cname] = {
                k: float(np.mean([r[mode][cname][k] for r in feas if r[mode][cname][k] is not None]))
                for k in keys if any(r[mode][cname][k] is not None for r in feas)
            }
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:2')
    torch.cuda.set_device(2)

    mean, std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)

    spec = importlib.util.spec_from_file_location('ui_10c', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_10c', arm='unrestricted')

    # 1. Recorded staircase motions 009035 and 005285
    rec_stair_recs = []
    anim_traces = {}
    for mid, desc in [('009035', 'Recorded staircase ascent'), ('005285', 'Recorded staircase descent')]:
        phys_67 = np.load(DATA_ROOT / 'new_joint_vecs' / f'{mid}.npy')[:, :67].astype(np.float32)
        rec, tr = process_sequence(phys_67, mid, 'recorded_staircase', 9000 + int(mid), b6, ui, ui_cfg, ae, mean, std, device)
        rec_stair_recs.append(rec)
        if tr is not None:
            anim_traces[f'recorded_{mid}'] = (f'{desc} ({mid})', tr)
    print(f'Processed recorded staircases 009035 & 005285 ({time.time()-t0:.1f}s)', flush=True)

    # 2. Generated 256-item dev panel (Q_103000_ema)
    rows = json.loads(PANEL_PATH.read_text())['items']
    train_norm_A = np.load(SRC_NPZ, allow_pickle=False)['train_normalized_motions']
    panel_recs = []
    best_stairs = None
    best_jump = None
    for i, item in enumerate(rows):
        L = int(item['frames'])
        cat = item.get('category', 'other')
        phys_A = train_norm_A[i, :L].astype(np.float32) * std + mean
        rec, tr = process_sequence(phys_A, f"panel_{item['panel_index']}_{item['motion_id']}", cat, 734101 + int(item['panel_index']), b6, ui, ui_cfg, ae, mean, std, device)
        rec['panel_index'] = int(item['panel_index'])
        panel_recs.append(rec)
        if tr is not None:
            if cat in ('walking', 'other') and (best_stairs is None or rec['obs_height_range_cm'] > best_stairs[0]):
                best_stairs = (rec['obs_height_range_cm'], f"Gen invisible stairs ({item['motion_id']}, idx={item['panel_index']})", tr, item['panel_index'])
            if cat == 'jumping':
                air_h = rec['frozen']['A_orig']['max_airborne_lowest_cm'] or 0.0
                if best_jump is None or air_h > best_jump[0]:
                    best_jump = (air_h, f"Gen jumping ({item['motion_id']}, idx={item['panel_index']})", tr, item['panel_index'])
        if (i + 1) % 64 == 0:
            print(f'Processed {i + 1}/256 panel motions ({time.time()-t0:.1f}s)', flush=True)

    # Top-20 generated invisible-stair motions (largest B6 inferred support-height range in walking/other)
    feas_walk_other = [r for r in panel_recs if r['feasible'] and r['category'] in ('walking', 'other')]
    inv_stairs_top = sorted(feas_walk_other, key=lambda r: -r['obs_height_range_cm'])[:20]

    anims_saved = []
    for key, (ttl, tr) in anim_traces.items():
        gp = OUT_DIR / f'anim_{key}.gif'
        save_4cond_animation(ttl, tr['jA'], tr['jB'], tr['jC'], tr['jD'], tr['geom_np'], gp)
        anims_saved.append(str(gp))
    if best_stairs is not None:
        gp = OUT_DIR / f'anim_gen_invisible_stairs_{best_stairs[3]}.gif'
        save_4cond_animation(best_stairs[1], best_stairs[2]['jA'], best_stairs[2]['jB'], best_stairs[2]['jC'], best_stairs[2]['jD'], best_stairs[2]['geom_np'], gp)
        anims_saved.append(str(gp))
    if best_jump is not None:
        gp = OUT_DIR / f'anim_gen_jumping_{best_jump[3]}.gif'
        save_4cond_animation(best_jump[1], best_jump[2]['jA'], best_jump[2]['jB'], best_jump[2]['jC'], best_jump[2]['jD'], best_jump[2]['geom_np'], gp)
        anims_saved.append(str(gp))

    summary = {
        'recorded_staircases': {r['label']: r for r in rec_stair_recs},
        'generated_invisible_stairs_top20': aggregate_records(inv_stairs_top),
        'dev_panel_overall': aggregate_records(panel_recs),
        'dev_panel_by_activity': {
            cat: aggregate_records([r for r in panel_recs if r['category'] == cat])
            for cat in ['stationary', 'walking', 'running', 'jumping']
        },
        'animations': anims_saved,
        'runtime_s': float(time.time() - t0),
    }
    (OUT_DIR / 'phase10c_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUT_DIR / 'phase10c_per_motion.json').write_text(json.dumps({'recorded_staircases': rec_stair_recs, 'panel': panel_recs}, indent=2) + '\n')
    print(f'Saved phase10c_summary.json, phase10c_per_motion.json, and {len(anims_saved)} GIFs ({time.time()-t0:.1f}s)')


if __name__ == '__main__':
    main()
