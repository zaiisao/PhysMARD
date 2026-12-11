#!/usr/bin/env python3
"""Phase 10B: Explicit ground-contact projection, verification, AE round-trip, and 256-panel evaluation."""
import importlib.util
import json
import random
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
    LEFT_ANKLE,
    LEFT_TOE,
    RIGHT_ANKLE,
    RIGHT_TOE,
    recover_from_ric_torch,
    support_point_positions_torch,
)
from utils import evaluators
from utils.glove import GloVe
from utils.eval_utils import (
    calculate_activation_statistics,
    calculate_diversity,
    calculate_frechet_distance,
    calculate_matching_score,
    calculate_R_precision,
)
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import (
    PAD_SLIDE,
    PAD_STICK,
    TOE_SLIDE,
    TOE_STICK,
    coherent_episodes_for_states,
    infer_coherent_paths_and_points,
)


def recover_from_ric(x: np.ndarray) -> np.ndarray:
    return recover_from_ric_torch(torch.from_numpy(x).float()).numpy()

AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_PATH = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
REF_NPZ = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
SRC_NPZ = ROOT / 'experiments/from_scratch/diagnostics/phase9_pilot/generations/Q_103000_ema_mardm_256.npz'
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase10b_ground_projection'

FPS = 20.0
HML_CHAINS = [
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
]
BONE_PAIRS = [(c[i], c[i + 1]) for c in HML_CHAINS for i in range(len(c) - 1)]


def apply_vertical_shift_67(phys: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Shift entire HumanML3D 67-dim skeleton vertically by dy [L] (meters)."""
    out = phys.copy()
    out[:, 3] += dy
    out[:, 5:67:3] += dy[:, None]
    return out


def compute_pts_from_geom(joints: np.ndarray, geom: torch.Tensor) -> np.ndarray:
    """Compute [L, 2, 3, 3] B6 sole support points using frozen geometry geom [2, 6]."""
    jt = torch.from_numpy(joints).float()
    pts = support_point_positions_torch(
        jt[:, [LEFT_ANKLE, RIGHT_ANKLE]].permute(1, 0, 2),
        jt[:, [LEFT_TOE, RIGHT_TOE]].permute(1, 0, 2),
        geom,
    )
    return pts.permute(1, 0, 2, 3).numpy().astype(np.float32)


def vertical_kinematics(joints: np.ndarray) -> dict:
    """Root vertical speed (cm/s), acceleration (cm/s^2), and jerk (cm/s^3) at 20 Hz."""
    y = joints[:, 0, 1].astype(np.float64) * 100.0
    vy = np.diff(y) * FPS
    ay = np.diff(vy) * FPS
    jy = np.diff(ay) * FPS
    return {
        'root_vy_mean_cm_s': float(np.abs(vy).mean()) if vy.size else 0.0,
        'root_ay_mean_cm_s2': float(np.abs(ay).mean()) if ay.size else 0.0,
        'root_jy_mean_cm_s3': float(np.abs(jy).mean()) if jy.size else 0.0,
        'root_jy_max_cm_s3': float(np.abs(jy).max()) if jy.size else 0.0,
    }


def eval_physics_with_states(joints: np.ndarray, pts: np.ndarray, st_path: np.ndarray, lv_path: np.ndarray) -> dict:
    """Evaluate support penetration, floating, coverage, and horizontal sticking displacement."""
    L = joints.shape[0]
    min_y = pts[:, :, :, 1].min(axis=(1, 2))  # [L]
    low_pen_mm = np.maximum(-min_y, 0.0) * 1000.0
    low_flt_mm = np.maximum(min_y, 0.0) * 1000.0

    all_pen_mm = np.maximum(-pts[:, :, :, 1], 0.0) * 1000.0

    # Contact-active sole floating/penetration (using lowest point of contacting foot(s))
    c_mask = np.isin(st_path, [1, 2, 3, 4, 5, 6])  # [2, L]
    has_c = c_mask.any(axis=0)
    c_flt_list, c_pen_list = [], []
    for t in range(L):
        for s in range(2):
            if c_mask[s, t]:
                foot_min_y = float(pts[t, s, :, 1].min())
                c_flt_list.append(max(foot_min_y, 0.0) * 1000.0)
                c_pen_list.append(max(-foot_min_y, 0.0) * 1000.0)

    stick_cov = float(np.isin(st_path, [1, 3, 5]).sum() / (2 * L))
    slide_cov = float(np.isin(st_path, [2, 4, 6]).sum() / (2 * L))
    air_cov = float((st_path == 0).sum() / (2 * L))

    stick_nets, stick_paths, sust_f = [], [], 0
    for s in range(2):
        for lm, a, b in coherent_episodes_for_states(st_path[s], lv_path[s], PAD_STICK, TOE_STICK):
            if b - a >= 30:
                sust_f += (b - a)
            if b - a >= 2:
                ph = pts[a:b, s, lm][:, [0, 2]] * 100.0
                stick_nets.append(float(np.linalg.norm(ph[-1] - ph[0])))
                stick_paths.append(float(np.linalg.norm(np.diff(ph, axis=0), axis=-1).sum()))

    return {
        'lowest_pen_mean_mm': float(low_pen_mm.mean()),
        'lowest_pen_max_mm': float(low_pen_mm.max()),
        'lowest_flt_mean_mm': float(low_flt_mm.mean()),
        'lowest_flt_max_mm': float(low_flt_mm.max()),
        'all_sole_pen_mean_mm': float(all_pen_mm.mean()),
        'all_sole_pen_gt1mm': float((all_pen_mm > 1.0).mean()),
        'all_sole_pen_gt5mm': float((all_pen_mm > 5.0).mean()),
        'contact_sole_flt_mean_mm': float(np.mean(c_flt_list)) if c_flt_list else 0.0,
        'contact_sole_pen_mean_mm': float(np.mean(c_pen_list)) if c_pen_list else 0.0,
        'sticking_coverage': stick_cov,
        'sustained_sticking_ge15s': float(sust_f / (2 * L)),
        'sliding_coverage': slide_cov,
        'airborne_coverage': air_cov,
        'stick_net_disp_cm': float(np.mean(stick_nets)) if stick_nets else None,
        'stick_path_cm': float(np.mean(stick_paths)) if stick_paths else None,
    }


def text_tensors(rows, glove, device):
    we, po, lens = [], [], []
    for r in rows:
        tok = ['sos/OTHER'] + r['tokens'][:20] + ['eos/OTHER']
        lens.append(len(tok))
        tok += ['unk/OTHER'] * (22 - len(tok))
        a, b = [], []
        for t in tok:
            x, y = glove[t]
            a.append(x[None]); b.append(y[None])
        we.append(np.concatenate(a)); po.append(np.concatenate(b))
    return (
        torch.tensor(np.stack(we), dtype=torch.float32, device=device),
        torch.tensor(np.stack(po), dtype=torch.float32, device=device),
        torch.tensor(lens, dtype=torch.long, device=device),
    )


def save_before_after_animation(item, jA, ptsA, jB, ptsB, jC, ptsC, stA, out_gif: Path, tag_label: str):
    """Save side-view skeleton + lowest-sole height animated GIF comparing A (Orig), B (Uncond), C (Contact)."""
    L = jA.shape[0]
    t_arr = np.arange(L) / FPS
    minA = ptsA[:, :, :, 1].min(axis=(1, 2)) * 100.0
    minB = ptsB[:, :, :, 1].min(axis=(1, 2)) * 100.0
    minC = ptsC[:, :, :, 1].min(axis=(1, 2)) * 100.0

    all_z = np.concatenate([jA[:, :, 2], jB[:, :, 2], jC[:, :, 2]])
    all_y = np.concatenate([jA[:, :, 1], jB[:, :, 1], jC[:, :, 1]])
    z_min, z_max = float(all_z.min()) - 0.3, float(all_z.max()) + 0.3
    y_min, y_max = min(float(all_y.min()) - 0.1, -0.15), max(float(all_y.max()) + 0.15, 1.8)

    fig = plt.figure(figsize=(13.5, 6.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.4, 0.8], hspace=0.35, wspace=0.22)
    skel_axes = [fig.add_subplot(gs[0, c]) for c in range(3)]
    ax_h = fig.add_subplot(gs[1, :])

    titles = ['A: Original', 'B: Unconditional Grounding', 'C: Contact-Conditioned Grounding']
    j_list = [jA, jB, jC]
    lines_by_ax = []
    for ax, ttl in zip(skel_axes, titles):
        ax.axhline(0.0, color='#2ca02c', linestyle='--', linewidth=1.2, label='Target Floor y=0')
        ax.set_xlim(z_min, z_max); ax.set_ylim(y_min, y_max); ax.set_aspect('equal')
        ax.set_title(ttl, fontsize=9.5); ax.set_xlabel('Z (m)'); ax.set_ylabel('Y (m)')
        lines = [ax.plot([], [], '-', lw=1.8, color='#1f77b4')[0] for _ in HML_CHAINS]
        pts_sc = ax.plot([], [], 'o', ms=4, color='#d62728')[0]
        lines_by_ax.append((lines, pts_sc))

    ax_h.axhline(0.0, color='#2ca02c', linestyle='--', linewidth=1.0)
    ax_h.plot(t_arr, minA, label='A: Original', color='#7f7f7f', lw=1.3)
    ax_h.plot(t_arr, minB, label='B: Uncond', color='#ff7f0e', lw=1.3)
    ax_h.plot(t_arr, minC, label='C: Contact-Cond', color='#1f77b4', lw=1.3, alpha=0.9)
    air_mask = (stA == 0).all(axis=0)
    s_i = 0
    while s_i < L:
        if air_mask[s_i]:
            e_i = s_i
            while e_i < L and air_mask[e_i]:
                e_i += 1
            ax_h.axvspan(s_i / FPS, e_i / FPS, color='#9467bd', alpha=0.14)
            s_i = e_i
        else:
            s_i += 1
    vline = ax_h.axvline(0.0, color='black', lw=1.0)
    ax_h.set_xlim(0, L / FPS)
    ax_h.set_xlabel('Time (s)'); ax_h.set_ylabel('Lowest Sole Y (cm)')
    ax_h.set_title('Lowest B6 Sole Support Height (purple = B6 airborne)', fontsize=9.5)
    ax_h.legend(fontsize=8, loc='upper right')
    fig.suptitle(f"[{tag_label}] panel_idx={item['panel_index']} ({item['motion_id']}): {item['caption'][:70]}", fontsize=10)

    frame_idx = list(range(0, L, 2))
    def update(fi):
        t_idx = frame_idx[fi]
        for (lines, pts_sc), j_src in zip(lines_by_ax, j_list):
            for ln, ch in zip(lines, HML_CHAINS):
                ln.set_data(j_src[t_idx, ch, 2], j_src[t_idx, ch, 1])
            pts_sc.set_data(j_src[t_idx, [7, 8, 10, 11], 2], j_src[t_idx, [7, 8, 10, 11], 1])
        vline.set_xdata([t_arr[t_idx], t_arr[t_idx]])
        return []

    anim = FuncAnimation(fig, update, frames=len(frame_idx), interval=100, blit=False)
    anim.save(str(out_gif), writer=PillowWriter(fps=10))
    plt.close(fig)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:2')
    torch.cuda.set_device(2)

    panel_obj = json.loads(PANEL_PATH.read_text())
    rows = panel_obj['items']
    n_items = len(rows)
    mean, std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')
    refz = np.load(REF_NPZ, allow_pickle=False)
    ref_eval = refz['normalized_motions']

    src_z = np.load(SRC_NPZ, allow_pickle=False)
    train_norm_A = src_z['train_normalized_motions']  # [256, 196, 67]

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)

    spec = importlib.util.spec_from_file_location('ui_10b', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_10b', arm='unrestricted')

    # T2M Evaluator setup
    orig_build = evaluators.build_evaluators
    def build_patched(*a, **kw):
        a = list(a); a[-2] = '/disk1/jaehoon/MARDM/checkpoints'
        return orig_build(*a, **kw)
    evaluators.build_evaluators = build_patched
    ev = evaluators.Evaluators('t2m', device)
    glove = GloVe('/home/sogang/jaehoon/MARDM/glove', 'our_vab')

    ref_embs = []
    with torch.no_grad():
        for start in range(0, n_items, 8):
            batch = sorted(rows[start : start + 8], key=lambda r: len(r['tokens']) + 2, reverse=True)
            ix = np.array([int(r['panel_index']) for r in batch])
            words, pos, cl = text_tensors(batch, glove, device)
            L_t = torch.tensor([r['frames'] for r in batch], device=device)
            (_, er), _ = ev.get_co_embeddings(words, pos, cl, [r['caption'] for r in batch], torch.from_numpy(ref_eval[ix]).to(device), L_t)
            ref_embs.append(er.cpu().numpy())
    rm, rc = calculate_activation_statistics(np.concatenate(ref_embs, axis=0))

    # Build A, B, C, B_AE, C_AE + verification checks
    cond_names = ['A_orig', 'B_uncond', 'C_contact', 'B_AE', 'C_AE']
    eval_norm_by_cond = {c: np.zeros_like(train_norm_A) for c in cond_names}
    per_motion = {c: [] for c in cond_names}
    verif_B = {'max_low_flt_mm': 0.0, 'max_all_pen_mm': 0.0, 'max_bone_diff_m': 0.0, 'max_rel_joint_diff_m': 0.0, 'max_xz_diff_m': 0.0}
    anim_candidates = []

    for i, item in enumerate(rows):
        L = int(item['frames'])
        cat = item.get('category', 'other')
        seed = 734101 + int(item['panel_index'])
        phys_A = train_norm_A[i, :L].astype(np.float32) * std + mean
        j_A = recover_from_ric(phys_A)
        st_A, lv_A, geom_A, pts_A = infer_coherent_paths_and_points(b6, ui, j_A, ui_cfg, seed=seed)

        min_y_A = pts_A[:, :, :, 1].min(axis=(1, 2))
        dy_B = -min_y_A
        has_contact = np.isin(st_A, [1, 2, 3, 4, 5, 6]).any(axis=0)
        dy_C = np.where(has_contact, -min_y_A, 0.0).astype(np.float32)

        phys_B = apply_vertical_shift_67(phys_A, dy_B)
        phys_C = apply_vertical_shift_67(phys_A, dy_C)
        j_B = recover_from_ric(phys_B)
        j_C = recover_from_ric(phys_C)
        pts_B = compute_pts_from_geom(j_B, geom_A)
        pts_C = compute_pts_from_geom(j_C, geom_A)

        # Verification of Condition B guarantees
        verif_B['max_low_flt_mm'] = max(verif_B['max_low_flt_mm'], float(np.abs(pts_B[:, :, :, 1].min(axis=(1, 2))).max() * 1000.0))
        verif_B['max_all_pen_mm'] = max(verif_B['max_all_pen_mm'], float(np.maximum(-pts_B[:, :, :, 1], 0.0).max() * 1000.0))
        bl_A = np.stack([np.linalg.norm(j_A[:, u] - j_A[:, v], axis=-1) for u, v in BONE_PAIRS], axis=-1)
        bl_B = np.stack([np.linalg.norm(j_B[:, u] - j_B[:, v], axis=-1) for u, v in BONE_PAIRS], axis=-1)
        verif_B['max_bone_diff_m'] = max(verif_B['max_bone_diff_m'], float(np.abs(bl_B - bl_A).max()))
        rel_A = j_A - j_A[:, 0:1]
        rel_B = j_B - j_B[:, 0:1]
        verif_B['max_rel_joint_diff_m'] = max(verif_B['max_rel_joint_diff_m'], float(np.abs(rel_B - rel_A).max()))
        verif_B['max_xz_diff_m'] = max(verif_B['max_xz_diff_m'], float(np.abs(pts_B[..., [0, 2]] - pts_A[..., [0, 2]]).max()))

        # AE round-trip on B and C
        def ae_roundtrip(phys_in):
            x_tr = (phys_in - mean) / std
            pad_len = (4 - (L % 4)) % 4
            x_pad = np.pad(x_tr, ((0, pad_len), (0, 0)), mode='edge') if pad_len > 0 else x_tr
            with torch.no_grad():
                xt = torch.from_numpy(x_pad[None]).to(device=device, dtype=torch.float32)
                rec = ae.decode(ae.encode(xt)).squeeze(0).cpu().numpy()[:L]
            return rec * std + mean

        phys_B_ae = ae_roundtrip(phys_B)
        phys_C_ae = ae_roundtrip(phys_C)
        j_B_ae = recover_from_ric(phys_B_ae)
        j_C_ae = recover_from_ric(phys_C_ae)
        pts_B_ae = compute_pts_from_geom(j_B_ae, geom_A)
        pts_C_ae = compute_pts_from_geom(j_C_ae, geom_A)

        data_map = {
            'A_orig': (phys_A, j_A, pts_A, np.zeros_like(dy_B)),
            'B_uncond': (phys_B, j_B, pts_B, dy_B),
            'C_contact': (phys_C, j_C, pts_C, dy_C),
            'B_AE': (phys_B_ae, j_B_ae, pts_B_ae, dy_B),
            'C_AE': (phys_C_ae, j_C_ae, pts_C_ae, dy_C),
        }

        for cname, (ph, jj, pp, dy) in data_map.items():
            eval_norm_by_cond[cname][i, :L] = (ph - eval_mean) / eval_std
            frozen_m = eval_physics_with_states(jj, pp, st_A, lv_A)
            if cname == 'A_orig':
                reinfer_m = frozen_m
            else:
                st_r, lv_r, _, pp_r = infer_coherent_paths_and_points(b6, ui, jj, ui_cfg, seed=seed)
                reinfer_m = eval_physics_with_states(jj, pp_r, st_r, lv_r)
            kin = vertical_kinematics(jj)
            per_motion[cname].append({
                'panel_index': int(item['panel_index']),
                'category': cat,
                'dy_abs_mean_mm': float(np.abs(dy).mean() * 1000.0),
                'dy_abs_max_mm': float(np.abs(dy).max() * 1000.0),
                **kin,
                'frozen': frozen_m,
                'reinferred': reinfer_m,
            })

        anim_candidates.append({
            'i': i, 'item': item, 'cat': cat,
            'min_y_range': float(min_y_A.max() - min_y_A.min()),
            'mean_pos_flt': float(np.maximum(min_y_A, 0.0).mean()),
            'air_max_y': float(min_y_A[(st_A == 0).all(axis=0)].max()) if (st_A == 0).all(axis=0).any() else 0.0,
            'jA': j_A, 'ptsA': pts_A, 'jB': j_B, 'ptsB': pts_B, 'jC': j_C, 'ptsC': pts_C, 'stA': st_A,
        })
        if (i + 1) % 64 == 0:
            print(f'Processed {i + 1}/256 ({time.time() - t0:.1f}s)', flush=True)

    # T2M Quality across all 5 conditions
    quality_by_cond = {}
    for cname in cond_names:
        en = eval_norm_by_cond[cname]
        gen_embs, r_prec, match_d, clip_a = [], [], [], []
        with torch.no_grad():
            for start in range(0, n_items, 8):
                batch = sorted(rows[start : start + 8], key=lambda r: len(r['tokens']) + 2, reverse=True)
                ix = np.array([int(r['panel_index']) for r in batch])
                words, pos, cl = text_tensors(batch, glove, device)
                L_t = torch.tensor([r['frames'] for r in batch], device=device)
                (et2, eg), (ct2, cg) = ev.get_co_embeddings(words, pos, cl, [r['caption'] for r in batch], torch.from_numpy(en[ix]).to(device), L_t)
                r_prec.append(calculate_R_precision(et2.cpu().numpy(), eg.cpu().numpy(), top_k=3, sum_all=False))
                match_d.append(calculate_matching_score(et2.cpu().numpy(), eg.cpu().numpy(), sum_all=False))
                clip_a.extend((ct2 * cg).sum(-1).cpu().numpy().tolist())
                gen_embs.append(eg.cpu().numpy())
        ge_all = np.concatenate(gen_embs, axis=0)
        gm, gc = calculate_activation_statistics(ge_all)
        random.seed(panel_obj['selection_seed']); np.random.seed(panel_obj['selection_seed'])
        quality_by_cond[cname] = {
            'fid': float(calculate_frechet_distance(rm, rc, gm, gc)),
            'r_precision_top1_top2_top3': np.concatenate(r_prec).mean(0).tolist(),
            'matching_distance': float(np.concatenate(match_d).mean()),
            'diversity': float(calculate_diversity(ge_all, 100)),
            'clip_alignment': float(np.mean(clip_a)),
        }

    # Aggregate summaries overall + stationary, walking, running, jumping
    def agg_cond(recs, cat_filter=None):
        sub = [r for r in recs if (cat_filter is None or r['category'] == cat_filter)]
        if not sub:
            return {'n': 0}
        top_keys = ['dy_abs_mean_mm', 'dy_abs_max_mm', 'root_vy_mean_cm_s', 'root_ay_mean_cm_s2', 'root_jy_mean_cm_s3', 'root_jy_max_cm_s3']
        sub_keys = list(sub[0]['frozen'].keys())
        return {
            'n': len(sub),
            **{k: float(np.mean([r[k] for r in sub])) for k in top_keys},
            'frozen': {k: float(np.mean([r['frozen'][k] for r in sub if r['frozen'][k] is not None])) for k in sub_keys if any(r['frozen'][k] is not None for r in sub)},
            'reinferred': {k: float(np.mean([r['reinferred'][k] for r in sub if r['reinferred'][k] is not None])) for k in sub_keys if any(r['reinferred'][k] is not None for r in sub)},
        }

    summary_tables = {
        cname: {
            'quality': quality_by_cond[cname],
            **{lbl: agg_cond(per_motion[cname], cf) for lbl, cf in [
                ('overall', None), ('stationary', 'stationary'), ('walking', 'walking'), ('running', 'running'), ('jumping', 'jumping'),
            ]},
        }
        for cname in cond_names
    }

    # Save 3 representative GIFs: invisible stairs (walking), floating feet (stationary), airborne (jumping)
    c_stairs = max([c for c in anim_candidates if c['cat'] == 'walking'], key=lambda c: c['min_y_range'])
    c_float = max([c for c in anim_candidates if c['cat'] == 'stationary'], key=lambda c: c['mean_pos_flt'])
    c_jump = max([c for c in anim_candidates if c['cat'] == 'jumping'], key=lambda c: c['air_max_y'])
    anims = []
    for lbl, c in [('invisible_stairs_walking', c_stairs), ('floating_feet_stationary', c_float), ('airborne_jumping', c_jump)]:
        gp = OUT_DIR / f"anim_{lbl}_{c['item']['panel_index']}.gif"
        save_before_after_animation(c['item'], c['jA'], c['ptsA'], c['jB'], c['ptsB'], c['jC'], c['ptsC'], c['stA'], gp, lbl)
        anims.append({'label': lbl, 'panel_index': int(c['item']['panel_index']), 'motion_id': c['item']['motion_id'], 'path': str(gp)})

    out = {
        'source_npz': str(SRC_NPZ),
        'verification_B_uncond': verif_B,
        'summaries': summary_tables,
        'animations': anims,
        'runtime_s': float(time.time() - t0),
    }
    (OUT_DIR / 'phase10b_results.json').write_text(json.dumps(out, indent=2) + '\n')
    print('VERIFICATION B:', json.dumps(verif_B, indent=2))
    print(f'Saved phase10b_results.json and {len(anims)} GIFs ({time.time() - t0:.1f}s)')


if __name__ == '__main__':
    main()
