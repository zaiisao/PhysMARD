#!/usr/bin/env python3
"""Phase 9 (Anchoring): Inference-only contact-conditioned foot anchoring (P0-P4) with safeguards."""
import argparse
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
    ffbs_sample_chain,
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
from experiments.from_scratch.scripts.run_representation_diagnostic import smooth_linear_extrap
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import (
    PAD_SLIDE,
    PAD_STICK,
    TOE_SLIDE,
    TOE_STICK,
    coherent_episodes_for_states,
)

AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_PATH = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
REF_NPZ = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
GEN7_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase7_pilot/generations'
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase9_anchoring'

FPS = 20.0
PAD_ALL = PAD_STICK | PAD_SLIDE
TOE_ALL = TOE_STICK | TOE_SLIDE
HML_CHAINS = [
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
]
BONE_PAIRS = [(c[i], c[i + 1]) for c in HML_CHAINS for i in range(len(c) - 1)]
UPPER_JOINTS = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
LEG_FEAT_IDX = list(range(4 + 0 * 3, 4 + 2 * 3)) + list(range(4 + 3 * 3, 4 + 5 * 3)) + list(range(4 + 6 * 3, 4 + 8 * 3)) + list(range(4 + 9 * 3, 4 + 11 * 3))


def infer_b6_full(b6_model, ui_module, joints: np.ndarray, cfg, seed: int):
    """Return coherent st_path [2, T], lv_path [2, T], marginal probs [2, T, 7], geom [2, 6], pts [T, 2, 3, 3]."""
    pot = ui_module.foot_potentials(b6_model, joints, samples=1, seed=seed)
    levels_cand, _ = ui_module.candidate_levels(pot['mean_points'], cfg)
    hyps = ui_module.hypotheses(levels_cand, cfg)
    T = pot['frames']
    dev = pot['height'].device

    prior_score = torch.as_tensor([ui_module.log_prior_H(levels_cand, H, cfg) for H in hyps], dtype=torch.float64, device=dev)
    prior_score = prior_score - torch.logsumexp(prior_score, dim=0)
    log_w, aug_pots, marg_list = [], [], []
    for i, H in enumerate(hyps):
        init_h, frame_h, edge_h = ui_module.augmented_potentials(pot, [levels_cand[j] for j in H], cfg)
        log_z, marg_h, _ = ui_module.forward_backward(init_h, frame_h, edge_h)
        log_w.append(prior_score[i] + log_z.sum())
        aug_pots.append((H, init_h, frame_h, edge_h))
        # Sum over level index k to get [2, T, 7] state marginals
        marg_list.append(marg_h.reshape(2, T, 7, len(H)).sum(dim=-1))

    w_h = torch.softmax(torch.stack(log_w), dim=0)
    marg_probs = sum(float(w_h[i]) * marg_list[i] for i in range(len(hyps))).cpu().numpy().astype(np.float32)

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

    pts = support_point_positions_torch(b['ankle'], b['toe'], geom).permute(1, 0, 2, 3).cpu().numpy().astype(np.float32)
    return st_paths, lv_paths, marg_probs, geom, pts


def robust_anchor_irls(pts_ep: np.ndarray, weights: np.ndarray, n_iter: int = 6) -> np.ndarray:
    """Confidence-weighted Weiszfeld/Huber geometric median anchor [2]."""
    w = np.maximum(weights, 1e-6)
    a = np.sum(w[:, None] * pts_ep, axis=0) / np.sum(w)
    for _ in range(n_iter):
        dist = np.linalg.norm(pts_ep - a[None, :], axis=-1)
        w_eff = w / np.maximum(dist, 0.005)
        a = np.sum(w_eff[:, None] * pts_ep, axis=0) / np.sum(w_eff)
    return a.astype(np.float32)


def optimize_motion(
    phys_orig_np: np.ndarray,
    st_path: np.ndarray,
    lv_path: np.ndarray,
    marg_probs: np.ndarray,
    geom: torch.Tensor,
    method: str,
    device: torch.device,
    n_steps: int = 120,
    lr: float = 3e-3,
) -> np.ndarray:
    """Optimize 67-dim physical motion under frozen B6 states & geometry with preservation safeguards."""
    if method == 'P0':
        return phys_orig_np.copy()

    L = int(phys_orig_np.shape[0])
    phys_ref = torch.from_numpy(phys_orig_np).to(device=device, dtype=torch.float32).unsqueeze(0)  # [1, L, 67]
    geom_d = geom.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        j_ref = recover_from_ric_torch(phys_ref).squeeze(0)  # [L, 22, 3]
        pts_ref = torch.stack([
            support_point_positions_torch(j_ref[None, :, LEFT_ANKLE], j_ref[None, :, LEFT_TOE], geom_d[0:1]).squeeze(0),
            support_point_positions_torch(j_ref[None, :, RIGHT_ANKLE], j_ref[None, :, RIGHT_TOE], geom_d[1:2]).squeeze(0),
        ], dim=1)  # [L, 2, 3, 3]
        bones_ref = torch.stack([torch.linalg.norm(j_ref[:, u] - j_ref[:, v], dim=-1) for u, v in BONE_PAIRS], dim=-1)
        upper_rel_ref = j_ref[:, UPPER_JOINTS] - j_ref[:, 0:1]

    # Precompute episode constraints on CPU
    p_contact = marg_probs[:, :, 1:7].sum(axis=-1)  # [2, L]
    p_stick = marg_probs[:, :, 1] + marg_probs[:, :, 3] + marg_probs[:, :, 5]
    p_slide = marg_probs[:, :, 2] + marg_probs[:, :, 4] + marg_probs[:, :, 6]
    air_mask_np = (st_path == 0)  # [2, L]
    air_mask_t = torch.from_numpy(air_mask_np.T).to(device=device)  # [L, 2]

    ep_specs = []  # (side, lm, a, b, anchor_xy_tensor_or_None, weight_tensor)
    if method == 'P1':
        for s in range(2):
            for lm, a, b in coherent_episodes_for_states(st_path[s], lv_path[s], PAD_STICK, TOE_STICK):
                if b - a >= 2:
                    ep_specs.append((s, lm, a, b, None, torch.ones(b - a - 1, device=device)))
    elif method in ('P2_hard', 'P3_init', 'P3_robust', 'P4'):
        for s in range(2):
            for lm, a, b in coherent_episodes_for_states(st_path[s], lv_path[s], PAD_ALL, TOE_ALL):
                if b - a < 2:
                    continue
                if method == 'P2_hard':
                    ep_specs.append((s, lm, a, b, None, torch.ones(b - a - 1, device=device)))
                else:
                    pts_ep_np = pts_ref[a:b, s, lm][:, [0, 2]].cpu().numpy()
                    if method == 'P3_init':
                        anc = torch.from_numpy(pts_ep_np[0]).to(device=device)
                        w_ep = torch.ones(b - a, device=device)
                    else:
                        spd_ep = np.zeros(b - a, dtype=np.float32)
                        spd_ep[1:] = np.linalg.norm(np.diff(pts_ep_np, axis=0), axis=-1) * FPS
                        w_rob = p_contact[s, a:b] * (0.5 + 0.5 * p_stick[s, a:b]) / (1.0 + spd_ep / 0.15)
                        anc = torch.from_numpy(robust_anchor_irls(pts_ep_np, w_rob)).to(device=device)
                        w_ep = torch.from_numpy(p_contact[s, a:b]).to(device=device)
                        if method == 'P4':
                            # Sliding exception ONLY for fast, highly directional, high-slide episodes
                            net_d = float(np.linalg.norm(pts_ep_np[-1] - pts_ep_np[0]))
                            path_d = float(np.linalg.norm(np.diff(pts_ep_np, axis=0), axis=-1).sum())
                            dir_c = net_d / max(path_d, 1e-6)
                            mean_spd = path_d / ((b - a - 1) / FPS)
                            if float(p_slide[s, a:b].mean()) > 0.90 and dir_c > 0.85 and mean_spd > 0.40:
                                continue
                    ep_specs.append((s, lm, a, b, anc, w_ep))
    elif method == 'P2_soft':
        # Framewise soft weighting by p_contact[t]*p_contact[t-1] on dominant active landmark (PAD vs TOE_TIP)
        p_toe = marg_probs[:, :, 5] + marg_probs[:, :, 6]
        p_pad = marg_probs[:, :, 1:5].sum(axis=-1)
        dom_lm = np.where(p_toe > p_pad, 2, 1)  # [2, L]
        w_soft = torch.from_numpy(p_contact[:, 1:] * p_contact[:, :-1]).to(device=device)  # [2, L-1]
        dom_lm_t = torch.from_numpy(dom_lm).to(device=device)

    phys_var = phys_ref.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([phys_var], lr=lr)

    for _ in range(n_steps):
        opt.zero_grad()
        j = recover_from_ric_torch(phys_var).squeeze(0)
        pts = torch.stack([
            support_point_positions_torch(j[None, :, LEFT_ANKLE], j[None, :, LEFT_TOE], geom_d[0:1]).squeeze(0),
            support_point_positions_torch(j[None, :, RIGHT_ANKLE], j[None, :, RIGHT_TOE], geom_d[1:2]).squeeze(0),
        ], dim=1)  # [L, 2, 3, 3]

        loss_phys = j.new_zeros(())
        if method in ('P1', 'P2_hard'):
            for s, lm, a, b, _, w_ep in ep_specs:
                ph = pts[a:b, s, lm][:, [0, 2]]
                loss_phys = loss_phys + (w_ep * torch.sum((ph[1:] - ph[:-1]) ** 2, dim=-1)).sum()
        elif method == 'P2_soft':
            for s in range(2):
                idx = dom_lm_t[s, 1:, None, None].expand(-1, 1, 3)
                ph_cur = torch.gather(pts[1:, s], 1, idx).squeeze(1)[:, [0, 2]]
                ph_prv = torch.gather(pts[:-1, s], 1, idx).squeeze(1)[:, [0, 2]]
                loss_phys = loss_phys + (w_soft[s] * torch.sum((ph_cur - ph_prv) ** 2, dim=-1)).sum()
        else:
            for s, lm, a, b, anc, w_ep in ep_specs:
                ph = pts[a:b, s, lm][:, [0, 2]]
                loss_phys = loss_phys + (w_ep * torch.sum((ph - anc[None, :]) ** 2, dim=-1)).sum()

        # Safeguards (normalized physics loss by L so balance is length-invariant)
        loss_phys = loss_phys / float(max(L, 1))
        bones = torch.stack([torch.linalg.norm(j[:, u] - j[:, v], dim=-1) for u, v in BONE_PAIRS], dim=-1)
        loss_bone = 5000.0 * torch.mean((bones - bones_ref) ** 2)
        foot_j = j[:, [7, 8, 10, 11]].reshape(L, 2, 2, 3)
        foot_j_ref = j_ref[:, [7, 8, 10, 11]].reshape(L, 2, 2, 3)
        loss_air = 200.0 * torch.mean(((foot_j - foot_j_ref) ** 2) * air_mask_t[:, :, None, None].float()) if air_mask_t.any() else j.new_zeros(())
        upper_rel = j[:, UPPER_JOINTS] - j[:, 0:1]
        loss_upper = 200.0 * torch.mean((upper_rel - upper_rel_ref) ** 2)
        loss_root = 0.5 * torch.mean((j[:, 0] - j_ref[:, 0]) ** 2) + 2.0 * torch.mean((torch.diff(j[:, 0], dim=0) - torch.diff(j_ref[:, 0], dim=0)) ** 2)
        loss_nonpen = 100.0 * torch.mean(torch.relu(-pts[..., 1]) ** 2) + 50.0 * torch.mean((pts[..., 1] - pts_ref[..., 1]) ** 2)
        d_j = j - j_ref
        loss_smooth = 20.0 * torch.mean((d_j[2:] - 2.0 * d_j[1:-1] + d_j[:-2]) ** 2) if L >= 3 else j.new_zeros(())
        loss_leg_reg = 0.5 * torch.mean((phys_var[:, :, LEG_FEAT_IDX] - phys_ref[:, :, LEG_FEAT_IDX]) ** 2)

        total = 10.0 * loss_phys + loss_bone + loss_air + loss_upper + loss_root + loss_nonpen + loss_smooth + loss_leg_reg
        total.backward()
        opt.step()

    return phys_var.detach().squeeze(0).cpu().numpy()


def evaluate_motion_metrics(phys_np: np.ndarray, phys_orig_np: np.ndarray, st: np.ndarray, lv: np.ndarray, geom_np: np.ndarray) -> dict:
    L = int(phys_np.shape[0])
    j = recover_from_ric_torch(torch.from_numpy(phys_np)[None].float()).squeeze(0).numpy()
    j_ref = recover_from_ric_torch(torch.from_numpy(phys_orig_np)[None].float()).squeeze(0).numpy()
    pts = support_point_positions_torch(
        torch.from_numpy(j[:, [LEFT_ANKLE, RIGHT_ANKLE]]).permute(1, 0, 2),
        torch.from_numpy(j[:, [LEFT_TOE, RIGHT_TOE]]).permute(1, 0, 2),
        torch.from_numpy(geom_np),
    ).permute(1, 0, 2, 3).numpy()

    g_spds, g_slows, g_jits, g_nets, g_nets_med, g_nets_long = [], [], [], [], [], []
    for s in range(2):
        for lm, a, b in coherent_episodes_for_states(st[s], lv[s], PAD_ALL, TOE_ALL):
            if b - a < 2:
                continue
            ph = pts[a:b, s, lm][:, [0, 2]] * 100.0
            diffs = np.diff(ph, axis=0)
            g_spds.append(float(np.linalg.norm(diffs, axis=-1).mean() * FPS))
            win = 5 if (b - a) >= 5 else (3 if (b - a) >= 3 else 1)
            q_s = smooth_linear_extrap(ph, win)
            g_slows.append(float(np.linalg.norm(np.diff(q_s, axis=0), axis=-1).mean() * FPS))
            g_jits.append(float(np.sqrt(np.mean(np.sum((ph - q_s) ** 2, axis=-1)))))
            nd = float(np.linalg.norm(ph[-1] - ph[0]))
            g_nets.append(nd)
            if 10 <= (b - a) < 30:
                g_nets_med.append(nd)
            elif (b - a) >= 30:
                g_nets_long.append(nd)

    air_mask = (st == 0)
    air_disp_cm = float(np.linalg.norm(j[:, [7, 8]] - j_ref[:, [7, 8]], axis=-1).T[air_mask].mean() * 100.0) if air_mask.any() else 0.0
    bones = np.stack([np.linalg.norm(j[:, u] - j[:, v], axis=-1) for u, v in BONE_PAIRS], axis=-1)
    bones_ref = np.stack([np.linalg.norm(j_ref[:, u] - j_ref[:, v], axis=-1) for u, v in BONE_PAIRS], axis=-1)

    return {
        'grounded_speed_cm_s': float(np.mean(g_spds)) if g_spds else None,
        'grounded_slow_drift_cm_s': float(np.mean(g_slows)) if g_slows else None,
        'grounded_fast_jitter_cm': float(np.mean(g_jits)) if g_jits else None,
        'grounded_net_disp_cm': float(np.mean(g_nets)) if g_nets else None,
        'grounded_net_disp_med_cm': float(np.mean(g_nets_med)) if g_nets_med else None,
        'grounded_net_disp_long_cm': float(np.mean(g_nets_long)) if g_nets_long else None,
        'sole_pen_mean_mm': float(np.maximum(-pts[..., 1], 0.0).mean() * 1000.0),
        'sticking_coverage': float(np.isin(st, [1, 3, 5]).sum() / (2 * L)),
        'grounded_coverage': float((st != 0).sum() / (2 * L)),
        'airborne_ankle_shift_cm': air_disp_cm,
        'root_shift_cm': float(np.linalg.norm(j[:, 0] - j_ref[:, 0], axis=-1).mean() * 100.0),
        'joint_mpjpe_cm': float(np.linalg.norm(j - j_ref, axis=-1).mean() * 100.0),
        'bone_max_diff_mm': float(np.max(np.abs(bones - bones_ref)) * 1000.0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['screen', 'full'], default='screen')
    p.add_argument('--steps', type=int, default=120)
    args = p.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:2')
    torch.cuda.set_device(2)

    items = json.loads(PANEL_PATH.read_text())['items']
    mean, std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')
    ref_npz = np.load(REF_NPZ, allow_pickle=False)
    gen_c_npz = np.load(GEN7_DIR / 'C_101000_ema_mardm_256.npz', allow_pickle=False)

    spec = importlib.util.spec_from_file_location('ui_p9', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_p9', arm='unrestricted')

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)

    methods = ['P0', 'P1', 'P2_hard', 'P2_soft', 'P3_init', 'P3_robust', 'P4']

    if args.mode == 'screen':
        # Representative 12-motion feasibility screen across categories + Recorded/AE negative controls
        sel_idx = []
        for cat in ['walking', 'running', 'stationary', 'jumping', 'deliberate_foot_lift']:
            cand = [x for x in items if x.get('category') == cat]
            sel_idx.extend([int(cand[0]['panel_index']), int(cand[len(cand) // 2]['panel_index'])])
        sel_idx = sorted(set(sel_idx))[:12]

        screen_res = {'C_101k_ema': {m: [] for m in methods}, 'Recorded_ctrl': {m: [] for m in ['P0', 'P3_robust']}, 'AE_ctrl': {m: [] for m in ['P0', 'P3_robust']}}
        for idx in sel_idx:
            L = int(items[idx]['frames'])
            seed = 734101 + idx
            phys_gen = gen_c_npz['normalized_motions'][idx, :L].astype(np.float32) * eval_std + eval_mean
            j_gen = recover_from_ric_torch(torch.from_numpy(phys_gen)[None]).squeeze(0).numpy()
            st_g, lv_g, marg_g, geom_g, _ = infer_b6_full(b6, ui, j_gen, ui_cfg, seed=seed)
            for m in methods:
                ph_m = optimize_motion(phys_gen, st_g, lv_g, marg_g, geom_g, m, device, n_steps=args.steps)
                fr = evaluate_motion_metrics(ph_m, phys_gen, st_g, lv_g, geom_g.cpu().numpy())
                j_m = recover_from_ric_torch(torch.from_numpy(ph_m)[None]).squeeze(0).numpy()
                st_r, lv_r, _, geom_r, _ = infer_b6_full(b6, ui, j_m, ui_cfg, seed=seed) if m != 'P0' else (st_g, lv_g, marg_g, geom_g, None)
                ri = evaluate_motion_metrics(ph_m, phys_gen, st_r, lv_r, geom_r.cpu().numpy())
                screen_res['C_101k_ema'][m].append({'panel_index': idx, 'category': items[idx].get('category'), 'frozen': fr, 'reinferred': ri})

            # Negative controls: Recorded & AE
            phys_rec = ref_npz['normalized_motions'][idx, :L].astype(np.float32) * eval_std + eval_mean
            j_rec = recover_from_ric_torch(torch.from_numpy(phys_rec)[None]).squeeze(0).numpy()
            st_rec, lv_rec, marg_rec, geom_rec, _ = infer_b6_full(b6, ui, j_rec, ui_cfg, seed=seed)
            x_tr = (phys_rec - train_mean) if False else (phys_rec - mean) / std
            pad_l = (4 - (L % 4)) % 4
            xp = np.pad(x_tr, ((0, pad_l), (0, 0)), mode='edge') if pad_l > 0 else x_tr
            with torch.no_grad():
                phys_ae = ae.decode(ae.encode(torch.from_numpy(xp[None]).to(device).float())).squeeze(0).cpu().numpy()[:L] * std + mean
            for src_lbl, ph_s in [('Recorded_ctrl', phys_rec), ('AE_ctrl', phys_ae)]:
                for m in ['P0', 'P3_robust']:
                    ph_m = optimize_motion(ph_s, st_rec, lv_rec, marg_rec, geom_rec, m, device, n_steps=args.steps)
                    fr = evaluate_motion_metrics(ph_m, ph_s, st_rec, lv_rec, geom_rec.cpu().numpy())
                    screen_res[src_lbl][m].append({'panel_index': idx, 'frozen': fr})

        def agg_list(lst, sub_k='frozen'):
            keys = list(lst[0][sub_k].keys())
            return {k: float(np.mean([r[sub_k][k] for r in lst if r[sub_k][k] is not None])) for k in keys if any(r[sub_k][k] is not None for r in lst)}

        summary = {
            'C_101k_ema': {m: {'frozen': agg_list(screen_res['C_101k_ema'][m], 'frozen'), 'reinferred': agg_list(screen_res['C_101k_ema'][m], 'reinferred')} for m in methods},
            'Recorded_ctrl': {m: agg_list(screen_res['Recorded_ctrl'][m], 'frozen') for m in ['P0', 'P3_robust']},
            'AE_ctrl': {m: agg_list(screen_res['AE_ctrl'][m], 'frozen') for m in ['P0', 'P3_robust']},
            'runtime_s': time.time() - t0,
        }
        (OUT_DIR / 'phase9_anchor_screen.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2))
        return

    # Full 256-item evaluation (C_101k_ema P0-P4 + Recorded/AE negative controls + T2M quality + plots/GIFs)
    n_items = len(items)
    n_steps = 80 if args.steps == 120 else args.steps
    lr = 4e-3 if n_steps == 80 else 3e-3

    # T2M Evaluator setup
    orig_build = evaluators.build_evaluators
    def build_patched(*a, **kw):
        a = list(a); a[-2] = '/disk1/jaehoon/MARDM/checkpoints'
        return orig_build(*a, **kw)
    evaluators.build_evaluators = build_patched
    ev = evaluators.Evaluators('t2m', device)
    glove = GloVe('/home/sogang/jaehoon/MARDM/glove', 'our_vab')

    def text_tensors(rows_b):
        we, po, lens = [], [], []
        for r in rows_b:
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

    ref_eval = ref_npz['normalized_motions']
    ref_embs = []
    with torch.no_grad():
        for start in range(0, n_items, 8):
            batch = sorted(items[start : start + 8], key=lambda r: len(r['tokens']) + 2, reverse=True)
            ix = np.array([int(r['panel_index']) for r in batch])
            words, pos, cl = text_tensors(batch)
            L_t = torch.tensor([r['frames'] for r in batch], device=device)
            (_, er), _ = ev.get_co_embeddings(words, pos, cl, [r['caption'] for r in batch], torch.from_numpy(ref_eval[ix]).to(device), L_t)
            ref_embs.append(er.cpu().numpy())
    rm, rc = calculate_activation_statistics(np.concatenate(ref_embs, axis=0))

    eval_norm_by_m = {m: np.zeros((n_items, 196, 67), dtype=np.float32) for m in methods}
    full_res = {'C_101k_ema': {m: [] for m in methods}, 'Recorded_ctrl': {m: [] for m in ['P0', 'P3_robust']}, 'AE_ctrl': {m: [] for m in ['P0', 'P3_robust']}}
    vis_cache = {}
    pick_walk = next(int(x['panel_index']) for x in items if x.get('category') == 'walking')
    pick_stat = next(int(x['panel_index']) for x in items if x.get('category') == 'stationary')
    pick_jump = next(int(x['panel_index']) for x in items if x.get('category') == 'jumping')
    pick_set = {pick_walk, pick_stat, pick_jump}

    for i, item in enumerate(items):
        L = int(item['frames'])
        cat = item.get('category', 'other')
        seed = 734101 + int(item['panel_index'])
        phys_gen = gen_c_npz['normalized_motions'][i, :L].astype(np.float32) * eval_std + eval_mean
        j_gen = recover_from_ric_torch(torch.from_numpy(phys_gen)[None]).squeeze(0).numpy()
        st_g, lv_g, marg_g, geom_g, pts_g = infer_b6_full(b6, ui, j_gen, ui_cfg, seed=seed)

        if int(item['panel_index']) in pick_set:
            vis_cache[int(item['panel_index'])] = {'item': item, 'st_g': st_g, 'lv_g': lv_g, 'geom_g': geom_g.cpu().numpy(), 'phys': {}, 'joints': {}, 'pts': {}}

        for m in methods:
            ph_m = optimize_motion(phys_gen, st_g, lv_g, marg_g, geom_g, m, device, n_steps=n_steps, lr=lr)
            eval_norm_by_m[m][i, :L] = (ph_m - eval_mean) / eval_std
            fr = evaluate_motion_metrics(ph_m, phys_gen, st_g, lv_g, geom_g.cpu().numpy())
            j_m = recover_from_ric_torch(torch.from_numpy(ph_m)[None]).squeeze(0).numpy()
            st_r, lv_r, _, geom_r, pts_r = infer_b6_full(b6, ui, j_m, ui_cfg, seed=seed) if m != 'P0' else (st_g, lv_g, marg_g, geom_g, pts_g)
            ri = evaluate_motion_metrics(ph_m, phys_gen, st_r, lv_r, geom_r.cpu().numpy())
            full_res['C_101k_ema'][m].append({'panel_index': int(item['panel_index']), 'category': cat, 'frozen': fr, 'reinferred': ri})
            if int(item['panel_index']) in pick_set:
                pts_f = support_point_positions_torch(
                    torch.from_numpy(j_m[:, [LEFT_ANKLE, RIGHT_ANKLE]]).permute(1, 0, 2),
                    torch.from_numpy(j_m[:, [LEFT_TOE, RIGHT_TOE]]).permute(1, 0, 2),
                    geom_g.cpu(),
                ).permute(1, 0, 2, 3).numpy()
                vis_cache[int(item['panel_index'])]['phys'][m] = ph_m
                vis_cache[int(item['panel_index'])]['joints'][m] = j_m
                vis_cache[int(item['panel_index'])]['pts'][m] = pts_f

        # Negative controls: Recorded & AE
        phys_rec = ref_npz['normalized_motions'][i, :L].astype(np.float32) * eval_std + eval_mean
        j_rec = recover_from_ric_torch(torch.from_numpy(phys_rec)[None]).squeeze(0).numpy()
        st_rec, lv_rec, marg_rec, geom_rec, _ = infer_b6_full(b6, ui, j_rec, ui_cfg, seed=seed)
        x_tr = (phys_rec - mean) / std
        pad_l = (4 - (L % 4)) % 4
        xp = np.pad(x_tr, ((0, pad_l), (0, 0)), mode='edge') if pad_l > 0 else x_tr
        with torch.no_grad():
            phys_ae = ae.decode(ae.encode(torch.from_numpy(xp[None]).to(device).float())).squeeze(0).cpu().numpy()[:L] * std + mean
        for src_lbl, ph_s in [('Recorded_ctrl', phys_rec), ('AE_ctrl', phys_ae)]:
            for m in ['P0', 'P3_robust']:
                ph_m = optimize_motion(ph_s, st_rec, lv_rec, marg_rec, geom_rec, m, device, n_steps=n_steps, lr=lr)
                fr = evaluate_motion_metrics(ph_m, ph_s, st_rec, lv_rec, geom_rec.cpu().numpy())
                full_res[src_lbl][m].append({'panel_index': int(item['panel_index']), 'category': cat, 'frozen': fr})

        if (i + 1) % 32 == 0:
            print(f'Full 256 eval: {i + 1}/{n_items} ({time.time() - t0:.1f}s)', flush=True)

    # T2M quality per method
    sel_seed = json.loads(PANEL_PATH.read_text())['selection_seed']
    quality = {}
    for m in methods:
        en = eval_norm_by_m[m]
        gen_embs, r_prec, match_d, clip_a = [], [], [], []
        with torch.no_grad():
            for start in range(0, n_items, 8):
                batch = sorted(items[start : start + 8], key=lambda r: len(r['tokens']) + 2, reverse=True)
                ix = np.array([int(r['panel_index']) for r in batch])
                words, pos, cl = text_tensors(batch)
                L_t = torch.tensor([r['frames'] for r in batch], device=device)
                (et2, eg), (ct2, cg) = ev.get_co_embeddings(words, pos, cl, [r['caption'] for r in batch], torch.from_numpy(en[ix]).to(device), L_t)
                r_prec.append(calculate_R_precision(et2.cpu().numpy(), eg.cpu().numpy(), top_k=3, sum_all=False))
                match_d.append(calculate_matching_score(et2.cpu().numpy(), eg.cpu().numpy(), sum_all=False))
                clip_a.extend((ct2 * cg).sum(-1).cpu().numpy().tolist())
                gen_embs.append(eg.cpu().numpy())
        ge_all = np.concatenate(gen_embs, axis=0)
        gm, gc = calculate_activation_statistics(ge_all)
        random.seed(sel_seed); np.random.seed(sel_seed)
        quality[m] = {
            'fid': float(calculate_frechet_distance(rm, rc, gm, gc)),
            'r_precision_top1_top2_top3': np.concatenate(r_prec).mean(0).tolist(),
            'matching_distance': float(np.concatenate(match_d).mean()),
            'diversity': float(calculate_diversity(ge_all, 100)),
            'clip_alignment': float(np.mean(clip_a)),
        }

    def agg_sub(lst, sub_k='frozen', cat_f=None):
        sub = [r for r in lst if (cat_f is None or r.get('category') == cat_f)]
        if not sub:
            return {'n': 0}
        keys = list(sub[0][sub_k].keys())
        return {'n': len(sub), **{k: float(np.mean([r[sub_k][k] for r in sub if r[sub_k][k] is not None])) for k in keys if any(r[sub_k][k] is not None for r in sub)}}

    summary_full = {
        'quality': quality,
        'C_101k_ema': {
            m: {
                lbl: {'frozen': agg_sub(full_res['C_101k_ema'][m], 'frozen', cf), 'reinferred': agg_sub(full_res['C_101k_ema'][m], 'reinferred', cf)}
                for lbl, cf in [('overall', None), ('walking', 'walking'), ('running', 'running'), ('stationary', 'stationary'), ('jumping', 'jumping'), ('deliberate_foot_lift', 'deliberate_foot_lift')]
            }
            for m in methods
        },
        'Recorded_ctrl': {m: agg_sub(full_res['Recorded_ctrl'][m], 'frozen') for m in ['P0', 'P3_robust']},
        'AE_ctrl': {m: agg_sub(full_res['AE_ctrl'][m], 'frozen') for m in ['P0', 'P3_robust']},
    }

    # Save 3 trajectory plots + 3 animations
    for p_idx, tag_lbl in [(pick_walk, 'walking'), (pick_stat, 'stationary'), (pick_jump, 'jumping')]:
        vc = vis_cache[p_idx]
        L = int(vc['item']['frames'])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for m, col in [('P0', '#7f7f7f'), ('P1', '#9467bd'), ('P2_hard', '#ff7f0e'), ('P3_robust', '#1f77b4'), ('P4', '#2ca02c')]:
            pts = vc['pts'][m]
            axes[0].plot(pts[:, 0, 1, 0] * 100, pts[:, 0, 1, 2] * 100, label=m, color=col, lw=1.3)
            axes[1].plot(pts[:, 1, 1, 0] * 100, pts[:, 1, 1, 2] * 100, label=m, color=col, lw=1.3)
        axes[0].set_title(f'Left PAD X-Z ({tag_lbl})'); axes[0].set_xlabel('X (cm)'); axes[0].set_ylabel('Z (cm)'); axes[0].set_aspect('equal'); axes[0].legend(fontsize=8)
        axes[1].set_title(f'Right PAD X-Z ({tag_lbl})'); axes[1].set_xlabel('X (cm)'); axes[1].set_ylabel('Z (cm)'); axes[1].set_aspect('equal'); axes[1].legend(fontsize=8)
        fig.suptitle(f"[{tag_lbl}] idx={p_idx} ({vc['item']['motion_id']}): {vc['item']['caption'][:65]}", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f'traj_{tag_lbl}_{p_idx}.png', dpi=140)
        plt.close(fig)

        # Animation comparing P0, P2_hard, P3_robust, P4
        j_list = [vc['joints'][m] for m in ['P0', 'P2_hard', 'P3_robust', 'P4']]
        all_z = np.concatenate([j[:, :, 2] for j in j_list])
        all_y = np.concatenate([j[:, :, 1] for j in j_list])
        fig_a, ax_a = plt.subplots(1, 4, figsize=(14, 3.8))
        lns = []
        for ax, ttl in zip(ax_a, ['P0: Orig', 'P2_hard: All-Contact Vel', 'P3_robust: Anchor', 'P4: Slide-Exempt']):
            ax.axhline(0.0, color='#2ca02c', ls='--', lw=1.0)
            ax.set_xlim(float(all_z.min()) - 0.3, float(all_z.max()) + 0.3)
            ax.set_ylim(min(float(all_y.min()) - 0.1, -0.1), max(float(all_y.max()) + 0.15, 1.8))
            ax.set_aspect('equal'); ax.set_title(ttl, fontsize=9)
            lns.append([ax.plot([], [], '-', lw=1.7, color='#1f77b4')[0] for _ in HML_CHAINS])
        fig_a.suptitle(f"[{tag_lbl}] idx={p_idx} ({vc['item']['motion_id']})", fontsize=10)
        f_ids = list(range(0, L, 2))
        def _upd(fi):
            ti = f_ids[fi]
            for ch_lns, js in zip(lns, j_list):
                for ln, ch in zip(ch_lns, HML_CHAINS):
                    ln.set_data(js[ti, ch, 2], js[ti, ch, 1])
            return []
        anim = FuncAnimation(fig_a, _upd, frames=len(f_ids), interval=100, blit=False)
        anim.save(str(OUT_DIR / f'anim_{tag_lbl}_{p_idx}.gif'), writer=PillowWriter(fps=10))
        plt.close(fig_a)

    summary_full['runtime_s'] = float(time.time() - t0)
    (OUT_DIR / 'phase9_anchor_full_summary.json').write_text(json.dumps(summary_full, indent=2) + '\n')
    print(f'Saved phase9_anchor_full_summary.json, 3 plots, and 3 GIFs ({time.time() - t0:.1f}s)')


if __name__ == '__main__':
    main()
