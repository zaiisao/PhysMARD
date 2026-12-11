#!/usr/bin/env python3
"""Phase 8B: Shared-graph gradient additivity, statistical anchor model comparison, and AR(1) gradient audit."""
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
sys.path.insert(0, str(ROOT))
sys.path.extend([
    '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f',
    '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance',
])

from original_raw_B6_source.inference import load_model as load_b6_model
from models.AE import AE_models
from models.MARDM import MARDM_models, lengths_to_mask
from models.endpoint_reconstruction import (
    LEFT_ANKLE,
    LEFT_TOE,
    RIGHT_ANKLE,
    RIGHT_TOE,
    anchor_residual,
    calibrate_sigma2,
    gaussian_episode_nll,
    infer_coherent_b6_supervision,
    recover_from_ric_torch,
    support_point_positions_torch,
    velocity_residual,
)
from utils.datasets import Text2MotionDataset

CKPT_96K = Path('/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/update096000.tar')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
CAL_JSON = ROOT / 'experiments/from_scratch/diagnostics/optimization_preflight/calibrated_variances.json'
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase8b_statistical'


def helmert_matrix(n: int, dtype=np.float64) -> np.ndarray:
    H = np.zeros((n, n - 1), dtype=dtype)
    for j in range(n - 1):
        H[: j + 1, j] = 1.0
        H[j + 1, j] = -(j + 1)
        H[:, j] /= np.linalg.norm(H[:, j])
    return H


def ar1_contrast_cov_np(n: int, rho: float) -> np.ndarray:
    idx = np.arange(n)
    C = rho ** np.abs(idx[:, None] - idx[None, :])
    H = helmert_matrix(n)
    return H.T @ C @ H


def ar1_episode_nll_torch(p_horiz: torch.Tensor, sigma2: float, rho: float) -> torch.Tensor:
    """Normalized AR(1) Gaussian NLL in Helmert contrast coordinates for p_horiz [n, 2]."""
    n = int(p_horiz.shape[0])
    if n <= 1:
        return p_horiz.new_zeros(())
    H_np = helmert_matrix(n, dtype=np.float64)
    idx = np.arange(n)
    C_np = rho ** np.abs(idx[:, None] - idx[None, :])
    S_np = H_np.T @ C_np @ H_np  # [n-1, n-1]
    L_np = np.linalg.cholesky(S_np)
    logdet_S = 2.0 * float(np.sum(np.log(np.diag(L_np))))
    S_inv = np.linalg.inv(S_np)

    H_t = torch.from_numpy(H_np).to(device=p_horiz.device, dtype=p_horiz.dtype)
    S_inv_t = torch.from_numpy(S_inv).to(device=p_horiz.device, dtype=p_horiz.dtype)
    Z = H_t.T @ p_horiz  # [n-1, 2]
    quad = torch.sum(Z * (S_inv_t @ Z))
    return quad / (2.0 * sigma2) + (n - 1) * math.log(2.0 * math.pi * sigma2) + logdet_S


def rw_contrast_nll_np(p_horiz: np.ndarray, sigma_vel_sq: float) -> float:
    """Exact Random Walk NLL in Helmert contrast coordinates: R_Delta/(2*s2) + (n-1)*log(2*pi*s2) - log(n)."""
    n = p_horiz.shape[0]
    if n <= 1:
        return 0.0
    r_delta = float(np.sum((p_horiz[1:] - p_horiz[:-1]) ** 2))
    return r_delta / (2.0 * sigma_vel_sq) + (n - 1) * math.log(2.0 * math.pi * sigma_vel_sq) - math.log(n)


def indep_contrast_nll_np(p_horiz: np.ndarray, sigma_anc_sq: float) -> float:
    n = p_horiz.shape[0]
    if n <= 1:
        return 0.0
    centered = p_horiz - p_horiz.mean(axis=0, keepdims=True)
    r_anc = float(np.sum(centered ** 2))
    return r_anc / (2.0 * sigma_anc_sq) + (n - 1) * math.log(2.0 * math.pi * sigma_anc_sq)


def verify_ar1_limits():
    rng = np.random.default_rng(42)
    p = rng.normal(size=(25, 2))
    p_t = torch.from_numpy(p)
    s2 = 1.5e-5
    # Limit 1: rho = 0 -> Independent Anchor
    nll_ar0 = float(ar1_episode_nll_torch(p_t, s2, 0.0))
    nll_ind = indep_contrast_nll_np(p, s2)
    assert abs(nll_ar0 - nll_ind) < 1e-10, (nll_ar0, nll_ind)

    # Limit 2: rho -> 1^- with sigma_vel_sq = 2*(1-rho)*sigma^2 -> Random Walk
    rho = 1.0 - 1e-6
    s2_ar = s2 / (2.0 * (1.0 - rho))
    nll_ar1 = float(ar1_episode_nll_torch(p_t, s2_ar, rho))
    nll_rw = rw_contrast_nll_np(p, s2)
    rel_err = abs(nll_ar1 - nll_rw) / max(abs(nll_rw), 1.0)
    assert rel_err < 1e-5, (nll_ar1, nll_rw, rel_err)
    return {'rho0_diff': abs(nll_ar0 - nll_ind), 'rho1_rel_diff': rel_err}


def extract_episodes(train_ds, indices, b6, ui, cfg, mean_t, std_t):
    episodes = []
    for step_i, ds_idx in enumerate(indices):
        _, motion_norm, m_len = train_ds[ds_idx]
        L = int(m_len)
        m_t = torch.from_numpy(motion_norm[:L]).float()
        joints = recover_from_ric_torch(m_t * std_t + mean_t).numpy()
        sup = infer_coherent_b6_supervision(b6, ui, joints, cfg, seed=3407 + step_i)
        j_t = torch.from_numpy(joints)
        for side, ai, ti, key in [(0, LEFT_ANKLE, LEFT_TOE, 'episodes_left'), (1, RIGHT_ANKLE, RIGHT_TOE, 'episodes_right')]:
            pts = support_point_positions_torch(j_t[None, :, ai], j_t[None, :, ti], sup['geom'][side : side + 1]).squeeze(0)
            for lm_idx, a, e in sup[key]:
                if e - a <= 1:
                    continue
                ph = pts[a:e, lm_idx][:, [0, 2]].numpy().astype(np.float64)
                episodes.append({'n': e - a, 'lm': int(lm_idx), 'ph': ph})
    return episodes


def shared_graph_additivity_check(mardm, ae, latents, captions, m_lens, sups, mean_t, std_t, sig_anc_sq, device):
    b, d, l = latents.shape[0], latents.shape[1], latents.shape[2]
    lat_bld = latents.permute(0, 2, 1)
    non_pad = lengths_to_mask(m_lens, l)
    lat_bld = torch.where(non_pad.unsqueeze(-1), lat_bld, torch.zeros_like(lat_bld))

    torch.manual_seed(777)
    mask = (torch.rand((b, l), device=device) < 0.5) & non_pad
    inp = torch.where(mask.unsqueeze(-1), mardm.mask_latent.repeat(b, l, 1), lat_bld)
    with torch.no_grad():
        cond_vec = mardm.encode_text(captions)

    mardm.eval()  # Deterministic forward (no dropout noise) on shared graph
    z_cond = mardm.forward(inp, cond_vec, ~non_pad, False)
    diff = mardm.DiffMLPs.train_diffusion
    t0 = torch.zeros(b * l, dtype=torch.long, device=device)
    x_t = diff.q_sample(lat_bld.reshape(b * l, d), t0)
    pred_x0 = mardm.DiffMLPs.net(x_t, t0, c=z_cond.reshape(b * l, -1)).reshape(b, l, d)
    z_coh = torch.where(mask.unsqueeze(-1), pred_x0, lat_bld)
    z_coh = torch.where(non_pad.unsqueeze(-1), z_coh, torch.zeros_like(z_coh))
    joints_ep = recover_from_ric_torch(ae.decode(z_coh[:8].permute(0, 2, 1)) * std_t + mean_t)

    scale = (float(b) / 8.0) / (float(b) * 10240.0)
    loss_bins = {'short': joints_ep.new_zeros(()), 'medium': joints_ep.new_zeros(()), 'long': joints_ep.new_zeros(())}
    for li in range(8):
        geom = sups[li]['geom'].to(device=device, dtype=joints_ep.dtype)
        j_seq = joints_ep[li]
        for side, ai, ti, key in [(0, LEFT_ANKLE, LEFT_TOE, 'episodes_left'), (1, RIGHT_ANKLE, RIGHT_TOE, 'episodes_right')]:
            pts = support_point_positions_torch(j_seq[None, :, ai], j_seq[None, :, ti], geom[side : side + 1]).squeeze(0)
            for lm_idx, a, e in sups[li][key]:
                n = e - a
                if n <= 1:
                    continue
                nll = scale * gaussian_episode_nll(anchor_residual(pts[a:e, lm_idx][:, [0, 2]]), n, sig_anc_sq)
                if n < 10:
                    loss_bins['short'] = loss_bins['short'] + nll
                elif n < 30:
                    loss_bins['medium'] = loss_bins['medium'] + nll
                else:
                    loss_bins['long'] = loss_bins['long'] + nll

    params = [p for p in mardm.parameters() if p.requires_grad]
    g_vecs = {}
    for k, lv in loss_bins.items():
        gs = torch.autograd.grad(lv, params, retain_graph=True, allow_unused=True)
        g_vecs[k] = torch.cat([g.detach().float().reshape(-1) if g is not None else torch.zeros_like(p, dtype=torch.float32).reshape(-1) for p, g in zip(params, gs)])
    loss_full = loss_bins['short'] + loss_bins['medium'] + loss_bins['long']
    gs_full = torch.autograd.grad(loss_full, params, retain_graph=False, allow_unused=True)
    g_full = torch.cat([g.detach().float().reshape(-1) if g is not None else torch.zeros_like(p, dtype=torch.float32).reshape(-1) for p, g in zip(params, gs_full)])
    g_sum = g_vecs['short'] + g_vecs['medium'] + g_vecs['long']
    add_err = float((g_full - g_sum).norm())
    return {
        'full_grad_norm': float(g_full.norm()),
        'short_grad_norm': float(g_vecs['short'].norm()),
        'medium_grad_norm': float(g_vecs['medium'].norm()),
        'long_grad_norm': float(g_vecs['long'].norm()),
        'vector_sum_grad_norm': float(g_sum.norm()),
        'vector_additivity_l2_error': add_err,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    limits = verify_ar1_limits()
    print('AR(1) limits verified:', limits)

    data_root = Path('/disk4/jaehoon/HumanML3D')
    mean, std = np.load(data_root / 'Mean.npy'), np.load(data_root / 'Std.npy')
    mean_t, std_t = torch.from_numpy(mean).float(), torch.from_numpy(std).float()
    random.seed(3407); np.random.seed(3407); torch.manual_seed(3407)
    train_ds = Text2MotionDataset(
        mean, std, str(data_root / 'train.txt'), 't2m',
        str(data_root / 'new_joint_vecs'), str(data_root / 'texts'), 4, 196, 20, evaluation=False,
    )

    spec = importlib.util.spec_from_file_location('ui_8b', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    cfg = ui.Config(name='b6_8b', arm='unrestricted')

    fit_idx = np.linspace(0, len(train_ds) - 1, 1024, dtype=int).tolist()
    fit_set = set(fit_idx)
    eval_candidates = [i for i in range(len(train_ds)) if i not in fit_set]
    eval_idx = [eval_candidates[i] for i in np.linspace(0, len(eval_candidates) - 1, 512, dtype=int)]

    fit_eps = extract_episodes(train_ds, fit_idx, b6, ui, cfg, mean_t, std_t)
    eval_eps = extract_episodes(train_ds, eval_idx, b6, ui, cfg, mean_t, std_t)
    print(f'Extracted {len(fit_eps)} fit episodes (1024 motions) and {len(eval_eps)} eval episodes (512 disjoint train motions)')

    # Statistical characterization on fit_eps
    pos_ac = {lag: [] for lag in [1, 2, 3, 5, 10]}
    disp_ac1 = []
    by_dur = {'short_lt_0.5s': [], 'medium_0.5_to_1.5s': [], 'long_ge_1.5s': []}
    for ep in fit_eps:
        p = ep['ph']
        n = ep['n']
        c = p - p.mean(axis=0, keepdims=True)
        var = float(np.sum(c ** 2))
        if var > 1e-12:
            for lag in pos_ac:
                if n > lag + 1:
                    pos_ac[lag].append(float(np.sum(c[lag:] * c[:-lag])) / var)
        dp = np.diff(p, axis=0)
        if len(dp) >= 3:
            dpc = dp - dp.mean(axis=0, keepdims=True)
            dv = float(np.sum(dpc ** 2))
            if dv > 1e-12:
                disp_ac1.append(float(np.sum(dpc[1:] * dpc[:-1])) / dv)
        r_a = float(np.sum(c ** 2))
        r_d = float(np.sum(dp ** 2))
        nd = float(np.linalg.norm(p[-1] - p[0]))
        rec = (r_a, r_d, n - 1, nd)
        if n < 10:
            by_dur['short_lt_0.5s'].append(rec)
        elif n < 30:
            by_dur['medium_0.5_to_1.5s'].append(rec)
        else:
            by_dur['long_ge_1.5s'].append(rec)

    # Fit 3 models on fit_eps
    sig_anc_sq = calibrate_sigma2([float(np.sum((e['ph'] - e['ph'].mean(0, keepdims=True)) ** 2)) for e in fit_eps], [e['n'] for e in fit_eps])
    sig_vel_sq = calibrate_sigma2([float(np.sum(np.diff(e['ph'], axis=0) ** 2)) for e in fit_eps], [e['n'] for e in fit_eps])

    # Precompute Helmert Z_k for fit and eval episodes, and fit AR(1) rho via grid + refinement
    unique_ns = sorted({e['n'] for e in fit_eps} | {e['n'] for e in eval_eps})
    H_cache = {n: helmert_matrix(n) for n in unique_ns}
    fit_Z = [(e['n'], H_cache[e['n']].T @ e['ph']) for e in fit_eps]
    eval_Z = [(e['n'], H_cache[e['n']].T @ e['ph']) for e in eval_eps]
    total_dof_fit = 2 * sum(n - 1 for n, _ in fit_Z)
    total_dof_eval = 2 * sum(n - 1 for n, _ in eval_Z)

    def eval_ar1_fit(rho_val):
        S_inv_c, logdet_c = {}, {}
        for n in unique_ns:
            S = ar1_contrast_cov_np(n, rho_val)
            L = np.linalg.cholesky(S)
            logdet_c[n] = 2.0 * float(np.sum(np.log(np.diag(L))))
            S_inv_c[n] = np.linalg.inv(S)
        quad_sum = sum(float(np.sum(Z * (S_inv_c[n] @ Z))) for n, Z in fit_Z)
        s2_mle = quad_sum / total_dof_fit
        nll = 0.5 * total_dof_fit * (1.0 + math.log(2.0 * math.pi * s2_mle)) + sum(logdet_c[n] for n, _ in fit_Z)
        return nll, s2_mle, S_inv_c, logdet_c

    best = None
    for rho_cand in np.concatenate([np.linspace(0.5, 0.98, 25), np.linspace(0.982, 0.9995, 20)]):
        nll, s2_mle, _, _ = eval_ar1_fit(float(rho_cand))
        if best is None or nll < best[0]:
            best = (nll, float(rho_cand), s2_mle)
    best_rho, best_s2 = best[1], best[2]
    _, _, S_inv_best, logdet_best = eval_ar1_fit(best_rho)

    # Evaluate all 3 models on disjoint 512-motion eval_eps in same Helmert coordinates
    nll_ind_eval = sum(indep_contrast_nll_np(e['ph'], sig_anc_sq) for e in eval_eps)
    nll_rw_eval = sum(rw_contrast_nll_np(e['ph'], sig_vel_sq) for e in eval_eps)
    nll_ar1_eval = sum(
        float(np.sum(Z * (S_inv_best[n] @ Z))) / (2.0 * best_s2) + (n - 1) * math.log(2.0 * math.pi * best_s2) + logdet_best[n]
        for n, Z in eval_Z
    )

    # Shared-graph additivity + AR(1) vs Anchor vs Velocity gradient on GPU 2
    device = torch.device('cuda:2')
    torch.cuda.set_device(2)
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)
    for p in ae.parameters():
        p.requires_grad_(False)
    ck = torch.load(CKPT_96K, map_location='cpu', weights_only=False)
    mardm = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)
    mardm.load_state_dict(ck['mardm'], strict=False)

    ids = list(range(0, 320, 10))
    caps, mots, lens, sups = [], [], [], []
    for idx_i, ds_i in enumerate(ids):
        c, m, L = train_ds[ds_i]
        caps.append(c); mots.append(torch.from_numpy(m)); lens.append(int(L))
    mot_t = torch.stack(mots).to(device=device, dtype=torch.float32)
    len_t = torch.tensor(lens, device=device, dtype=torch.long)
    mean_d, std_d = mean_t.to(device), std_t.to(device)
    with torch.no_grad():
        lat_t = ae.encode(mot_t)
        j_np = recover_from_ric_torch(mot_t * std_d + mean_d).cpu().numpy()
    for idx_i in range(len(ids)):
        sups.append(infer_coherent_b6_supervision(b6, ui, j_np[idx_i, :lens[idx_i]], cfg, seed=10000 + idx_i))

    additivity = shared_graph_additivity_check(mardm, ae, lat_t, caps, len_t // 4, sups, mean_d, std_d, sig_anc_sq, device)

    # AR(1) vs Anchor vs Velocity gradient norm on same shared batch
    mardm.eval()
    b, d, l = lat_t.shape[0], lat_t.shape[1], lat_t.shape[2]
    lat_bld = lat_t.permute(0, 2, 1)
    non_pad = lengths_to_mask(len_t // 4, l)
    lat_bld = torch.where(non_pad.unsqueeze(-1), lat_bld, torch.zeros_like(lat_bld))
    torch.manual_seed(777)
    mask = (torch.rand((b, l), device=device) < 0.5) & non_pad
    with torch.no_grad():
        cond_vec = mardm.encode_text(caps)
    scale = (float(b) / 8.0) / (float(b) * 10240.0)
    grad_cmp = {}
    for mname in ['velocity', 'anchor', 'ar1']:
        mardm.zero_grad(set_to_none=True)
        inp = torch.where(mask.unsqueeze(-1), mardm.mask_latent.repeat(b, l, 1), lat_bld)
        z_cond = mardm.forward(inp, cond_vec, ~non_pad, False)
        diff = mardm.DiffMLPs.train_diffusion
        t0_v = torch.zeros(b * l, dtype=torch.long, device=device)
        x_t = diff.q_sample(lat_bld.reshape(b * l, d), t0_v)
        pred_x0 = mardm.DiffMLPs.net(x_t, t0_v, c=z_cond.reshape(b * l, -1)).reshape(b, l, d)
        z_coh = torch.where(mask.unsqueeze(-1), pred_x0, lat_bld)
        z_coh = torch.where(non_pad.unsqueeze(-1), z_coh, torch.zeros_like(z_coh))
        joints_ep = recover_from_ric_torch(ae.decode(z_coh[:8].permute(0, 2, 1)) * std_d + mean_d)
        lp = joints_ep.new_zeros(())
        for li in range(8):
            geom = sups[li]['geom'].to(device=device, dtype=joints_ep.dtype)
            j_seq = joints_ep[li]
            for side, ai, ti, key in [(0, LEFT_ANKLE, LEFT_TOE, 'episodes_left'), (1, RIGHT_ANKLE, RIGHT_TOE, 'episodes_right')]:
                pts = support_point_positions_torch(j_seq[None, :, ai], j_seq[None, :, ti], geom[side : side + 1]).squeeze(0)
                for lm_idx, a, e in sups[li][key]:
                    if e - a <= 1:
                        continue
                    ph = pts[a:e, lm_idx][:, [0, 2]]
                    if mname == 'velocity':
                        lp = lp + scale * gaussian_episode_nll(velocity_residual(ph), e - a, sig_vel_sq)
                    elif mname == 'anchor':
                        lp = lp + scale * gaussian_episode_nll(anchor_residual(ph), e - a, sig_anc_sq)
                    else:
                        lp = lp + scale * ar1_episode_nll_torch(ph, best_s2, best_rho)
        lp.backward()
        grad_cmp[mname] = float(torch.sqrt(sum(p.grad.detach().float().square().sum() for p in mardm.parameters() if p.grad is not None)))

    # Constant-drift AR(1) vs Anchor vs Velocity gradient through cumsum(root) at n=196
    drift_cmp = {}
    v = torch.tensor([0.01, 0.0], dtype=torch.float64)
    for mname in ['velocity', 'anchor', 'ar1']:
        u = v[None, :].repeat(195, 1).detach().clone().requires_grad_(True)
        rxz = torch.cat([torch.zeros(1, 2, dtype=torch.float64), torch.cumsum(u, dim=0)], dim=0)
        if mname == 'velocity':
            nll_d = gaussian_episode_nll(velocity_residual(rxz), 196, sig_vel_sq)
        elif mname == 'anchor':
            nll_d = gaussian_episode_nll(anchor_residual(rxz), 196, sig_anc_sq)
        else:
            nll_d = ar1_episode_nll_torch(rxz, best_s2, best_rho)
        nll_d.backward()
        drift_cmp[mname] = float(u.grad.norm())

    out = {
        'ar1_limits': limits,
        'shared_graph_additivity': additivity,
        'fit_stats': {
            'n_episodes': len(fit_eps),
            'pos_autocorr_means': {str(k): float(np.mean(v)) for k, v in pos_ac.items()},
            'disp_autocorr_lag1_mean': float(np.mean(disp_ac1)),
            'by_duration': {
                k: {
                    'n_episodes': len(v),
                    'sigma_anc_sq': sum(x[0] for x in v) / (2 * sum(x[2] for x in v)),
                    'sigma_vel_sq': sum(x[1] for x in v) / (2 * sum(x[2] for x in v)),
                    'mean_net_disp_cm': float(np.mean([x[3] * 100.0 for x in v])),
                }
                for k, v in by_dur.items()
            },
        },
        'fitted_models': {
            'indep_anchor_sigma2': sig_anc_sq,
            'random_walk_sigma2': sig_vel_sq,
            'ar1_rho': best_rho,
            'ar1_sigma2': best_s2,
        },
        'heldout_eval_nll': {
            'n_episodes': len(eval_eps),
            'total_dof': total_dof_eval,
            'indep_anchor_nats': nll_ind_eval,
            'random_walk_nats': nll_rw_eval,
            'ar1_nats': nll_ar1_eval,
            'nats_per_dof': {
                'indep_anchor': nll_ind_eval / total_dof_eval,
                'random_walk': nll_rw_eval / total_dof_eval,
                'ar1': nll_ar1_eval / total_dof_eval,
            },
        },
        'batch_grad_norms_eval_mode': grad_cmp,
        'constant_drift_196_nll_grad_u': drift_cmp,
        'runtime_s': time.time() - t0,
    }
    (OUT_DIR / 'phase8b_results.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
