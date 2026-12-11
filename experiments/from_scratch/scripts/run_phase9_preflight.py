#!/usr/bin/env python3
"""Phase 9 Final Preflight:
1. Corrected source-motion grouping (mirrored 'M...' and caption-derived subclips '<X>_...').
2. Compare pooled, inverse-duration (sigma^2 = c/(n-1)), and fitted power-law variances on disjoint training subsets.
3. Corrected RMS displacement aggregation: sqrt(mean(2*(n-1)*sigma^2)).
4. Shared-graph gradient verification from the 101k Arm C checkpoint.
"""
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
    calibrate_sigma2,
    infer_coherent_b6_supervision,
    recover_from_ric_torch,
    support_point_positions_torch,
    velocity_residual,
)
from utils.datasets import Text2MotionDataset

CKPT_C_101K = Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase9_pilot'


def true_source_id(name: str) -> str:
    """Canonical source-motion ID stripping mirrored 'M' and caption-subclip '<X>_' prefixes."""
    tail = name.split('_')[-1]
    return tail.lstrip('M')


def dur_bin(n: int) -> str:
    if n < 10:
        return 'short_lt_0.5s'
    if n < 30:
        return 'medium_0.5_to_1.5s'
    return 'long_ge_1.5s'


def rw_nll_np(r_delta: float, n: int, s2: float) -> float:
    return r_delta / (2.0 * s2) + (n - 1) * math.log(2.0 * math.pi * s2) - math.log(n)


def rw_nll_torch(p_horiz: torch.Tensor, s2: float) -> torch.Tensor:
    n = int(p_horiz.shape[0])
    if n <= 1:
        return p_horiz.new_zeros(())
    return velocity_residual(p_horiz) / (2.0 * s2) + (n - 1) * math.log(2.0 * math.pi * s2) - math.log(n)


def extract_episodes(train_ds, indices, b6, ui, cfg, mean_t, std_t, seed_base: int):
    episodes = []
    for k_i, ds_idx in enumerate(indices):
        _, motion_norm, m_len = train_ds[ds_idx]
        L = int(m_len)
        m_t = torch.from_numpy(motion_norm[:L]).float()
        joints = recover_from_ric_torch(m_t * std_t + mean_t).numpy()
        sup = infer_coherent_b6_supervision(b6, ui, joints, cfg, seed=seed_base + k_i)
        j_t = torch.from_numpy(joints)
        src_id = true_source_id(train_ds.name_list[ds_idx])
        for side, ai, ti, key in [(0, LEFT_ANKLE, LEFT_TOE, 'episodes_left'), (1, RIGHT_ANKLE, RIGHT_TOE, 'episodes_right')]:
            pts = support_point_positions_torch(j_t[None, :, ai], j_t[None, :, ti], sup['geom'][side : side + 1]).squeeze(0)
            for lm_idx, a, e in sup[key]:
                if e - a <= 1:
                    continue
                ph = pts[a:e, lm_idx][:, [0, 2]].numpy().astype(np.float64)
                r_d = float(np.sum(np.diff(ph, axis=0) ** 2))
                net_d = float(np.linalg.norm(ph[-1] - ph[0]))
                episodes.append({
                    'src_id': src_id,
                    'name': train_ds.name_list[ds_idx],
                    'n': e - a,
                    'lm': int(lm_idx),
                    'bin': dur_bin(e - a),
                    'r_delta': r_d,
                    'net_disp_m': net_d,
                })
    return episodes


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_root = Path('/disk4/jaehoon/HumanML3D')
    mean, std = np.load(data_root / 'Mean.npy'), np.load(data_root / 'Std.npy')
    mean_t, std_t = torch.from_numpy(mean).float(), torch.from_numpy(std).float()

    random.seed(3407); np.random.seed(3407); torch.manual_seed(3407)
    train_ds = Text2MotionDataset(
        mean, std, str(data_root / 'train.txt'), 't2m',
        str(data_root / 'new_joint_vecs'), str(data_root / 'texts'), 4, 196, 20, evaluation=False,
    )

    all_src_ids = sorted({true_source_id(n) for n in train_ds.name_list})
    rng = np.random.default_rng(3407)
    perm_ids = rng.permutation(len(all_src_ids))
    fit_src = {all_src_ids[i] for i in perm_ids[:1024]}
    eval_src = {all_src_ids[i] for i in perm_ids[1024 : 1024 + 512]}
    assert len(fit_src & eval_src) == 0

    fit_idx = [i for i, n in enumerate(train_ds.name_list) if true_source_id(n) in fit_src][:1024]
    eval_idx = [i for i, n in enumerate(train_ds.name_list) if true_source_id(n) in eval_src][:512]
    assert len({true_source_id(train_ds.name_list[i]) for i in fit_idx} & {true_source_id(train_ds.name_list[i]) for i in eval_idx}) == 0

    spec = importlib.util.spec_from_file_location('ui_9p', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    cfg = ui.Config(name='b6_9p', arm='unrestricted')

    fit_eps = extract_episodes(train_ds, fit_idx, b6, ui, cfg, mean_t, std_t, seed_base=10000)
    eval_eps = extract_episodes(train_ds, eval_idx, b6, ui, cfg, mean_t, std_t, seed_base=50000)

    # 1. Pooled MLE: sigma^2_pooled = sum(R_k) / (2 * sum(n_k - 1))
    s2_pooled = calibrate_sigma2([e['r_delta'] for e in fit_eps], [e['n'] for e in fit_eps])

    # 2. Inverse-duration MLE: sigma^2_inv(n) = c_inv / (n - 1)
    # Exact MLE: c_inv = sum((n_k - 1) * R_k) / (2 * sum(n_k - 1))
    dof_fit = sum(e['n'] - 1 for e in fit_eps)
    c_inv = sum((e['n'] - 1) * e['r_delta'] for e in fit_eps) / (2.0 * dof_fit)

    # 3. Power-law MLE: sigma^2_pl(n) = exp(alpha) * (n - 1)^beta
    log_n1 = np.array([math.log(e['n'] - 1) for e in fit_eps])
    r_arr = np.array([e['r_delta'] for e in fit_eps])
    best_pl = None
    for beta in np.linspace(-1.5, 0.0, 151):
        w = np.exp(-beta * log_n1)
        alpha = math.log(float(np.sum(w * r_arr) / (2.0 * dof_fit)))
        nll = sum(rw_nll_np(e['r_delta'], e['n'], math.exp(alpha + beta * math.log(e['n'] - 1))) for e in fit_eps)
        if best_pl is None or nll < best_pl[0]:
            best_pl = (nll, float(alpha), float(beta))
    _, pl_alpha, pl_beta = best_pl

    # 4. Evaluate on disjoint 512 source-motion held-out set
    total_dof = 2 * sum(e['n'] - 1 for e in eval_eps)
    nll_pooled = sum(rw_nll_np(e['r_delta'], e['n'], s2_pooled) for e in eval_eps)
    nll_inv = sum(rw_nll_np(e['r_delta'], e['n'], c_inv / (e['n'] - 1)) for e in eval_eps)
    nll_pl = sum(rw_nll_np(e['r_delta'], e['n'], math.exp(pl_alpha + pl_beta * math.log(e['n'] - 1))) for e in eval_eps)

    # Corrected RMS displacement aggregation: sqrt(mean(2 * (n - 1) * s2(n))) * 100
    bins = ['short_lt_0.5s', 'medium_0.5_to_1.5s', 'long_ge_1.5s']
    bin_eval = {}
    for b in bins:
        sub = [e for e in eval_eps if e['bin'] == b]
        obs_rms = math.sqrt(float(np.mean([e['net_disp_m'] ** 2 for e in sub]))) * 100.0
        pred_rms_pooled = math.sqrt(float(np.mean([2.0 * (e['n'] - 1) * s2_pooled for e in sub]))) * 100.0
        pred_rms_inv = math.sqrt(float(np.mean([2.0 * (e['n'] - 1) * (c_inv / (e['n'] - 1)) for e in sub]))) * 100.0
        pred_rms_pl = math.sqrt(float(np.mean([2.0 * (e['n'] - 1) * math.exp(pl_alpha + pl_beta * math.log(e['n'] - 1)) for e in sub]))) * 100.0
        emp_bin_s2 = calibrate_sigma2([e['r_delta'] for e in sub], [e['n'] for e in sub])
        bin_eval[b] = {
            'n_episodes': len(sub),
            'emp_sigma_vel_sq': emp_bin_s2,
            'obs_rms_net_disp_cm': obs_rms,
            'pred_rms_net_disp_pooled_cm': pred_rms_pooled,
            'pred_rms_net_disp_inv_dur_cm': pred_rms_inv,
            'pred_rms_net_disp_power_law_cm': pred_rms_pl,
        }

    # 5. Shared-graph gradient check from Arm C 101k checkpoint (on GPU 2)
    device = torch.device('cuda:2')
    torch.cuda.set_device(2)
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)
    for p in ae.parameters():
        p.requires_grad_(False)
    ck = torch.load(CKPT_C_101K, map_location='cpu', weights_only=False)
    mardm = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)
    mardm.load_state_dict(ck['mardm'], strict=False)
    mardm.eval()

    ids = list(range(0, 320, 10))
    caps, mots, lens, sups = [], [], [], []
    for ds_i in ids:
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

    b_sz, d_ch, l_tok = lat_t.shape
    lat_bld = lat_t.permute(0, 2, 1)
    non_pad = lengths_to_mask(len_t // 4, l_tok)
    lat_bld = torch.where(non_pad.unsqueeze(-1), lat_bld, torch.zeros_like(lat_bld))
    torch.manual_seed(777)
    mask = (torch.rand((b_sz, l_tok), device=device) < 0.5) & non_pad
    inp = torch.where(mask.unsqueeze(-1), mardm.mask_latent.repeat(b_sz, l_tok, 1), lat_bld)
    with torch.no_grad():
        cond_vec = mardm.encode_text(caps)

    z_cond = mardm.forward(inp, cond_vec, ~non_pad, False)
    diff = mardm.DiffMLPs.train_diffusion
    t0_v = torch.zeros(b_sz * l_tok, dtype=torch.long, device=device)
    x_t = diff.q_sample(lat_bld.reshape(b_sz * l_tok, d_ch), t0_v)
    pred_x0 = mardm.DiffMLPs.net(x_t, t0_v, c=z_cond.reshape(b_sz * l_tok, -1)).reshape(b_sz, l_tok, d_ch)
    z_coh = torch.where(mask.unsqueeze(-1), pred_x0, lat_bld)
    z_coh = torch.where(non_pad.unsqueeze(-1), z_coh, torch.zeros_like(z_coh))
    phys_ep = ae.decode(z_coh[:8].permute(0, 2, 1)) * std_d + mean_d
    joints_ep = recover_from_ric_torch(phys_ep)

    scale = (float(b_sz) / 8.0) / (float(b_sz) * 10240.0)
    params = [p for p in mardm.parameters() if p.requires_grad]

    grad_results = {}
    for gmode in ['pooled', 'inverse_duration', 'power_law']:
        bin_losses = {bn: joints_ep.new_zeros(()) for bn in bins}
        for li in range(8):
            geom = sups[li]['geom'].to(device=device, dtype=joints_ep.dtype)
            j_seq = joints_ep[li]
            for side, ai, ti, key in [(0, LEFT_ANKLE, LEFT_TOE, 'episodes_left'), (1, RIGHT_ANKLE, RIGHT_TOE, 'episodes_right')]:
                pts = support_point_positions_torch(j_seq[None, :, ai], j_seq[None, :, ti], geom[side : side + 1]).squeeze(0)
                for lm_idx, a, e in sups[li][key]:
                    n = e - a
                    if n <= 1:
                        continue
                    bn = dur_bin(n)
                    if gmode == 'pooled':
                        s2 = s2_pooled
                    elif gmode == 'inverse_duration':
                        s2 = c_inv / float(n - 1)
                    else:
                        s2 = math.exp(pl_alpha + pl_beta * math.log(float(n - 1)))
                    bin_losses[bn] = bin_losses[bn] + scale * rw_nll_torch(pts[a:e, lm_idx][:, [0, 2]], s2)
        total_l = bin_losses['short_lt_0.5s'] + bin_losses['medium_0.5_to_1.5s'] + bin_losses['long_ge_1.5s']
        grad_results[gmode] = {}
        for lbl, lv in [('full', total_l), *bin_losses.items()]:
            gs_p = torch.autograd.grad(lv, params, retain_graph=True, allow_unused=True)
            gs_r = torch.autograd.grad(lv, phys_ep, retain_graph=True, allow_unused=True)[0][..., :4]
            grad_results[gmode][lbl] = {
                'generator_grad_norm': float(torch.sqrt(sum(g.detach().float().square().sum() for g in gs_p if g is not None))),
                'root_0_4_grad_norm': float(gs_r.detach().float().norm()),
            }

    out = {
        'unique_source_motions_total': len(all_src_ids),
        'fit_episodes': len(fit_eps),
        'eval_episodes': len(eval_eps),
        'eval_total_dof': total_dof,
        'fitted_models': {
            'pooled_sigma_vel_sq': s2_pooled,
            'inverse_duration_c': c_inv,
            'power_law': {'alpha': pl_alpha, 'beta': pl_beta},
        },
        'heldout_nll': {
            'pooled_nats': nll_pooled,
            'inverse_duration_nats': nll_inv,
            'power_law_nats': nll_pl,
            'nats_per_dof': {
                'pooled': nll_pooled / total_dof,
                'inverse_duration': nll_inv / total_dof,
                'power_law': nll_pl / total_dof,
            },
        },
        'heldout_by_duration_corrected_rms': bin_eval,
        'shared_graph_gradients_101k': grad_results,
        'runtime_s': time.time() - t0,
    }
    (OUT_DIR / 'phase9_preflight.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
