#!/usr/bin/env python3
"""Phase 8C: Duration-conditioned velocity likelihood, source-motion separation, and gradient comparison."""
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

CKPT_96K = Path('/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/update096000.tar')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase8c_duration_velocity'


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
        base_id = train_ds.name_list[ds_idx].lstrip('M')
        for side, ai, ti, key in [(0, LEFT_ANKLE, LEFT_TOE, 'episodes_left'), (1, RIGHT_ANKLE, RIGHT_TOE, 'episodes_right')]:
            pts = support_point_positions_torch(j_t[None, :, ai], j_t[None, :, ti], sup['geom'][side : side + 1]).squeeze(0)
            for lm_idx, a, e in sup[key]:
                if e - a <= 1:
                    continue
                ph = pts[a:e, lm_idx][:, [0, 2]].numpy().astype(np.float64)
                r_d = float(np.sum(np.diff(ph, axis=0) ** 2))
                net_d = float(np.linalg.norm(ph[-1] - ph[0]))
                episodes.append({
                    'src_id': base_id,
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

    # Strict source-motion-ID disjoint split (accounting for 'M' mirrored pairs)
    all_base_ids = sorted({n.lstrip('M') for n in train_ds.name_list})
    rng = np.random.default_rng(3407)
    perm_ids = rng.permutation(len(all_base_ids))
    fit_base = {all_base_ids[i] for i in perm_ids[:1024]}
    eval_base = {all_base_ids[i] for i in perm_ids[1024 : 1024 + 512]}
    assert len(fit_base & eval_base) == 0

    fit_idx = [i for i, n in enumerate(train_ds.name_list) if n.lstrip('M') in fit_base][:1024]
    eval_idx = [i for i, n in enumerate(train_ds.name_list) if n.lstrip('M') in eval_base][:512]
    assert len({train_ds.name_list[i].lstrip('M') for i in fit_idx} & {train_ds.name_list[i].lstrip('M') for i in eval_idx}) == 0

    spec = importlib.util.spec_from_file_location('ui_8c', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    cfg = ui.Config(name='b6_8c', arm='unrestricted')

    fit_eps = extract_episodes(train_ds, fit_idx, b6, ui, cfg, mean_t, std_t, seed_base=10000)
    eval_eps = extract_episodes(train_ds, eval_idx, b6, ui, cfg, mean_t, std_t, seed_base=50000)

    # 1. Fit Pooled, 3-Bin Duration, Continuous Power-Law, and Duration x Region
    s2_pooled = calibrate_sigma2([e['r_delta'] for e in fit_eps], [e['n'] for e in fit_eps])
    bins = ['short_lt_0.5s', 'medium_0.5_to_1.5s', 'long_ge_1.5s']
    s2_bin = {
        b: calibrate_sigma2([e['r_delta'] for e in fit_eps if e['bin'] == b], [e['n'] for e in fit_eps if e['bin'] == b])
        for b in bins
    }
    s2_bin_lm = {}
    for b in bins:
        for lm in (1, 2):
            sub = [e for e in fit_eps if e['bin'] == b and e['lm'] == lm]
            s2_bin_lm[f'{b}_lm{lm}'] = calibrate_sigma2([e['r_delta'] for e in sub], [e['n'] for e in sub])

    # Continuous power-law MLE: log sigma^2(n) = alpha + beta * log(n - 1)
    log_n1 = np.array([math.log(e['n'] - 1) for e in fit_eps])
    emp_s2 = np.array([e['r_delta'] / (2.0 * (e['n'] - 1)) for e in fit_eps])
    # Refine alpha, beta by grid/coordinate search on exact weighted Gaussian NLL
    best_pl = None
    for beta in np.linspace(-1.5, 0.0, 61):
        w = np.exp(-beta * log_n1)
        alpha = math.log(float(np.sum(w * [e['r_delta'] for e in fit_eps]) / (2.0 * sum(e['n'] - 1 for e in fit_eps))))
        nll = sum(rw_nll_np(e['r_delta'], e['n'], math.exp(alpha + beta * math.log(e['n'] - 1))) for e in fit_eps)
        if best_pl is None or nll < best_pl[0]:
            best_pl = (nll, float(alpha), float(beta))
    _, pl_alpha, pl_beta = best_pl

    # 2. Evaluate on disjoint 512 source-motion held-out set
    total_dof = 2 * sum(e['n'] - 1 for e in eval_eps)
    nll_pooled = sum(rw_nll_np(e['r_delta'], e['n'], s2_pooled) for e in eval_eps)
    nll_bin = sum(rw_nll_np(e['r_delta'], e['n'], s2_bin[e['bin']]) for e in eval_eps)
    nll_bin_lm = sum(rw_nll_np(e['r_delta'], e['n'], s2_bin_lm[f"{e['bin']}_lm{e['lm']}"]) for e in eval_eps)
    nll_pl = sum(rw_nll_np(e['r_delta'], e['n'], math.exp(pl_alpha + pl_beta * math.log(e['n'] - 1))) for e in eval_eps)

    # Predicted vs observed displacement & variance by duration bin on held-out
    bin_eval = {}
    for b in bins:
        sub = [e for e in eval_eps if e['bin'] == b]
        obs_rms_disp = math.sqrt(float(np.mean([e['net_disp_m'] ** 2 for e in sub]))) * 100.0
        pred_rms_pooled = float(np.mean([math.sqrt(2.0 * (e['n'] - 1) * s2_pooled) for e in sub])) * 100.0
        pred_rms_bin = float(np.mean([math.sqrt(2.0 * (e['n'] - 1) * s2_bin[b]) for e in sub])) * 100.0
        emp_bin_s2 = calibrate_sigma2([e['r_delta'] for e in sub], [e['n'] for e in sub])
        bin_eval[b] = {
            'n_episodes': len(sub),
            'emp_sigma_vel_sq': emp_bin_s2,
            'obs_rms_net_disp_cm': obs_rms_disp,
            'pred_rms_net_disp_pooled_cm': pred_rms_pooled,
            'pred_rms_net_disp_dur_bin_cm': pred_rms_bin,
        }

    # 3. Independence check: 1 random episode per unique source motion in fit_eps
    rng_ind = np.random.default_rng(123)
    by_src = {}
    for e in fit_eps:
        by_src.setdefault(e['src_id'], []).append(e)
    one_per_src = [rng_ind.choice(v) for v in by_src.values()]
    one_per_src_s2 = {
        b: calibrate_sigma2([e['r_delta'] for e in one_per_src if e['bin'] == b], [e['n'] for e in one_per_src if e['bin'] == b])
        for b in bins
    }

    # 4. Shared-graph gradient comparison: Pooled vs Duration-Conditioned (3-bin)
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
    mardm.eval()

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
    for gmode in ['pooled', 'duration_3bin']:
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
                    s2 = s2_pooled if gmode == 'pooled' else s2_bin[bn]
                    bin_losses[bn] = bin_losses[bn] + scale * rw_nll_torch(pts[a:e, lm_idx][:, [0, 2]], s2)
        total_l = bin_losses['short_lt_0.5s'] + bin_losses['medium_0.5_to_1.5s'] + bin_losses['long_ge_1.5s']
        grad_results[gmode] = {}
        for lbl, lv in [('full', total_l), *bin_losses.items()]:
            gs_p = torch.autograd.grad(lv, params, retain_graph=True, allow_unused=True)
            gs_r = torch.autograd.grad(lv, phys_ep, retain_graph=True, allow_unused=True)[0][..., :4]
            gn_p = float(torch.sqrt(sum(g.detach().float().square().sum() for g in gs_p if g is not None)))
            gn_r = float(gs_r.detach().float().norm())
            grad_results[gmode][lbl] = {'generator_grad_norm': gn_p, 'root_0_4_grad_norm': gn_r}

    out = {
        'fit_episodes': len(fit_eps),
        'eval_episodes': len(eval_eps),
        'eval_total_dof': total_dof,
        'fitted_variances': {
            'pooled_sigma_vel_sq': s2_pooled,
            'duration_3bin': s2_bin,
            'duration_3bin_by_region': s2_bin_lm,
            'power_law': {'alpha': pl_alpha, 'beta': pl_beta},
        },
        'heldout_nll': {
            'pooled_nats': nll_pooled,
            'duration_3bin_nats': nll_bin,
            'duration_3bin_region_nats': nll_bin_lm,
            'power_law_nats': nll_pl,
            'nats_per_dof': {
                'pooled': nll_pooled / total_dof,
                'duration_3bin': nll_bin / total_dof,
                'duration_3bin_region': nll_bin_lm / total_dof,
                'power_law': nll_pl / total_dof,
            },
        },
        'heldout_by_duration': bin_eval,
        'one_episode_per_source_motion_s2': one_per_src_s2,
        'shared_graph_gradients': grad_results,
        'runtime_s': time.time() - t0,
    }
    (OUT_DIR / 'phase8c_results.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
