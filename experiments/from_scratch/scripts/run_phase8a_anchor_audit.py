#!/usr/bin/env python3
"""Phase 8A: Stage-by-stage gradient decomposition, episode-duration breakdown, and analytical drift verification."""
import copy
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
    compute_ddpm_vlb_terms,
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
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase8a_audit'


def verify_analytical_constant_drift():
    """Verify exact analytical gradient norms vs autograd for constant drift v on episode length n."""
    results = []
    v = torch.tensor([0.01, 0.0], dtype=torch.float64)  # 1 cm/frame = 20 cm/s
    v_norm = float(torch.linalg.norm(v))
    for n in [10, 40, 100, 196]:
        # 1. Direct world-space positions p_t = v * t
        t = torch.arange(n, dtype=torch.float64)[:, None]
        p = (t * v[None, :]).detach().clone().requires_grad_(True)
        r_vel = velocity_residual(p)
        r_vel.backward()
        g_vel_p = float(p.grad.norm())
        p.grad.zero_()
        r_anc = anchor_residual(p)
        r_anc.backward()
        g_anc_p = float(p.grad.norm())

        pred_vel_p = 2.0 * math.sqrt(2.0) * v_norm
        pred_anc_p = 2.0 * v_norm * math.sqrt(n * (n**2 - 1) / 12.0)

        # 2. Through cumulative root integration (zero yaw, root xz vel u_s = v -> p_t = sum_{s<t} u_s)
        u = v[None, :].repeat(n - 1, 1).detach().clone().requires_grad_(True)
        root_xz = torch.cat([torch.zeros(1, 2, dtype=torch.float64), torch.cumsum(u, dim=0)], dim=0)
        r_vel_u = velocity_residual(root_xz)
        r_vel_u.backward()
        g_vel_u = float(u.grad.norm())
        u.grad.zero_()
        r_anc_u = anchor_residual(root_xz)
        r_anc_u.backward()
        g_anc_u = float(u.grad.norm())

        pred_vel_u = 2.0 * math.sqrt(n - 1) * v_norm
        pred_anc_u = v_norm * math.sqrt(n * (n**4 - 1) / 30.0)

        assert abs(g_vel_p - pred_vel_p) < 1e-10
        assert abs(g_anc_p - pred_anc_p) < 1e-8
        assert abs(g_vel_u - pred_vel_u) < 1e-10
        assert abs(g_anc_u - pred_anc_u) < 1e-6

        results.append({
            'n_frames': n,
            'autograd_vel_p': g_vel_p, 'analytical_vel_p': pred_vel_p,
            'autograd_anc_p': g_anc_p, 'analytical_anc_p': pred_anc_p,
            'autograd_vel_u': g_vel_u, 'analytical_vel_u': pred_vel_u,
            'autograd_anc_u': g_anc_u, 'analytical_anc_u': pred_anc_u,
            'ratio_anc_over_vel_u': g_anc_u / g_vel_u,
        })
    return results


def stage_decomposition(mardm, ae, latents, captions, m_lens, sups, mean_t, std_t, sig_vel_sq, sig_anc_sq, device):
    """Decompose physical-only gradients (with corrected K_ep=8/B=32 weight w_ep/B/norm_scale) at 5 stages."""
    b, d, l = latents.shape[0], latents.shape[1], latents.shape[2]
    lat_bld = latents.permute(0, 2, 1)
    non_pad = lengths_to_mask(m_lens, l)
    lat_bld = torch.where(non_pad.unsqueeze(-1), lat_bld, torch.zeros_like(lat_bld))

    torch.manual_seed(777)
    mask = (torch.rand((b, l), device=device) < 0.5) & non_pad
    with torch.no_grad():
        cond_vec = mardm.encode_text(captions)

    ep_indices = torch.arange(8, device=device)
    scale = (float(b) / 8.0) / (float(b) * 10240.0)

    out = {}
    for mode_name, sig2, res_fn in [('velocity', sig_vel_sq, velocity_residual), ('anchor', sig_anc_sq, anchor_residual)]:
        mardm.zero_grad(set_to_none=True)
        inp = torch.where(mask.unsqueeze(-1), mardm.mask_latent.repeat(b, l, 1), lat_bld)
        z_cond = mardm.forward(inp, cond_vec, ~non_pad, False)
        diff = mardm.DiffMLPs.train_diffusion
        t0 = torch.zeros(b * l, dtype=torch.long, device=device)
        x_t = diff.q_sample(lat_bld.reshape(b * l, d), t0)
        pred_x0 = mardm.DiffMLPs.net(x_t, t0, c=z_cond.reshape(b * l, -1)).reshape(b, l, d)

        z_coh = torch.where(mask.unsqueeze(-1), pred_x0, lat_bld)
        z_coh = torch.where(non_pad.unsqueeze(-1), z_coh, torch.zeros_like(z_coh))
        z_ep = z_coh[ep_indices].permute(0, 2, 1)
        z_ep.retain_grad()
        motion_ep = ae.decode(z_ep)
        phys_ep = motion_ep * std_t + mean_t
        phys_ep.retain_grad()
        joints_ep = recover_from_ric_torch(phys_ep)

        pts_list = []
        loss_phys = joints_ep.new_zeros(())
        for li in range(8):
            geom = sups[li]['geom'].to(device=device, dtype=joints_ep.dtype)
            j_seq = joints_ep[li]
            for side, ai, ti, key in [(0, LEFT_ANKLE, LEFT_TOE, 'episodes_left'), (1, RIGHT_ANKLE, RIGHT_TOE, 'episodes_right')]:
                pts = support_point_positions_torch(j_seq[None, :, ai], j_seq[None, :, ti], geom[side : side + 1]).squeeze(0)
                pts.retain_grad()
                pts_list.append(pts)
                for lm_idx, a, e in sups[li][key]:
                    if e - a <= 1:
                        continue
                    ph = pts[a:e, lm_idx][:, [0, 2]]
                    loss_phys = loss_phys + scale * gaussian_episode_nll(res_fn(ph), e - a, sig2)

        loss_phys.backward()
        pts_norm = float(torch.sqrt(sum(p.grad.detach().float().square().sum() for p in pts_list if p.grad is not None)))
        root_norm = float(phys_ep.grad[..., :4].detach().float().norm())
        local_norm = float(phys_ep.grad[..., 4:67].detach().float().norm())
        latent_norm = float(z_ep.grad.detach().float().norm())
        param_norm = float(torch.sqrt(sum(p.grad.detach().float().square().sum() for p in mardm.parameters() if p.grad is not None)))
        out[mode_name] = {
            'support_positions_grad_norm': pts_norm,
            'root_channels_0_4_grad_norm': root_norm,
            'local_joints_4_67_grad_norm': local_norm,
            'latent_z_ep_grad_norm': latent_norm,
            'generator_params_grad_norm': param_norm,
        }

    # Duration-stratified parameter gradient norms
    dur_bins = {'short_lt_0.5s': (2, 10), 'medium_0.5_to_1.5s': (10, 30), 'long_ge_1.5s': (30, 1000)}
    dur_out = {}
    for dname, (lo, hi) in dur_bins.items():
        dur_out[dname] = {}
        for mode_name, sig2, res_fn in [('velocity', sig_vel_sq, velocity_residual), ('anchor', sig_anc_sq, anchor_residual)]:
            mardm.zero_grad(set_to_none=True)
            inp = torch.where(mask.unsqueeze(-1), mardm.mask_latent.repeat(b, l, 1), lat_bld)
            z_cond = mardm.forward(inp, cond_vec, ~non_pad, False)
            diff = mardm.DiffMLPs.train_diffusion
            t0 = torch.zeros(b * l, dtype=torch.long, device=device)
            x_t = diff.q_sample(lat_bld.reshape(b * l, d), t0)
            pred_x0 = mardm.DiffMLPs.net(x_t, t0, c=z_cond.reshape(b * l, -1)).reshape(b, l, d)
            z_coh = torch.where(mask.unsqueeze(-1), pred_x0, lat_bld)
            z_coh = torch.where(non_pad.unsqueeze(-1), z_coh, torch.zeros_like(z_coh))
            joints_ep = recover_from_ric_torch(ae.decode(z_coh[ep_indices].permute(0, 2, 1)) * std_t + mean_t)
            loss_bin = joints_ep.new_zeros(())
            n_eps = 0
            for li in range(8):
                geom = sups[li]['geom'].to(device=device, dtype=joints_ep.dtype)
                j_seq = joints_ep[li]
                for side, ai, ti, key in [(0, LEFT_ANKLE, LEFT_TOE, 'episodes_left'), (1, RIGHT_ANKLE, RIGHT_TOE, 'episodes_right')]:
                    pts = support_point_positions_torch(j_seq[None, :, ai], j_seq[None, :, ti], geom[side : side + 1]).squeeze(0)
                    for lm_idx, a, e in sups[li][key]:
                        if lo <= (e - a) < hi:
                            n_eps += 1
                            loss_bin = loss_bin + scale * gaussian_episode_nll(res_fn(pts[a:e, lm_idx][:, [0, 2]]), e - a, sig2)
            if n_eps > 0:
                loss_bin.backward()
                gn = float(torch.sqrt(sum(p.grad.detach().float().square().sum() for p in mardm.parameters() if p.grad is not None)))
            else:
                gn = 0.0
            dur_out[dname][mode_name] = {'n_episodes': n_eps, 'generator_grad_norm': gn}
    out['by_duration'] = dur_out
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    analytical = verify_analytical_constant_drift()
    print('Analytical constant-drift verification passed:', analytical[-1])

    device = torch.device('cuda:2')
    torch.cuda.set_device(2)
    cal = json.loads(CAL_JSON.read_text())
    sig_vel_sq, sig_anc_sq = float(cal['sigma_vel_sq']), float(cal['sigma_anc_sq'])

    data_root = Path('/disk4/jaehoon/HumanML3D')
    mean, std = np.load(data_root / 'Mean.npy'), np.load(data_root / 'Std.npy')
    mean_t = torch.from_numpy(mean).to(device=device, dtype=torch.float32)
    std_t = torch.from_numpy(std).to(device=device, dtype=torch.float32)

    train_ds = Text2MotionDataset(
        mean, std, str(data_root / 'train.txt'), 't2m',
        str(data_root / 'new_joint_vecs'), str(data_root / 'texts'), 4, 196, 20, evaluation=False,
    )
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)
    for p in ae.parameters():
        p.requires_grad_(False)

    spec = importlib.util.spec_from_file_location('ui_8a', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_8a', arm='unrestricted')

    random.seed(3407); np.random.seed(3407); torch.manual_seed(3407)
    ids = list(range(0, 320, 10))
    caps, mots, lens, sups = [], [], [], []
    for idx_i, ds_i in enumerate(ids):
        c, m, L = train_ds[ds_i]
        caps.append(c); mots.append(torch.from_numpy(m)); lens.append(int(L))
    mot_t = torch.stack(mots).to(device=device, dtype=torch.float32)
    len_t = torch.tensor(lens, device=device, dtype=torch.long)
    with torch.no_grad():
        lat_t = ae.encode(mot_t)
        j_np = recover_from_ric_torch(mot_t * std_t + mean_t).cpu().numpy()
    for idx_i in range(len(ids)):
        sups.append(infer_coherent_b6_supervision(b6, ui, j_np[idx_i, :lens[idx_i]], ui_cfg, seed=10000 + idx_i))

    ck = torch.load(CKPT_96K, map_location='cpu', weights_only=False)
    mardm = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)
    mardm.load_state_dict(ck['mardm'], strict=False)
    mardm.train()

    decomp = stage_decomposition(mardm, ae, lat_t, caps, len_t // 4, sups, mean_t, std_t, sig_vel_sq, sig_anc_sq, device)
    print('Stage decomposition:', json.dumps(decomp, indent=2))
    (OUT_DIR / 'phase8a_audit_results.json').write_text(json.dumps({
        'analytical_constant_drift': analytical,
        'stage_decomposition': decomp,
        'runtime_s': time.time() - t0,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
