#!/usr/bin/env python3
"""Phase 4: Controlled physical optimization diagnostic from identical 96k state copies."""
import copy
import importlib.util
import json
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
from models.MARDM import MARDM_models, cosine_schedule, get_mask_subset_prob, lengths_to_mask
from models.endpoint_reconstruction import (
    EndpointPhysicalObjective,
    LEFT_ANKLE,
    LEFT_TOE,
    RIGHT_ANKLE,
    RIGHT_TOE,
    anchor_residual,
    infer_coherent_b6_supervision,
    recover_from_ric_torch,
    support_point_positions_torch,
    velocity_residual,
)
from utils.datasets import Text2MotionDataset

CKPT_96K = Path('/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/update096000.tar')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/optimization_preflight'
CAL_JSON = OUT_DIR / 'calibrated_variances.json'


def flat_grad(model) -> torch.Tensor:
    gs = [p.grad.detach().float().reshape(-1) for p in model.parameters() if p.grad is not None]
    return torch.cat(gs) if gs else torch.zeros(1)


def param_norm(model) -> float:
    return float(torch.sqrt(sum(p.detach().float().square().sum() for p in model.parameters() if p.requires_grad)))


@torch.no_grad()
def eval_endpoint_physical(model, ae, objective, latents, captions, m_lens, sup_list, mean_t, std_t, mask_ratio: float):
    """Evaluate endpoint (t=0) reconstruction on a fixed diagnostic subset under controlled masking ratio."""
    model.eval()
    lat_bld = latents.permute(0, 2, 1)
    b, l, d = lat_bld.shape
    device = lat_bld.device
    non_pad = lengths_to_mask(m_lens, l)
    lat_bld = torch.where(non_pad.unsqueeze(-1), lat_bld, torch.zeros_like(lat_bld))

    num_masked = (m_lens.float() * mask_ratio).round().clamp(min=1)
    gen = torch.Generator(device=device).manual_seed(12345)
    perm = torch.rand((b, l), generator=gen, device=device).argsort(dim=-1)
    mask = (perm < num_masked.unsqueeze(-1)) & non_pad
    inp = torch.where(mask.unsqueeze(-1), model.mask_latent.repeat(b, l, 1), lat_bld)

    cond_vec = model.encode_text(captions)
    z_cond = model.forward(inp, cond_vec, ~non_pad, False)
    diff = model.DiffMLPs.train_diffusion
    t0_tok = torch.zeros((b * l,), dtype=torch.long, device=device)
    x_t = diff.q_sample(lat_bld.reshape(b * l, d), t0_tok, noise=torch.zeros(b * l, d, device=device))
    pred_x0 = model.DiffMLPs.net(x_t, t0_tok, c=z_cond.reshape(b * l, -1)).reshape(b, l, d)

    z_coh = torch.where(mask.unsqueeze(-1), pred_x0, lat_bld)
    z_coh = torch.where(non_pad.unsqueeze(-1), z_coh, torch.zeros_like(z_coh))
    motion_pred = ae.decode(z_coh.permute(0, 2, 1))
    motion_gt = ae.decode(lat_bld.permute(0, 2, 1))

    j_pred = recover_from_ric_torch(motion_pred * std_t + mean_t)
    j_gt = recover_from_ric_torch(motion_gt * std_t + mean_t)

    contact_speeds, vel_res_list, anc_res_list = [], [], []
    root_speeds_pred, root_speeds_gt = [], []
    swing_speeds_pred, swing_speeds_gt = [], []
    joint_rmses = []

    for i in range(b):
        L_m = int(m_lens[i].item()) * 4
        jp = j_pred[i, :L_m]
        jg = j_gt[i, :L_m]
        joint_rmses.append(float(torch.sqrt(torch.mean((jp - jg).pow(2))) * 100.0))  # cm

        rs_p = torch.linalg.norm(jp[1:, 0, [0, 2]] - jp[:-1, 0, [0, 2]], dim=-1).mean() * 20.0 * 100.0
        rs_g = torch.linalg.norm(jg[1:, 0, [0, 2]] - jg[:-1, 0, [0, 2]], dim=-1).mean() * 20.0 * 100.0
        root_speeds_pred.append(float(rs_p))
        root_speeds_gt.append(float(rs_g))

        sup = sup_list[i]
        geom = sup['geom'].to(device=device, dtype=jp.dtype)
        contact_mask_lr = [torch.zeros(L_m, dtype=torch.bool, device=device), torch.zeros(L_m, dtype=torch.bool, device=device)]
        for side, ai, ti, key in [(0, LEFT_ANKLE, LEFT_TOE, 'episodes_left'), (1, RIGHT_ANKLE, RIGHT_TOE, 'episodes_right')]:
            pts = support_point_positions_torch(jp[None, :, ai], jp[None, :, ti], geom[side : side + 1]).squeeze(0)
            for lm_idx, a, e in sup[key]:
                if e - a <= 1 or e > L_m:
                    continue
                contact_mask_lr[side][a:e] = True
                ph = pts[a:e, lm_idx][:, [0, 2]]
                sp = torch.linalg.norm(ph[1:] - ph[:-1], dim=-1).mean() * 20.0 * 100.0
                contact_speeds.append(float(sp))
                vel_res_list.append(float(velocity_residual(ph)))
                anc_res_list.append(float(anchor_residual(ph)))
            # Swing foot (non-contact) ankle speed
            sw = ~contact_mask_lr[side]
            if sw[:-1].any():
                sp_p = torch.linalg.norm(jp[1:, ai, [0, 2]] - jp[:-1, ai, [0, 2]], dim=-1)[sw[:-1]].mean() * 20.0 * 100.0
                sp_g = torch.linalg.norm(jg[1:, ai, [0, 2]] - jg[:-1, ai, [0, 2]], dim=-1)[sw[:-1]].mean() * 20.0 * 100.0
                swing_speeds_pred.append(float(sp_p))
                swing_speeds_gt.append(float(sp_g))

    return {
        'joint_rmse_cm': float(np.mean(joint_rmses)),
        'contact_speed_cm_s': float(np.mean(contact_speeds)) if contact_speeds else None,
        'vel_res_mean': float(np.mean(vel_res_list)) if vel_res_list else None,
        'anc_res_mean': float(np.mean(anc_res_list)) if anc_res_list else None,
        'root_speed_cm_s': float(np.mean(root_speeds_pred)),
        'root_speed_gt_cm_s': float(np.mean(root_speeds_gt)),
        'swing_speed_cm_s': float(np.mean(swing_speeds_pred)) if swing_speeds_pred else None,
        'swing_speed_gt_cm_s': float(np.mean(swing_speeds_gt)) if swing_speeds_gt else None,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:2')
    torch.cuda.set_device(2)

    cal = json.loads(CAL_JSON.read_text())
    sig_vel_sq = float(cal['sigma_vel_sq'])
    sig_anc_sq = float(cal['sigma_anc_sq'])

    data_root = Path('/disk4/jaehoon/HumanML3D')
    mean, std = np.load(data_root / 'Mean.npy'), np.load(data_root / 'Std.npy')
    mean_t = torch.from_numpy(mean).to(device=device, dtype=torch.float32)
    std_t = torch.from_numpy(std).to(device=device, dtype=torch.float32)

    train_ds = Text2MotionDataset(
        mean, std, str(data_root / 'train.txt'), 't2m',
        str(data_root / 'new_joint_vecs'), str(data_root / 'texts'), 4, 196, 20, evaluation=False,
    )

    ae = AE_models['AE_Model'](input_width=67)
    ae_ckpt = torch.load(AE_PATH, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ckpt['ae'])
    ae.eval().to(device)
    for p in ae.parameters():
        p.requires_grad_(False)

    spec = importlib.util.spec_from_file_location(
        'ui_diag', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
    )
    ui = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ui
    spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_diag', arm='unrestricted')

    # Fixed update batch (32) and separate fixed diagnostic eval subset (32) from train.txt
    random.seed(3407); np.random.seed(3407); torch.manual_seed(3407)
    upd_ids = list(range(0, 320, 10))
    eval_ids = list(range(500, 820, 10))

    def load_batch(ids, seed_base):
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
            sups.append(infer_coherent_b6_supervision(b6, ui, j_np[idx_i, :lens[idx_i]], ui_cfg, seed=seed_base + idx_i))
        return caps, lat_t, len_t // 4, sups

    upd_caps, upd_lat, upd_mlens, upd_sups = load_batch(upd_ids, 10000)
    ev_caps, ev_lat, ev_mlens, ev_sups = load_batch(eval_ids, 20000)

    ck = torch.load(CKPT_96K, map_location='cpu', weights_only=False)
    base_model = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)
    base_model.load_state_dict(ck['mardm'], strict=False)
    base_pnorm = param_norm(base_model)

    # 1. Single-step gradient comparison from identical 96k state & matched t_seq, noise
    b = upd_lat.shape[0]
    t_seq_matched = torch.zeros(b, dtype=torch.long, device=device)
    t_seq_matched[8:] = torch.randint(1, 50, (b - 8,), device=device)
    t_probs_matched = torch.full((50,), (b - 8) / (b * 49.0), device=device)
    t_probs_matched[0] = 8.0 / float(b)
    noise_matched = torch.randn(b, upd_lat.shape[2], upd_lat.shape[1], device=device)

    grads = {}
    grad_norms = {}
    for mode in ['A', 'B', 'C', 'D']:
        m = copy.deepcopy(base_model).train()
        obj = EndpointPhysicalObjective(
            m, ae=ae, train_mean=mean_t, train_std=std_t, mode=mode,
            sigma_vel_sq=sig_vel_sq, sigma_anc_sq=sig_anc_sq, endpoint_subset_size=8,
        ).to(device)
        m.zero_grad(set_to_none=True)
        torch.manual_seed(777)
        loss, info = obj(upd_lat, upd_caps, upd_mlens, supervision=upd_sups, t_seq=t_seq_matched, noise_seq=noise_matched, timestep_probs=t_probs_matched)
        loss.backward()
        g = flat_grad(m).cpu()
        grads[mode] = g
        grad_norms[mode] = float(g.norm())
        print(f"Grad mode {mode}: loss={float(loss):.4f} grad_norm={grad_norms[mode]:.4f}")

    cos_BC = float(torch.nn.functional.cosine_similarity(grads['B'], grads['C'], dim=0))
    cos_BD = float(torch.nn.functional.cosine_similarity(grads['B'], grads['D'], dim=0))
    phys_C_norm = float((grads['C'] - grads['B']).norm())
    phys_D_norm = float((grads['D'] - grads['B']).norm())

    # 2. Virtual 10-step AdamW updates from restored 96k optimizer + separate eval subset
    baseline_eval = {
        str(r): eval_endpoint_physical(base_model, ae, None, ev_lat, ev_caps, ev_mlens, ev_sups, mean_t, std_t, r)
        for r in [0.25, 0.50, 0.75]
    }

    virtual_results = {}
    for mode in ['A', 'B', 'C', 'D']:
        m = copy.deepcopy(base_model).train()
        opt = torch.optim.AdamW(m.parameters(), lr=2e-4, betas=(0.9, 0.99), weight_decay=1e-5)
        opt.load_state_dict(ck['opt_mardm'])
        # Move optimizer state tensors to device
        for st in opt.state.values():
            for k_s, v_s in st.items():
                if torch.is_tensor(v_s):
                    st[k_s] = v_s.to(device)
        obj = EndpointPhysicalObjective(
            m, ae=ae, train_mean=mean_t, train_std=std_t, mode=mode,
            sigma_vel_sq=sig_vel_sq, sigma_anc_sq=sig_anc_sq, endpoint_subset_size=8,
        ).to(device)
        before_w = torch.cat([p.detach().float().reshape(-1) for p in m.parameters() if p.requires_grad])
        for step_u in range(10):
            opt.zero_grad(set_to_none=True)
            torch.manual_seed(800 + step_u)
            loss_u, _ = obj(upd_lat, upd_caps, upd_mlens, supervision=upd_sups)
            loss_u.backward()
            opt.step()
        after_w = torch.cat([p.detach().float().reshape(-1) for p in m.parameters() if p.requires_grad])
        delta_w_norm = float((after_w - before_w).norm())
        ev_res = eval_endpoint_physical(m, ae, obj, ev_lat, ev_caps, ev_mlens, ev_sups, mean_t, std_t, 0.50)
        virtual_results[mode] = {
            'param_delta_norm_10steps': delta_w_norm,
            'relative_param_delta': delta_w_norm / base_pnorm,
            'eval_mask50': ev_res,
        }
        print(f"Virtual 10-step {mode}: dW/W={delta_w_norm/base_pnorm:.3e} eval50={ev_res}")

    out = {
        'calibrated_variances': {'sigma_vel_sq': sig_vel_sq, 'sigma_anc_sq': sig_anc_sq},
        'grad_norms': grad_norms,
        'phys_grad_only_norm': {'C_minus_B': phys_C_norm, 'D_minus_B': phys_D_norm},
        'grad_ratios': {'phys_C_over_B': phys_C_norm / grad_norms['B'], 'phys_D_over_B': phys_D_norm / grad_norms['B']},
        'cosine_similarity': {'B_vs_C': cos_BC, 'B_vs_D': cos_BD},
        'baseline_eval_by_mask_ratio': baseline_eval,
        'virtual_10step_results': virtual_results,
        'runtime_s': time.time() - t0,
    }
    (OUT_DIR / 'optimization_diagnostic.json').write_text(json.dumps(out, indent=2) + '\n')
    print('Saved optimization_diagnostic.json')


if __name__ == '__main__':
    main()
