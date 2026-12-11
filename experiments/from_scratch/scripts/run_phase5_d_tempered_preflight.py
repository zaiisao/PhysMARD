#!/usr/bin/env python3
"""Phase 5: Anchor gradient outlier inspection, lambda_anchor estimation, and D-tempered 10-step preflight."""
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
from models.MARDM import MARDM_models
from models.endpoint_reconstruction import (
    EndpointPhysicalObjective,
    infer_coherent_b6_supervision,
    recover_from_ric_torch,
)
from experiments.from_scratch.scripts.run_optimization_diagnostic import (
    eval_endpoint_physical,
    flat_grad,
    param_norm,
)
from utils.datasets import Text2MotionDataset

CKPT_96K = Path('/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/update096000.tar')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase5_pilot'
CAL_JSON = ROOT / 'experiments/from_scratch/diagnostics/optimization_preflight/calibrated_variances.json'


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
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)
    for p in ae.parameters():
        p.requires_grad_(False)

    spec = importlib.util.spec_from_file_location(
        'ui_p5', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
    )
    ui = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ui
    spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_p5', arm='unrestricted')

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

    ck = torch.load(CKPT_96K, map_location='cpu', weights_only=False)
    base_model = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)
    base_model.load_state_dict(ck['mardm'], strict=False)
    base_pnorm = param_norm(base_model)

    # 1. Estimate lambda_anchor across 4 matched batches of 32
    ratios = []
    batch_stats = []
    random.seed(3407); np.random.seed(3407); torch.manual_seed(3407)
    for b_idx in range(4):
        ids = list(range(b_idx * 320, b_idx * 320 + 320, 10))
        caps, lat_t, mlens, sups = load_batch(ids, 10000 + b_idx * 100)
        b = lat_t.shape[0]
        t_seq = torch.zeros(b, dtype=torch.long, device=device)
        t_seq[8:] = torch.randint(1, 50, (b - 8,), device=device)
        t_probs = torch.full((50,), (b - 8) / (b * 49.0), device=device)
        t_probs[0] = 8.0 / float(b)
        noise = torch.randn(b, lat_t.shape[2], lat_t.shape[1], device=device)

        g_by = {}
        for mode in ['B', 'C', 'D']:
            m = copy.deepcopy(base_model).train()
            obj = EndpointPhysicalObjective(
                m, ae=ae, train_mean=mean_t, train_std=std_t, mode=mode,
                sigma_vel_sq=sig_vel_sq, sigma_anc_sq=sig_anc_sq, endpoint_subset_size=8,
            ).to(device)
            m.zero_grad(set_to_none=True)
            torch.manual_seed(777 + b_idx)
            loss, _ = obj(lat_t, caps, mlens, supervision=sups, t_seq=t_seq, noise_seq=noise, timestep_probs=t_probs)
            loss.backward()
            g_by[mode] = flat_grad(m).cpu()

        gn_c = float((g_by['C'] - g_by['B']).norm())
        gn_d = float((g_by['D'] - g_by['B']).norm())
        r = gn_c / max(gn_d, 1e-12)
        ratios.append(r)

        # Inspect max episode duration among the 8 endpoint sequences
        max_ep_frames = max(
            (e - a for bi in range(8) for key in ('episodes_left', 'episodes_right') for (_, a, e) in sups[bi][key]),
            default=0,
        )
        batch_stats.append({'batch': b_idx, 'gn_phys_C': gn_c, 'gn_phys_D': gn_d, 'ratio_C_over_D': r, 'max_ep_frames': int(max_ep_frames)})
        print(f"Batch {b_idx}: ||g_C||={gn_c:.3f}, ||g_D||={gn_d:.3f}, ratio={r:.5f}, max_ep_frames={max_ep_frames}")

    lambda_anchor = float(np.mean(ratios))
    print(f"Estimated lambda_anchor = {lambda_anchor:.6f}")

    # 2. 10-step virtual update comparison: B, C, D-tempered
    upd_caps, upd_lat, upd_mlens, upd_sups = load_batch(list(range(0, 320, 10)), 10000)
    ev_caps, ev_lat, ev_mlens, ev_sups = load_batch(list(range(500, 820, 10)), 20000)

    virtual_results = {}
    for label, mode, lam in [('B', 'B', 1.0), ('C', 'C', 1.0), ('D_tempered', 'D', lambda_anchor)]:
        m = copy.deepcopy(base_model).train()
        opt = torch.optim.AdamW(m.parameters(), lr=2e-4, betas=(0.9, 0.99), weight_decay=1e-5)
        opt.load_state_dict(ck['opt_mardm'])
        for st in opt.state.values():
            for k_s, v_s in st.items():
                if torch.is_tensor(v_s):
                    st[k_s] = v_s.to(device)
        obj = EndpointPhysicalObjective(
            m, ae=ae, train_mean=mean_t, train_std=std_t, mode=mode,
            sigma_vel_sq=sig_vel_sq, sigma_anc_sq=sig_anc_sq, lambda_anchor=lam, endpoint_subset_size=8,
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
        virtual_results[label] = {
            'lambda_anchor': lam,
            'param_delta_norm_10steps': delta_w_norm,
            'relative_param_delta': delta_w_norm / base_pnorm,
            'eval_mask50': ev_res,
        }
        print(f"Virtual 10-step {label}: dW/W={delta_w_norm/base_pnorm:.3e} eval50={ev_res}")

    out = {
        'lambda_anchor': lambda_anchor,
        'batch_gradient_stats': batch_stats,
        'virtual_10step_results': virtual_results,
        'runtime_s': time.time() - t0,
    }
    (OUT_DIR / 'd_tempered_preflight.json').write_text(json.dumps(out, indent=2) + '\n')
    print('Saved d_tempered_preflight.json')


if __name__ == '__main__':
    main()
