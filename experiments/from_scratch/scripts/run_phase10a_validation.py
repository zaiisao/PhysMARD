#!/usr/bin/env python3
"""Phase 10A completion: Materialize fixed endpoint validation panel, evaluate references & checkpoints, verify determinism."""
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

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
    _save_rng_state,
    compute_validation_panel_sha256,
    evaluate_endpoint_validation,
    evaluate_reference_physical_validation,
    infer_coherent_b6_supervision,
    recover_from_ric_torch,
)
from utils.datasets import Text2MotionDataset

SEED = 3407
SIGMA_P = 9.26723980366322e-7
C_Q = 2.1993878435933332e-5
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase10a_validation'
PANEL_PT = OUT_DIR / 'endpoint_val_panel.pt'


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:2')
    torch.cuda.set_device(2)

    mean, std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')
    mean_t = torch.from_numpy(mean).to(device=device, dtype=torch.float32)
    std_t = torch.from_numpy(std).to(device=device, dtype=torch.float32)

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)

    if PANEL_PT.exists():
        panel = torch.load(PANEL_PT, map_location='cpu', weights_only=False)
    else:
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        val_ds = Text2MotionDataset(
            mean, std, str(DATA_ROOT / 'val.txt'), 't2m',
            str(DATA_ROOT / 'new_joint_vecs'), str(DATA_ROOT / 'texts'), 4, 196, 20, evaluation=False,
        )
        ep_ids = torch.randperm(len(val_ds), generator=torch.Generator().manual_seed(SEED + 999))[:32].tolist()
        cb_v, mm_v, ll_v = default_collate([val_ds[i] for i in ep_ids])
        mm_v = mm_v.float(); ll_v = ll_v.to(dtype=torch.long)

        spec = importlib.util.spec_from_file_location('ui_10ac', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
        ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
        b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
        ui_cfg = ui.Config(name='b6_10ac', arm='unrestricted')

        with torch.no_grad():
            zz_v = ae.encode(mm_v.to(device)).cpu()
            j_v = recover_from_ric_torch(mm_v * torch.from_numpy(std).float() + torch.from_numpy(mean).float()).numpy()
        sup_v = [
            infer_coherent_b6_supervision(b6, ui, j_v[k, :int(ll_v[k].item())], ui_cfg, seed=SEED + 999 + k)
            for k in range(len(ep_ids))
        ]
        vg = torch.Generator(device='cpu').manual_seed(SEED + 999)
        b_v, _, l_v = zz_v.shape
        mask_v = (torch.rand((b_v, l_v), generator=vg) < 0.5) & (torch.arange(l_v)[None, :] < (ll_v // 4)[:, None])
        noise_v = torch.randn((b_v, l_v, zz_v.shape[1]), generator=vg, dtype=zz_v.dtype)
        p_sha = compute_validation_panel_sha256(cb_v, mm_v, ll_v, sup_v, mask_v, noise_v)
        panel = {
            'motion_indices': ep_ids,
            'captions': list(cb_v),
            'motion': mm_v,
            'lengths': ll_v,
            'latents': zz_v,
            'supervision': sup_v,
            'mask': mask_v,
            'noise_seq': noise_v,
            'panel_sha256': p_sha,
        }
        torch.save(panel, PANEL_PT)

    # Recompute SHA-256 to verify integrity
    recomputed_sha = compute_validation_panel_sha256(
        panel['captions'], panel['motion'], panel['lengths'], panel['supervision'], panel['mask'], panel['noise_seq']
    )
    assert recomputed_sha == panel['panel_sha256']

    (OUT_DIR / 'endpoint_val_panel_manifest.json').write_text(json.dumps({
        'panel_path': str(PANEL_PT),
        'panel_sha256': recomputed_sha,
        'n_motions': len(panel['captions']),
        'motion_indices': panel['motion_indices'],
        'lengths': panel['lengths'].tolist(),
        'captions': panel['captions'],
        'n_masked_tokens': int(panel['mask'].sum().item()),
    }, indent=2) + '\n')

    lat_d = panel['latents'].to(device)
    mot_d = panel['motion'].to(device)
    mlens_d = (panel['lengths'] // 4).to(device)
    mask_d = panel['mask'].to(device)
    noise_d = panel['noise_seq'].to(device)
    sup = panel['supervision']

    # 1. Reference measurements under identical supervision
    refs_pooled = evaluate_reference_physical_validation(
        ae, mean_t, std_t, mot_d, lat_d, mlens_d, sup, sigma_vel_sq=SIGMA_P, vel_duration_mode='pooled'
    )
    refs_inv = evaluate_reference_physical_validation(
        ae, mean_t, std_t, mot_d, lat_d, mlens_d, sup, sigma_vel_sq=C_Q, vel_duration_mode='inverse_duration'
    )

    # 2. Evaluate checkpoints
    results = {
        'panel_sha256': recomputed_sha,
        'n_motions': len(panel['captions']),
        'references_pooled': refs_pooled,
        'references_inverse_duration': refs_inv,
        'checkpoints': {},
    }

    ckpts = [
        ('C_101k_ema', '/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar', 'pooled', SIGMA_P),
        ('P_103k_ema', '/disk2/janine/phase9_pilot/arm_P_pooled/update103000.tar', 'pooled', SIGMA_P),
        ('Q_103k_ema', '/disk2/janine/phase9_pilot/arm_Q_inv_dur/update103000.tar', 'inverse_duration', C_Q),
    ]
    mardm = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)
    for tag, p, vmode, s2 in ckpts:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        mardm.load_state_dict(ck['ema_mardm'], strict=False)
        obj = EndpointPhysicalObjective(
            mardm, ae=ae, train_mean=mean_t, train_std=std_t, mode='C', sigma_vel_sq=s2, vel_duration_mode=vmode
        ).to(device)
        results['checkpoints'][tag] = evaluate_endpoint_validation(
            obj, lat_d, panel['captions'], mlens_d, sup, mask_d, noise_d, panel_sha256=recomputed_sha
        )

    # 3. Determinism & RNG preservation checks
    # 3a. Different global RNG states on P_103k_ema
    ck_p = torch.load('/disk2/janine/phase9_pilot/arm_P_pooled/update103000.tar', map_location='cpu', weights_only=False)
    mardm.load_state_dict(ck_p['ema_mardm'], strict=False)
    obj_p = EndpointPhysicalObjective(
        mardm, ae=ae, train_mean=mean_t, train_std=std_t, mode='C', sigma_vel_sq=SIGMA_P, vel_duration_mode='pooled'
    ).to(device)
    random.seed(12345); np.random.seed(12345); torch.manual_seed(12345); torch.cuda.manual_seed_all(12345)
    rng_snap = _save_rng_state()
    p_seed1 = evaluate_endpoint_validation(obj_p, lat_d, panel['captions'], mlens_d, sup, mask_d, noise_d, panel_sha256=recomputed_sha)
    rng_after = _save_rng_state()
    rng_preserved = (
        rng_snap['python'] == rng_after['python']
        and np.array_equal(rng_snap['numpy'][1], rng_after['numpy'][1])
        and torch.equal(rng_snap['torch_cpu'], rng_after['torch_cpu'])
        and all(torch.equal(a, b) for a, b in zip(rng_snap['torch_cuda'], rng_after['torch_cuda']))
    )
    random.seed(98765); np.random.seed(98765); torch.manual_seed(98765); torch.cuda.manual_seed_all(98765)
    p_seed2 = evaluate_endpoint_validation(obj_p, lat_d, panel['captions'], mlens_d, sup, mask_d, noise_d, panel_sha256=recomputed_sha)

    # 3b. Repeated checkpoint load on Q_103k_ema
    mardm_re = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)
    ck_q = torch.load('/disk2/janine/phase9_pilot/arm_Q_inv_dur/update103000.tar', map_location='cpu', weights_only=False)
    mardm_re.load_state_dict(ck_q['ema_mardm'], strict=False)
    obj_q_re = EndpointPhysicalObjective(
        mardm_re, ae=ae, train_mean=mean_t, train_std=std_t, mode='C', sigma_vel_sq=C_Q, vel_duration_mode='inverse_duration'
    ).to(device)
    q_re = evaluate_endpoint_validation(obj_q_re, lat_d, panel['captions'], mlens_d, sup, mask_d, noise_d, panel_sha256=recomputed_sha)

    results['determinism_checks'] = {
        'rng_state_preserved': bool(rng_preserved),
        'p_cross_seed_exact_match': (p_seed1 == p_seed2) and (p_seed1 == results['checkpoints']['P_103k_ema']),
        'q_repeated_load_exact_match': (q_re == results['checkpoints']['Q_103k_ema']),
    }
    results['runtime_s'] = float(time.time() - t0)
    (OUT_DIR / 'phase10a_validation_results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results['determinism_checks'], indent=2))
    print(f"Saved phase10a_validation_results.json (panel_sha256={recomputed_sha}, {results['runtime_s']:.1f}s)")


if __name__ == '__main__':
    main()
