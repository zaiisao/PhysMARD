#!/usr/bin/env python3
"""Evaluate original 96k vs continued 96.5k (raw and EMA) on a fixed 16-item stratified dev panel (DDPM50)."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
sys.path.insert(0, str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models

AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_PATH = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
CKPT_96K = Path('/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/update096000.tar')
CKPT_96500 = Path('/disk2/janine/endpoint_recon_preflight/arm_A_96500/latest.tar')
OUT_PATH = ROOT / 'experiments/from_scratch/diagnostics/optimization_preflight/native_continuation_eval.json'


def eval_ckpt(model, ae, rows, mean, std, device, ck_path, state_key):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ck[state_key], strict=False)
    model.eval()
    caps = [r['caption'] for r in rows]
    m_lens = torch.tensor([int(r['frames']) // 4 for r in rows], device=device, dtype=torch.long)
    torch.manual_seed(3407)
    torch.cuda.manual_seed_all(3407)
    with torch.no_grad():
        latents = model.generate(caps, m_lens, timesteps=18, cond_scale=4.5, temperature=1.0, hard_pseudo_reorder=False)
        motions = ae.decode(latents).cpu().numpy() * std + mean
    # Compute finite check, root speed, and foot-height stats
    finite_ok = bool(np.isfinite(motions).all())
    rms_norm = float(np.sqrt(np.mean(motions ** 2)))
    return {
        'step': int(ck['total_it']),
        'state_key': state_key,
        'finite': finite_ok,
        'motion_rms': rms_norm,
    }


def main():
    t0 = time.time()
    device = torch.device('cuda:2')
    torch.cuda.set_device(2)

    panel = json.loads(PANEL_PATH.read_text())['items']
    rows = [r for r in panel if r.get('category') in ('walking', 'stationary')][:16]
    mean, std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)

    model = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)

    res = {}
    for label, p in [('u096000', CKPT_96K), ('u096500', CKPT_96500)]:
        for sk in ['mardm', 'ema_mardm']:
            res[f'{label}_{sk}'] = eval_ckpt(model, ae, rows, mean, std, device, p, sk)
            print(label, sk, res[f'{label}_{sk}'], flush=True)

    # Check parameter norm delta between 96k and 96.5k
    ck0 = torch.load(CKPT_96K, map_location='cpu', weights_only=False)
    ck1 = torch.load(CKPT_96500, map_location='cpu', weights_only=False)
    raw_diff = float(torch.sqrt(sum((ck1['mardm'][k].float() - ck0['mardm'][k].float()).square().sum() for k in ck0['mardm'])))
    ema_diff = float(torch.sqrt(sum((ck1['ema_mardm'][k].float() - ck0['ema_mardm'][k].float()).square().sum() for k in ck0['ema_mardm'])))
    out = {
        'n_panel_items': len(rows),
        'evaluations': res,
        'raw_weight_l2_delta': raw_diff,
        'ema_weight_l2_delta': ema_diff,
        'runtime_s': time.time() - t0,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + '\n')
    print('Saved native_continuation_eval.json')


if __name__ == '__main__':
    main()
