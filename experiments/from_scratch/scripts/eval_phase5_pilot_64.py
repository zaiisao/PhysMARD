#!/usr/bin/env python3
"""Phase 5: Evaluate 500-update pilot arms (A, B, C; raw & EMA) on Phase 2 64-item dev subset (DDPM50)."""
import importlib.util
import json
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
from experiments.from_scratch.scripts.run_representation_diagnostic import (
    compute_motion_metrics,
    recover_from_ric,
)

AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
SUBSET_PATH = ROOT / 'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase5_pilot'

ARMS = {
    'A_96500': Path('/disk2/janine/endpoint_recon_preflight/arm_A_96500/latest.tar'),
    'B_96500': Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar'),
    'C_96500': Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'),
}


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:2')
    torch.cuda.set_device(2)

    subset = json.loads(SUBSET_PATH.read_text())
    mean, std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)

    mardm = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)

    spec = importlib.util.spec_from_file_location(
        'ui_ev5', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
    )
    ui = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ui
    spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_eval5', arm='unrestricted')

    caps = [r['caption'] for r in subset]
    lengths = [int(r['frames']) for r in subset]
    m_lens = torch.tensor([L // 4 for L in lengths], device=device, dtype=torch.long)

    results = {}
    for arm_name, ck_path in ARMS.items():
        if not ck_path.exists():
            print(f"Skipping {arm_name}: {ck_path} not found")
            continue
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        for sk in ['mardm', 'ema_mardm']:
            tag = f'{arm_name}_{sk}'
            mardm.load_state_dict(ck[sk], strict=False)
            mardm.eval()
            torch.manual_seed(3407)
            torch.cuda.manual_seed_all(3407)
            with torch.no_grad():
                latents = mardm.generate(caps, m_lens, timesteps=18, cond_scale=4.5, temperature=1.0, hard_pseudo_reorder=False)
                motions = ae.decode(latents).cpu().numpy() * std + mean

            ep_list, contact_speeds, seps, covs = [], [], [], []
            root_speeds, swing_speeds = [], []
            pen_1mm, pen_5mm, pen_mean = [], [], []
            for i, item in enumerate(subset):
                L = int(item['frames'])
                joints = recover_from_ric(motions[i, :L])
                seed = 734101 + int(item['panel_index'])
                pot = ui.foot_potentials(b6, joints, samples=8, seed=seed)
                res = ui.infer(pot, ui_cfg)
                st = np.zeros((2, 196, 7), np.float32)
                st[:, :L] = res['state'].astype(np.float32)
                pts = np.full((196, 2, 3, 3), np.nan, np.float32)
                pts[:L] = pot['mean_points'].transpose(1, 0, 2, 3).astype(np.float32)

                mm = compute_motion_metrics(st, pts, L)
                ep_list.extend(mm['episodes'])
                if mm['contact_motion_speed_cm_s'] is not None:
                    contact_speeds.append(mm['contact_motion_speed_cm_s'])
                if mm['fixed_floor_positive_separation_mm'] is not None:
                    seps.append(mm['fixed_floor_positive_separation_mm'])
                covs.append(mm['coverage_fraction'])

                # Root & swing-foot speeds
                rs = np.linalg.norm(np.diff(joints[:, 0, [0, 2]], axis=0), axis=-1).mean() * 20.0 * 100.0
                root_speeds.append(float(rs))
                c_prob = res['state'][:, :L, 1:7].sum(-1)  # [2, L]
                for side, ai in [(0, 7), (1, 8)]:
                    sw = c_prob[side, :-1] < 0.5
                    if sw.any():
                        ss = np.linalg.norm(np.diff(joints[:, ai, [0, 2]], axis=0), axis=-1)[sw].mean() * 20.0 * 100.0
                        swing_speeds.append(float(ss))

                # Penetration
                pen = np.maximum(-pts[:L, :, :, 1], 0.0) * 1000.0
                pen_1mm.append(float((pen > 1.0).mean()))
                pen_5mm.append(float((pen > 5.0).mean()))
                pen_mean.append(float(pen.mean()))

            results[tag] = {
                'step': int(ck['total_it']),
                'n_motions': len(subset),
                'n_episodes': len(ep_list),
                'finite': bool(np.isfinite(motions).all()),
                'motion_rms': float(np.sqrt(np.mean(motions ** 2))),
                'coverage_fraction': float(np.mean(covs)),
                'contact_motion_speed_cm_s': float(np.mean(contact_speeds)),
                'fixed_floor_positive_separation_mm': float(np.mean(seps)),
                'penetration_gt1mm': float(np.mean(pen_1mm)),
                'penetration_gt5mm': float(np.mean(pen_5mm)),
                'penetration_mean_mm': float(np.mean(pen_mean)),
                'root_speed_cm_s': float(np.mean(root_speeds)),
                'swing_speed_cm_s': float(np.mean(swing_speeds)),
                'episode_means': {
                    k: float(np.mean([e[k] for e in ep_list if e[k] is not None]))
                    for k in ['duration_s', 'path_cm', 'net_disp_cm', 'slow_speed_cm_s', 'fast_jitter_rms_cm', 'accel_cm_s2']
                },
            }
            print(f"{tag}: speed={results[tag]['contact_motion_speed_cm_s']:.2f} cm/s, jitter={results[tag]['episode_means']['fast_jitter_rms_cm']:.3f} cm, disp={results[tag]['episode_means']['net_disp_cm']:.2f} cm, root={results[tag]['root_speed_cm_s']:.2f}", flush=True)

    (OUT_DIR / 'pilot_64_eval.json').write_text(json.dumps({'results': results, 'runtime_s': time.time() - t0}, indent=2) + '\n')
    print('Saved pilot_64_eval.json')


if __name__ == '__main__':
    main()
