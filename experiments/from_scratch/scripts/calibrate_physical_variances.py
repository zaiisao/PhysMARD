#!/usr/bin/env python3
"""Calibrate velocity and anchor variances on >=1,024 deterministic training motions."""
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

from original_raw_B6_source.inference import load_model
from models.endpoint_reconstruction import (
    LEFT_ANKLE,
    LEFT_TOE,
    RIGHT_ANKLE,
    RIGHT_TOE,
    anchor_residual,
    calibrate_sigma2,
    infer_coherent_b6_supervision,
    recover_from_ric_torch,
    support_point_positions_torch,
    velocity_residual,
)
from utils.datasets import Text2MotionDataset

OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/optimization_preflight'


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    random.seed(3407)
    np.random.seed(3407)
    torch.manual_seed(3407)

    data_root = Path('/disk4/jaehoon/HumanML3D')
    mean, std = np.load(data_root / 'Mean.npy'), np.load(data_root / 'Std.npy')
    train_ds = Text2MotionDataset(
        mean, std, str(data_root / 'train.txt'), 't2m',
        str(data_root / 'new_joint_vecs'), str(data_root / 'texts'), 4, 196, 20, evaluation=False,
    )
    assert len(train_ds) == 24546

    spec = importlib.util.spec_from_file_location(
        'ui_cal', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
    )
    ui = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ui
    spec.loader.exec_module(ui)
    b6 = load_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    cfg = ui.Config(name='b6_cal', arm='unrestricted')

    # Deterministic 1,024-motion subset across the training dataset (includes mirrored 'M' entries)
    indices = np.linspace(0, len(train_ds) - 1, 1024, dtype=int).tolist()
    vel_res, anc_res, n_list, lm_list = [], [], [], []
    checkpoints = {}
    mean_t = torch.from_numpy(mean).float()
    std_t = torch.from_numpy(std).float()

    for step_i, ds_idx in enumerate(indices, 1):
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
                ph = pts[a:e, lm_idx][:, [0, 2]]
                vel_res.append(float(velocity_residual(ph)))
                anc_res.append(float(anchor_residual(ph)))
                n_list.append(e - a)
                lm_list.append(int(lm_idx))
        if step_i in (128, 256, 512, 1024):
            checkpoints[str(step_i)] = {
                'n_motions': step_i,
                'n_episodes': len(n_list),
                'sigma_vel_sq': calibrate_sigma2(vel_res, n_list),
                'sigma_anc_sq': calibrate_sigma2(anc_res, n_list),
            }
            print(f"[{step_i}/1024] episodes={len(n_list)} vel_sq={checkpoints[str(step_i)]['sigma_vel_sq']:.6e} anc_sq={checkpoints[str(step_i)]['sigma_anc_sq']:.6e} ({time.time()-t0:.1f}s)", flush=True)

    pad_idx = [i for i, lm in enumerate(lm_list) if lm == 1]
    tip_idx = [i for i, lm in enumerate(lm_list) if lm == 2]
    durs = np.asarray(n_list, dtype=np.float64) / 20.0
    out = {
        'n_motions': 1024,
        'n_episodes': len(n_list),
        'sigma_vel_sq': calibrate_sigma2(vel_res, n_list),
        'sigma_anc_sq': calibrate_sigma2(anc_res, n_list),
        'convergence': checkpoints,
        'duration_s': {
            'mean': float(durs.mean()),
            'median': float(np.median(durs)),
            'p90': float(np.percentile(durs, 90)),
            'max': float(durs.max()),
        },
        'pad_vs_toe_tip': {
            'pad_episodes': len(pad_idx),
            'pad_sigma_vel_sq': calibrate_sigma2([vel_res[i] for i in pad_idx], [n_list[i] for i in pad_idx]),
            'pad_sigma_anc_sq': calibrate_sigma2([anc_res[i] for i in pad_idx], [n_list[i] for i in pad_idx]),
            'toe_tip_episodes': len(tip_idx),
            'toe_tip_sigma_vel_sq': calibrate_sigma2([vel_res[i] for i in tip_idx], [n_list[i] for i in tip_idx]),
            'toe_tip_sigma_anc_sq': calibrate_sigma2([anc_res[i] for i in tip_idx], [n_list[i] for i in tip_idx]),
        },
        'runtime_s': time.time() - t0,
    }
    (OUT_DIR / 'calibrated_variances.json').write_text(json.dumps(out, indent=2) + '\n')
    print('Saved calibrated_variances.json')


if __name__ == '__main__':
    main()
