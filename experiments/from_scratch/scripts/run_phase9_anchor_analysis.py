#!/usr/bin/env python3
"""Phase 9 (Anchoring): Contact-conditioned trajectory analysis across airborne, sticking, sliding, and all-grounded."""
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
from models.endpoint_reconstruction import recover_from_ric_torch, support_point_positions_torch
from experiments.from_scratch.scripts.run_representation_diagnostic import smooth_linear_extrap
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import (
    PAD_SLIDE,
    PAD_STICK,
    TOE_SLIDE,
    TOE_STICK,
    coherent_episodes_for_states,
    infer_coherent_paths_and_points,
)

AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_PATH = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
REF_NPZ = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
GEN7_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase7_pilot/generations'
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase9_anchoring'

FPS = 20.0
PAD_ALL = PAD_STICK | PAD_SLIDE
TOE_ALL = TOE_STICK | TOE_SLIDE


def ep_stats(pts_ep: np.ndarray) -> dict:
    N = int(pts_ep.shape[0])
    diffs = np.diff(pts_ep, axis=0)
    step_norms = np.linalg.norm(diffs, axis=-1)
    win = 5 if N >= 5 else (3 if N >= 3 else 1)
    q_slow = smooth_linear_extrap(pts_ep, win)
    q_fast = pts_ep - q_slow
    slow_spd = float(np.linalg.norm(np.diff(q_slow, axis=0), axis=-1).mean() * FPS)
    return {
        'n': N,
        'duration_s': float(N / FPS),
        'mean_speed_cm_s': float(step_norms.mean() * FPS),
        'slow_speed_cm_s': slow_spd,
        'fast_jitter_rms_cm': float(np.sqrt(np.mean(np.sum(q_fast ** 2, axis=-1)))),
        'net_disp_cm': float(np.linalg.norm(pts_ep[-1] - pts_ep[0])),
        'path_cm': float(step_norms.sum()),
    }


def analyze_source(st_list, lv_list, pts_list, items):
    regimes = {
        'airborne': ({0}, set()),
        'sticking': (PAD_STICK, TOE_STICK),
        'sliding': (PAD_SLIDE, TOE_SLIDE),
        'all_grounded': (PAD_ALL, TOE_ALL),
    }
    eps_by_reg = {r: [] for r in regimes}
    cov_counts = {r: 0 for r in regimes}
    total_foot_frames = 0
    trans_3state = 0  # transitions among {0: air, 1: stick, 2: slide}
    trans_2state = 0  # transitions among {0: air, 1: grounded}
    total_trans_steps = 0

    for i, item in enumerate(items):
        L = int(item['frames'])
        total_foot_frames += 2 * L
        total_trans_steps += 2 * max(L - 1, 0)
        st = st_list[i]
        lv = lv_list[i]
        pt = pts_list[i]
        for side in range(2):
            s_arr = st[side]
            c3 = np.where(s_arr == 0, 0, np.where(np.isin(s_arr, list(PAD_STICK | TOE_STICK)), 1, 2))
            c2 = (s_arr != 0).astype(np.int64)
            trans_3state += int(np.sum(c3[1:] != c3[:-1]))
            trans_2state += int(np.sum(c2[1:] != c2[:-1]))
            for rname, (ps, ts) in regimes.items():
                cov_counts[rname] += int(np.isin(s_arr, list(ps | ts)).sum())
                for lm, a, b in coherent_episodes_for_states(s_arr, lv[side], ps, ts):
                    if b - a < 2:
                        continue
                    pts_ep = pt[a:b, side, lm][:, [0, 2]].astype(np.float64) * 100.0
                    st_e = ep_stats(pts_ep)
                    st_e['category'] = item.get('category', 'other')
                    eps_by_reg[rname].append(st_e)

    def summarize(eps, cov_n):
        keys = ['duration_s', 'mean_speed_cm_s', 'slow_speed_cm_s', 'fast_jitter_rms_cm', 'net_disp_cm', 'path_cm']
        def agg(sub):
            if not sub:
                return {'n_episodes': 0}
            return {'n_episodes': len(sub), **{k: float(np.mean([e[k] for e in sub])) for k in keys}}
        return {
            'coverage': float(cov_n / max(total_foot_frames, 1)),
            'overall': agg(eps),
            'by_duration': {
                'short_lt_0.5s': agg([e for e in eps if e['n'] < 10]),
                'medium_0.5_to_1.5s': agg([e for e in eps if 10 <= e['n'] < 30]),
                'long_ge_1.5s': agg([e for e in eps if e['n'] >= 30]),
            },
        }

    return {
        'trans_freq_3state_per_s': float(trans_3state / max(total_trans_steps / FPS, 1e-9)),
        'trans_freq_2state_per_s': float(trans_2state / max(total_trans_steps / FPS, 1e-9)),
        'regimes': {r: summarize(eps_by_reg[r], cov_counts[r]) for r in regimes},
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)

    items = json.loads(PANEL_PATH.read_text())['items']
    n_items = len(items)
    train_mean, train_std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')
    ref_npz = np.load(REF_NPZ, allow_pickle=False)

    spec = importlib.util.spec_from_file_location('ui_p9a', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_p9a', arm='unrestricted')

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval()

    rec_st, rec_lv, rec_pts, ae_pts = [], [], [], []
    for i, item in enumerate(items):
        L = int(item['frames'])
        seed = 734101 + int(item['panel_index'])
        x_phys = ref_npz['normalized_motions'][i, :L].astype(np.float32) * eval_std + eval_mean
        j_rec = recover_from_ric_torch(torch.from_numpy(x_phys)[None]).squeeze(0).numpy()
        stp, lvp, geom_rec, pts_rec = infer_coherent_paths_and_points(b6, ui, j_rec, ui_cfg, seed=seed)
        rec_st.append(stp); rec_lv.append(lvp); rec_pts.append(pts_rec)

        x_tr = (x_phys - train_mean) / train_std
        pad_len = (4 - (L % 4)) % 4
        x_in = np.pad(x_tr, ((0, pad_len), (0, 0)), mode='edge') if pad_len > 0 else x_tr
        rec_tr = ae.decode(ae.encode(torch.from_numpy(x_in[None]).float())).squeeze(0).numpy()[:L]
        j_ae = recover_from_ric_torch(torch.from_numpy(rec_tr * train_std + train_mean)[None]).squeeze(0).numpy()
        b_ae = ui.make_batch(j_ae, torch.device('cpu'))
        pts_ae = support_point_positions_torch(b_ae['ankle'], b_ae['toe'], geom_rec).permute(1, 0, 2, 3).numpy().astype(np.float32)
        ae_pts.append(pts_ae)

    results = {
        'Recorded': analyze_source(rec_st, rec_lv, rec_pts, items),
        'AE_reconstructed': analyze_source(rec_st, rec_lv, ae_pts, items),
    }
    print(f'Analyzed Recorded & AE ({time.time()-t0:.1f}s)', flush=True)

    for tag, fname in [
        ('A_101k_raw', 'A_101000_mardm_256.npz'),
        ('A_101k_ema', 'A_101000_ema_mardm_256.npz'),
        ('B_101k_raw', 'B_101000_mardm_256.npz'),
        ('B_101k_ema', 'B_101000_ema_mardm_256.npz'),
        ('C_101k_raw', 'C_101000_mardm_256.npz'),
        ('C_101k_ema', 'C_101000_ema_mardm_256.npz'),
    ]:
        mots = np.load(GEN7_DIR / fname, allow_pickle=False)['normalized_motions']
        st_l, lv_l, pt_l = [], [], []
        for i, item in enumerate(items):
            L = int(item['frames'])
            j_g = recover_from_ric_torch(torch.from_numpy(mots[i, :L].astype(np.float32) * eval_std + eval_mean)[None]).squeeze(0).numpy()
            stp, lvp, _, pts_g = infer_coherent_paths_and_points(b6, ui, j_g, ui_cfg, seed=734101 + int(item['panel_index']))
            st_l.append(stp); lv_l.append(lvp); pt_l.append(pts_g)
        results[tag] = analyze_source(st_l, lv_l, pt_l, items)
        print(f'Analyzed {tag} ({time.time()-t0:.1f}s)', flush=True)

    (OUT_DIR / 'phase9_anchor_trajectory_analysis.json').write_text(json.dumps(results, indent=2) + '\n')
    print(f'Saved phase9_anchor_trajectory_analysis.json ({time.time()-t0:.1f}s)')


if __name__ == '__main__':
    main()
