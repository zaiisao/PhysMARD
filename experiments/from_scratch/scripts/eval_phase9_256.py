#!/usr/bin/env python3
"""Phase 9: Full 256-item dev panel evaluation for P (pooled) & Q (inverse-duration) at 103k vs C_101k."""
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
from utils import evaluators
from utils.glove import GloVe
from utils.eval_utils import (
    calculate_activation_statistics,
    calculate_diversity,
    calculate_frechet_distance,
    calculate_matching_score,
    calculate_R_precision,
)
from experiments.from_scratch.scripts.run_representation_diagnostic import (
    compute_motion_metrics,
    recover_from_ric,
    smooth_linear_extrap,
)
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import (
    PAD_SLIDE,
    PAD_STICK,
    TOE_SLIDE,
    TOE_STICK,
    coherent_episodes_for_states,
    episode_trajectory_stats,
    infer_coherent_paths_and_points,
)

AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_PATH = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
REF_NPZ = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase9_pilot'
GEN_DIR = OUT_DIR / 'generations'

MODELS_TO_EVAL = {
    'C_101000': Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'),
    'P_103000': Path('/disk2/janine/phase9_pilot/arm_P_pooled/update103000.tar'),
    'Q_103000': Path('/disk2/janine/phase9_pilot/arm_Q_inv_dur/update103000.tar'),
}


def src_cluster_id(motion_id: str) -> str:
    return motion_id.split('_')[-1].lstrip('M')


def text_tensors(rows, glove, device):
    we, po, lens = [], [], []
    for r in rows:
        tok = ['sos/OTHER'] + r['tokens'][:20] + ['eos/OTHER']
        lens.append(len(tok))
        tok += ['unk/OTHER'] * (22 - len(tok))
        a, b = [], []
        for t in tok:
            x, y = glove[t]
            a.append(x[None]); b.append(y[None])
        we.append(np.concatenate(a)); po.append(np.concatenate(b))
    return (
        torch.tensor(np.stack(we), dtype=torch.float32, device=device),
        torch.tensor(np.stack(po), dtype=torch.float32, device=device),
        torch.tensor(lens, dtype=torch.long, device=device),
    )


def paired_cluster_bootstrap(rows_a, rows_b, key, cat_filter=None, n_boot=4000, seed=20481208):
    """Paired source-motion-cluster bootstrap CI over common valid (or zero-filled) motions."""
    pairs = []
    for ra, rb in zip(rows_a, rows_b):
        if cat_filter is not None and ra['category'] != cat_filter:
            continue
        va, vb = ra.get(key), rb.get(key)
        if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb):
            pairs.append((src_cluster_id(ra['motion_id']), float(va) - float(vb), float(va), float(vb)))
    if not pairs:
        return {'n_common': 0}
    ids = sorted({m for m, _, _, _ in pairs})
    by_id = {m: [d for mid, d, _, _ in pairs if mid == m] for m in ids}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        chosen = rng.choice(ids, len(ids), replace=True)
        vals = [d for m in chosen for d in by_id[m]]
        boots.append(np.mean(vals))
    return {
        'mean_a': float(np.mean([va for _, _, va, _ in pairs])),
        'mean_b': float(np.mean([vb for _, _, _, vb in pairs])),
        'mean_delta': float(np.mean([d for _, d, _, _ in pairs])),
        'ci95': np.percentile(boots, [2.5, 97.5]).tolist(),
        'n_common': len(pairs),
        'n_clusters': len(ids),
    }


def geometric_stability_metrics(joints: np.ndarray) -> dict:
    """B6-free fixed-duration geometric stability on ankle [7,8] & toe [10,11] horizontal trajectories."""
    L = joints.shape[0]
    foot_xz = joints[:, [7, 8, 10, 11], :][:, :, [0, 2]] * 100.0  # [L, 4, 2] in cm
    spd = np.linalg.norm(np.diff(foot_xz, axis=0), axis=-1) * 20.0  # [L-1, 4] cm/s
    # Per-frame minimum speed across the 4 foot landmarks (support-foot proxy)
    min_spd = spd.min(axis=-1)
    # Fixed 1.5s (30-frame) non-overlapping / strided window max excursion on ankle [7,8]
    win = 30
    if L >= win:
        w_exc = []
        for s in range(0, L - win + 1, 10):
            seg = foot_xz[s : s + win, :2]  # [30, 2, 2] left/right ankle
            exc_lr = np.linalg.norm(seg - seg[0:1], axis=-1).max(axis=0)  # [2]
            w_exc.append(float(exc_lr.min()))  # quieter/planted ankle in 1.5s window
        win15_quieter_ankle_exc_cm = float(np.mean(w_exc))
    else:
        win15_quieter_ankle_exc_cm = None
    # Full-clip horizontal excursion of ankles (useful especially on stationary clips)
    full_ankle_exc_cm = float(np.linalg.norm(foot_xz[:, :2] - foot_xz[0:1, :2], axis=-1).max(axis=0).mean())
    return {
        'geom_min_foot_speed_cm_s': float(min_spd.mean()),
        'geom_frac_lt_5cm_s': float((min_spd < 5.0).mean()),
        'geom_frac_lt_10cm_s': float((min_spd < 10.0).mean()),
        'geom_win15_quieter_ankle_exc_cm': win15_quieter_ankle_exc_cm,
        'geom_full_ankle_exc_cm': full_ankle_exc_cm,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:2')
    torch.cuda.set_device(2)

    panel_obj = json.loads(PANEL_PATH.read_text())
    rows = panel_obj['items']
    mean, std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')
    refz = np.load(REF_NPZ, allow_pickle=False)
    ref_eval = refz['normalized_motions']

    orig_build = evaluators.build_evaluators
    def build_patched(*a, **kw):
        a = list(a)
        a[-2] = '/disk1/jaehoon/MARDM/checkpoints'
        return orig_build(*a, **kw)
    evaluators.build_evaluators = build_patched
    ev = evaluators.Evaluators('t2m', device)
    glove = GloVe('/home/sogang/jaehoon/MARDM/glove', 'our_vab')

    ref_embs = []
    with torch.no_grad():
        for start in range(0, len(rows), 8):
            batch = sorted(rows[start : start + 8], key=lambda r: len(r['tokens']) + 2, reverse=True)
            ix = np.array([int(r['panel_index']) for r in batch])
            words, pos, cl = text_tensors(batch, glove, device)
            L_t = torch.tensor([r['frames'] for r in batch], device=device)
            txt = [r['caption'] for r in batch]
            (_, er), _ = ev.get_co_embeddings(words, pos, cl, txt, torch.from_numpy(ref_eval[ix]).to(device), L_t)
            ref_embs.append(er.cpu().numpy())
    ref_emb_all = np.concatenate(ref_embs, axis=0)
    rm, rc = calculate_activation_statistics(ref_emb_all)

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)
    mardm = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)

    spec = importlib.util.spec_from_file_location('ui_ev9', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_eval9', arm='unrestricted')

    caps = [r['caption'] for r in rows]
    lengths = [int(r['frames']) for r in rows]
    m_lens = torch.tensor([L // 4 for L in lengths], device=device, dtype=torch.long)

    summaries = {}
    per_motion_all = {}

    for arm_name, ck_path in MODELS_TO_EVAL.items():
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        for sk in ['mardm', 'ema_mardm']:
            tag = f'{arm_name}_{sk}'
            mardm.load_state_dict(ck[sk], strict=False)
            mardm.eval()

            train_norm_list = []
            for start in range(0, len(rows), 64):
                torch.manual_seed(3407 + start)
                torch.cuda.manual_seed_all(3407 + start)
                with torch.no_grad():
                    lat = mardm.generate(caps[start : start + 64], m_lens[start : start + 64], timesteps=18, cond_scale=4.5, temperature=1.0, hard_pseudo_reorder=False)
                    tn = ae.decode(lat).cpu().numpy()
                train_norm_list.append(tn)
            train_norm = np.concatenate(train_norm_list, axis=0)
            phys = train_norm * std + mean
            eval_norm = np.zeros_like(train_norm)
            for i, L in enumerate(lengths):
                eval_norm[i, :L] = (phys[i, :L] - eval_mean) / eval_std

            np.savez_compressed(
                GEN_DIR / f'{tag}_256.npz',
                normalized_motions=eval_norm.astype(np.float32),
                train_normalized_motions=train_norm.astype(np.float32),
                lengths=np.array(lengths, dtype=np.int32),
                captions=np.array(caps),
                motion_ids=np.array([r['motion_id'] for r in rows]),
            )

            # T2M Quality
            gen_embs, r_prec, match_d, clip_a = [], [], [], []
            with torch.no_grad():
                for start in range(0, len(rows), 8):
                    batch = sorted(rows[start : start + 8], key=lambda r: len(r['tokens']) + 2, reverse=True)
                    ix = np.array([int(r['panel_index']) for r in batch])
                    words, pos, cl = text_tensors(batch, glove, device)
                    L_t = torch.tensor([r['frames'] for r in batch], device=device)
                    txt = [r['caption'] for r in batch]
                    (et2, eg), (ct2, cg) = ev.get_co_embeddings(words, pos, cl, txt, torch.from_numpy(eval_norm[ix]).to(device), L_t)
                    r_prec.append(calculate_R_precision(et2.cpu().numpy(), eg.cpu().numpy(), top_k=3, sum_all=False))
                    match_d.append(calculate_matching_score(et2.cpu().numpy(), eg.cpu().numpy(), sum_all=False))
                    clip_a.extend((ct2 * cg).sum(-1).cpu().numpy().tolist())
                    gen_embs.append(eg.cpu().numpy())
            gen_emb_all = np.concatenate(gen_embs, axis=0)
            gm, gc = calculate_activation_statistics(gen_emb_all)
            random.seed(panel_obj['selection_seed']); np.random.seed(panel_obj['selection_seed'])
            quality = {
                'fid': float(calculate_frechet_distance(rm, rc, gm, gc)),
                'r_precision_top1_top2_top3': np.concatenate(r_prec).mean(0).tolist(),
                'matching_distance': float(np.concatenate(match_d).mean()),
                'diversity': float(calculate_diversity(gen_emb_all, 100)),
                'clip_alignment': float(np.mean(clip_a)),
            }

            # Physics: Coherent B6 sticking/sliding/airborne + marginal all-contact + B6-free geometry
            per_motion = []
            stick_eps_all = []
            tot_foot_frames = 0
            tot_stick_frames = 0
            tot_sust_frames = 0
            tot_slide_frames = 0
            tot_air_frames = 0

            # Posterior sampling robustness check on EMA models (3 seeds)
            seed_offsets = [0, 10000, 20000] if sk == 'ema_mardm' else [0]
            rob_stick_cov = {so: 0 for so in seed_offsets}
            rob_sust_cov = {so: 0 for so in seed_offsets}

            for i, item in enumerate(rows):
                L = int(item['frames'])
                cat = item.get('category', 'other')
                joints = recover_from_ric(phys[i, :L])
                root_xz = joints[:, 0, [0, 2]].astype(np.float64) * 100.0
                tot_foot_frames += 2 * L

                # Marginal all-contact metrics (compatible with Phase 7)
                pot = ui.foot_potentials(b6, joints, samples=8, seed=734101 + int(item['panel_index']))
                res_m = ui.infer(pot, ui_cfg)
                st_m = np.zeros((2, 196, 7), np.float32)
                st_m[:, :L] = res_m['state'].astype(np.float32)
                pts_m = np.full((196, 2, 3, 3), np.nan, np.float32)
                pts_m[:L] = pot['mean_points'].transpose(1, 0, 2, 3).astype(np.float32)
                mm = compute_motion_metrics(st_m, pts_m, L)

                rs = float(np.linalg.norm(np.diff(joints[:, 0, [0, 2]], axis=0), axis=-1).mean() * 20.0 * 100.0)
                c_prob = res_m['state'][:, :L, 1:7].sum(-1)
                sw_list = []
                for side, ai in [(0, 7), (1, 8)]:
                    sw = c_prob[side, :-1] < 0.5
                    if sw.any():
                        sw_list.append(float(np.linalg.norm(np.diff(joints[:, ai, [0, 2]], axis=0), axis=-1)[sw].mean() * 20.0 * 100.0))

                # Coherent B6 sticking/sliding/airborne
                m_stick_f = 0
                m_sust_f = 0
                m_slide_f = 0
                m_air_f = 0
                m_stick_eps = []
                for so in seed_offsets:
                    stp, lvp, _, pts_c = infer_coherent_paths_and_points(
                        b6, ui, joints, ui_cfg, seed=734101 + so + int(item['panel_index'])
                    )
                    s_f = int(np.isin(stp, [1, 3, 5]).sum())
                    rob_stick_cov[so] += s_f
                    sust_f_so = 0
                    eps_so = []
                    for side in range(2):
                        for lm, a, b in coherent_episodes_for_states(stp[side], lvp[side], PAD_STICK, TOE_STICK):
                            if b - a >= 30:
                                sust_f_so += (b - a)
                            if so == 0 and b - a >= 2:
                                st_ep = episode_trajectory_stats(
                                    pts_c[a:b, side, lm][:, [0, 2]].astype(np.float64) * 100.0,
                                    root_xz[a:b],
                                )
                                st_ep['category'] = cat
                                eps_so.append(st_ep)
                    rob_sust_cov[so] += sust_f_so
                    if so == 0:
                        m_stick_f = s_f
                        m_sust_f = sust_f_so
                        m_slide_f = int(np.isin(stp, [2, 4, 6]).sum())
                        m_air_f = int((stp == 0).sum())
                        m_stick_eps = eps_so

                tot_stick_frames += m_stick_f
                tot_sust_frames += m_sust_f
                tot_slide_frames += m_slide_f
                tot_air_frames += m_air_f
                stick_eps_all.extend(m_stick_eps)

                geom_m = geometric_stability_metrics(joints)
                row = {
                    'panel_index': int(item['panel_index']),
                    'motion_id': item['motion_id'],
                    'category': cat,
                    'length': L,
                    'sticking_coverage': float(m_stick_f / (2 * L)),
                    'sustained_sticking_ge15s_frac': float(m_sust_f / (2 * L)),
                    'sliding_coverage': float(m_slide_f / (2 * L)),
                    'airborne_coverage': float(m_air_f / (2 * L)),
                    'n_sticking_episodes': len(m_stick_eps),
                    'stick_ep_duration_s': float(np.mean([e['duration_s'] for e in m_stick_eps])) if m_stick_eps else None,
                    'stick_net_disp_cm': float(np.mean([e['net_disp_cm'] for e in m_stick_eps])) if m_stick_eps else None,
                    'stick_fast_jitter_cm': float(np.mean([e['fast_jitter_rms_cm'] for e in m_stick_eps])) if m_stick_eps else None,
                    'all_contact_speed_cm_s': mm['contact_motion_speed_cm_s'],
                    'all_contact_jitter_cm': float(np.mean([e['fast_jitter_rms_cm'] for e in mm['episodes']])) if mm['episodes'] else None,
                    'root_speed_cm_s': rs,
                    'swing_speed_cm_s': float(np.mean(sw_list)) if sw_list else None,
                    **geom_m,
                }
                per_motion.append(row)

            per_motion_all[tag] = per_motion

            def agg_dur(sub):
                if not sub:
                    return {'n_episodes': 0}
                return {
                    'n_episodes': len(sub),
                    'mean_duration_s': float(np.mean([e['duration_s'] for e in sub])),
                    'mean_net_disp_cm': float(np.mean([e['net_disp_cm'] for e in sub])),
                    'mean_path_cm': float(np.mean([e['path_cm'] for e in sub])),
                    'mean_fast_jitter_rms_cm': float(np.mean([e['fast_jitter_rms_cm'] for e in sub])),
                }

            durs = [e['duration_s'] for e in stick_eps_all]
            summaries[tag] = {
                'step': int(ck['total_it']),
                'quality': quality,
                'primary_outcomes': {
                    'overall_sticking_coverage': float(tot_stick_frames / tot_foot_frames),
                    'sustained_sticking_ge15s_frac': float(tot_sust_frames / tot_foot_frames),
                    'sliding_coverage': float(tot_slide_frames / tot_foot_frames),
                    'airborne_coverage': float(tot_air_frames / tot_foot_frames),
                },
                'posterior_sampling_robustness': {
                    str(so): {
                        'sticking_coverage': float(rob_stick_cov[so] / tot_foot_frames),
                        'sustained_sticking_ge15s_frac': float(rob_sust_cov[so] / tot_foot_frames),
                    }
                    for so in seed_offsets
                },
                'sticking_duration_dist': {
                    'n_episodes_ge2': len(stick_eps_all),
                    'mean_s': float(np.mean(durs)) if durs else 0.0,
                    'median_s': float(np.median(durs)) if durs else 0.0,
                    'p90_s': float(np.percentile(durs, 90)) if durs else 0.0,
                },
                'sticking_by_duration': {
                    'short_lt_0.5s': agg_dur([e for e in stick_eps_all if e['n'] < 10]),
                    'medium_0.5_to_1.5s': agg_dur([e for e in stick_eps_all if 10 <= e['n'] < 30]),
                    'long_ge_1.5s': agg_dur([e for e in stick_eps_all if e['n'] >= 30]),
                },
                'motion_means': {
                    cat_lbl: {
                        k: float(np.mean([r[k] for r in per_motion if (cat_lbl == 'overall' or r['category'] == cat_lbl) and r[k] is not None]))
                        for k in [
                            'sticking_coverage', 'sustained_sticking_ge15s_frac', 'sliding_coverage', 'airborne_coverage',
                            'all_contact_speed_cm_s', 'all_contact_jitter_cm', 'root_speed_cm_s', 'swing_speed_cm_s',
                            'geom_min_foot_speed_cm_s', 'geom_frac_lt_5cm_s', 'geom_frac_lt_10cm_s',
                            'geom_win15_quieter_ankle_exc_cm', 'geom_full_ankle_exc_cm',
                        ]
                        if any((cat_lbl == 'overall' or r['category'] == cat_lbl) and r[k] is not None for r in per_motion)
                    }
                    for cat_lbl in ['overall', 'walking', 'stationary']
                },
            }
            print(f'Evaluated {tag} ({time.time()-t0:.1f}s)', flush=True)

    # Paired source-motion-cluster bootstrap CIs (including motions with zero sticking episodes)
    ci_keys = [
        'sticking_coverage', 'sustained_sticking_ge15s_frac', 'sliding_coverage',
        'all_contact_speed_cm_s', 'all_contact_jitter_cm', 'root_speed_cm_s', 'swing_speed_cm_s',
        'geom_min_foot_speed_cm_s', 'geom_frac_lt_5cm_s', 'geom_win15_quieter_ankle_exc_cm', 'geom_full_ankle_exc_cm',
    ]
    paired_cis = {}
    for comp_name, ta, tb in [
        ('Q_ema_minus_P_ema', 'Q_103000_ema_mardm', 'P_103000_ema_mardm'),
        ('Q_raw_minus_P_raw', 'Q_103000_mardm', 'P_103000_mardm'),
        ('Q_ema_minus_C101k_ema', 'Q_103000_ema_mardm', 'C_101000_ema_mardm'),
        ('P_ema_minus_C101k_ema', 'P_103000_ema_mardm', 'C_101000_ema_mardm'),
    ]:
        paired_cis[comp_name] = {}
        for cat_lbl, cf in [('overall', None), ('walking', 'walking'), ('stationary', 'stationary')]:
            paired_cis[comp_name][cat_lbl] = {
                k: paired_cluster_bootstrap(per_motion_all[ta], per_motion_all[tb], k, cat_filter=cf)
                for k in ci_keys
            }

    (OUT_DIR / 'phase9_eval_summary.json').write_text(json.dumps({
        'summaries': summaries,
        'paired_cluster_bootstrap': paired_cis,
        'runtime_s': float(time.time() - t0),
    }, indent=2) + '\n')
    (OUT_DIR / 'phase9_per_motion.json').write_text(json.dumps(per_motion_all, indent=2) + '\n')
    print(f'Saved phase9_eval_summary.json and phase9_per_motion.json ({time.time()-t0:.1f}s)')


if __name__ == '__main__':
    main()
