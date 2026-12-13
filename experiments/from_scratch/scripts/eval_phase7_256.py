#!/usr/bin/env python3
"""Phase 7: Full 256-item development panel evaluation (physics + T2M quality + duration strata + paired CIs)."""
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
)

AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_PATH = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
SUBSET64_PATH = ROOT / 'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
REF_NPZ = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase7_pilot'
GEN_DIR = OUT_DIR / 'generations'
DEVICE_ID = 2

MODELS_TO_EVAL = {
    'init_96000': Path('/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/update096000.tar'),
    'A_101000': Path('/disk2/janine/endpoint_recon_preflight/arm_A_96500/latest.tar'),
    'B_101000': Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar'),
    'C_101000': Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'),
}


def text_tensors(rows, glove, device):
    we, po, lens = [], [], []
    for r in rows:
        tok = ['sos/OTHER'] + r['tokens'][:20] + ['eos/OTHER']
        lens.append(len(tok))
        tok += ['unk/OTHER'] * (22 - len(tok))
        a, b = [], []
        for t in tok:
            x, y = glove[t]
            a.append(x[None])
            b.append(y[None])
        we.append(np.concatenate(a))
        po.append(np.concatenate(b))
    return (
        torch.tensor(np.stack(we), dtype=torch.float32, device=device),
        torch.tensor(np.stack(po), dtype=torch.float32, device=device),
        torch.tensor(lens, dtype=torch.long, device=device),
    )


def paired_bootstrap_ci(rows_a, rows_b, key, cat_filter=None, n_boot=4000, seed=20481208):
    """Common-valid-pair bootstrap CI clustered by motion_id, plus missingness counts."""
    pairs = []
    n_total = 0
    miss_a = 0
    miss_b = 0
    for ra, rb in zip(rows_a, rows_b):
        if cat_filter is not None and ra['category'] != cat_filter:
            continue
        if cat_filter == '__flat__' and ra['category'] == 'other':
            continue
        n_total += 1
        va, vb = ra.get(key), rb.get(key)
        valid_a = va is not None and np.isfinite(va)
        valid_b = vb is not None and np.isfinite(vb)
        if not valid_a:
            miss_a += 1
        if not valid_b:
            miss_b += 1
        if valid_a and valid_b:
            pairs.append((ra['motion_id'], float(va) - float(vb), float(va), float(vb)))
    if not pairs:
        return {'n_total': n_total, 'n_common_valid': 0, 'miss_a': miss_a, 'miss_b': miss_b}
    ids = sorted({m for m, _, _, _ in pairs})
    by_id = {m: [d for mid, d, _, _ in pairs if mid == m] for m in ids}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        chosen = rng.choice(ids, len(ids), replace=True)
        vals = [d for m in chosen for d in by_id[m]]
        boots.append(np.mean(vals))
    return {
        'mean_a_common': float(np.mean([va for _, _, va, _ in pairs])),
        'mean_b_common': float(np.mean([vb for _, _, _, vb in pairs])),
        'mean_delta': float(np.mean([d for _, d, _, _ in pairs])),
        'ci95': np.percentile(boots, [2.5, 97.5]).tolist(),
        'n_total': n_total,
        'n_common_valid': len(pairs),
        'n_clusters': len(ids),
        'miss_a': miss_a,
        'miss_b': miss_b,
    }


def duration_strata_summary(ep_list):
    strata = {
        'short_lt_0.5s': [e for e in ep_list if e['duration_s'] < 0.5],
        'medium_0.5_to_1.5s': [e for e in ep_list if 0.5 <= e['duration_s'] < 1.5],
        'long_ge_1.5s': [e for e in ep_list if e['duration_s'] >= 1.5],
    }
    total_dur = max(sum(e['duration_s'] for e in ep_list), 1e-9)
    out = {}
    for name, eps in strata.items():
        if not eps:
            out[name] = {'n_episodes': 0}
            continue
        out[name] = {
            'n_episodes': len(eps),
            'contact_time_share': float(sum(e['duration_s'] for e in eps) / total_dur),
            'mean_duration_s': float(np.mean([e['duration_s'] for e in eps])),
            'mean_net_disp_cm': float(np.mean([e['net_disp_cm'] for e in eps])),
            'mean_fast_jitter_rms_cm': float(np.mean([e['fast_jitter_rms_cm'] for e in eps])),
            'mean_speed_cm_s': float(np.mean([e['mean_speed_cm_s'] for e in eps])),
        }
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(f'cuda:{DEVICE_ID}')
    torch.cuda.set_device(DEVICE_ID)

    panel_obj = json.loads(PANEL_PATH.read_text())
    rows = panel_obj['items']
    subset64_idx = {int(r['panel_index']) for r in json.loads(SUBSET64_PATH.read_text())}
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

    spec = importlib.util.spec_from_file_location(
        'ui_ev7', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
    )
    ui = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ui
    spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_eval7', arm='unrestricted')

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

            # Generate in batches of 64 with matched fixed seed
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

            # T2M quality metrics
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

            per_motion = []
            ep_all = []
            for i, item in enumerate(rows):
                L = int(item['frames'])
                cat = item.get('category', 'other')
                flat_eligible = (cat != 'other')
                joints = recover_from_ric(phys[i, :L])
                pot = ui.foot_potentials(b6, joints, samples=8, seed=734101 + int(item['panel_index']))
                res = ui.infer(pot, ui_cfg)
                st = np.zeros((2, 196, 7), np.float32)
                st[:, :L] = res['state'].astype(np.float32)
                pts = np.full((196, 2, 3, 3), np.nan, np.float32)
                pts[:L] = pot['mean_points'].transpose(1, 0, 2, 3).astype(np.float32)

                mm = compute_motion_metrics(st, pts, L)
                eps = mm['episodes']
                ep_all.extend(eps)

                rs = float(np.linalg.norm(np.diff(joints[:, 0, [0, 2]], axis=0), axis=-1).mean() * 20.0 * 100.0)
                c_prob = res['state'][:, :L, 1:7].sum(-1)
                sw_list = []
                for side, ai in [(0, 7), (1, 8)]:
                    sw = c_prob[side, :-1] < 0.5
                    if sw.any():
                        sw_list.append(float(np.linalg.norm(np.diff(joints[:, ai, [0, 2]], axis=0), axis=-1)[sw].mean() * 20.0 * 100.0))

                # Inferred sole penetration vs joint-center penetration
                sole_pen = np.maximum(-pts[:L, :, :, 1], 0.0) * 1000.0
                j_all_pen = np.maximum(-joints[:, :, 1], 0.0) * 1000.0
                j_foot_pen = np.maximum(-joints[:, [7, 8, 10, 11], 1], 0.0) * 1000.0

                row = {
                    'panel_index': int(item['panel_index']),
                    'in_subset64': int(item['panel_index']) in subset64_idx,
                    'motion_id': item['motion_id'],
                    'category': cat,
                    'length': L,
                    'coverage_fraction': mm['coverage_fraction'],
                    'contact_motion_speed_cm_s': mm['contact_motion_speed_cm_s'],
                    'flat_floating_mm': mm['fixed_floor_positive_separation_mm'] if flat_eligible else None,
                    'sole_pen_gt1mm': float((sole_pen > 1.0).mean()),
                    'sole_pen_gt5mm': float((sole_pen > 5.0).mean()),
                    'sole_pen_mean_mm': float(sole_pen.mean()),
                    'joint_all_pen_gt1mm': float((j_all_pen > 1.0).mean()),
                    'joint_foot_pen_gt1mm': float((j_foot_pen > 1.0).mean()),
                    'joint_foot_pen_mean_mm': float(j_foot_pen.mean()),
                    'root_speed_cm_s': rs,
                    'swing_speed_cm_s': float(np.mean(sw_list)) if sw_list else None,
                    'ep_duration_s': float(np.mean([e['duration_s'] for e in eps])) if eps else None,
                    'ep_net_disp_cm': float(np.mean([e['net_disp_cm'] for e in eps])) if eps else None,
                    'ep_slow_speed_cm_s': float(np.mean([e['slow_speed_cm_s'] for e in eps])) if eps else None,
                    'ep_fast_jitter_rms_cm': float(np.mean([e['fast_jitter_rms_cm'] for e in eps])) if eps else None,
                    'ep_accel_cm_s2': float(np.mean([e['accel_cm_s2'] for e in eps if e['accel_cm_s2'] is not None])) if any(e['accel_cm_s2'] is not None for e in eps) else None,
                }
                per_motion.append(row)

            per_motion_all[tag] = per_motion
            metric_keys = [
                'coverage_fraction', 'contact_motion_speed_cm_s', 'ep_duration_s',
                'ep_net_disp_cm', 'ep_slow_speed_cm_s', 'ep_fast_jitter_rms_cm', 'ep_accel_cm_s2',
                'root_speed_cm_s', 'swing_speed_cm_s', 'flat_floating_mm',
                'sole_pen_gt1mm', 'sole_pen_gt5mm', 'sole_pen_mean_mm',
                'joint_all_pen_gt1mm', 'joint_foot_pen_gt1mm', 'joint_foot_pen_mean_mm',
            ]
            overall_means = {}
            missing_counts = {}
            for k in metric_keys:
                vals = [r[k] for r in per_motion if r[k] is not None and np.isfinite(r[k])]
                overall_means[k] = float(np.mean(vals)) if vals else None
                missing_counts[k] = len(per_motion) - len(vals)

            by_cat = {}
            for cat in ['walking', 'stationary']:
                cr = [r for r in per_motion if r['category'] == cat]
                by_cat[cat] = {
                    k: float(np.mean([r[k] for r in cr if r[k] is not None and np.isfinite(r[k])]))
                    for k in metric_keys if any(r[k] is not None for r in cr)
                }

            sub64_rows = [r for r in per_motion if r['in_subset64']]
            sub64_means = {
                k: float(np.mean([r[k] for r in sub64_rows if r[k] is not None and np.isfinite(r[k])]))
                for k in ['coverage_fraction', 'contact_motion_speed_cm_s', 'ep_duration_s', 'ep_net_disp_cm', 'ep_fast_jitter_rms_cm', 'ep_accel_cm_s2', 'root_speed_cm_s', 'swing_speed_cm_s']
            }

            summaries[tag] = {
                'step': int(ck['total_it']),
                'quality': quality,
                'overall_256_means': overall_means,
                'missing_counts_256': missing_counts,
                'by_category_256': by_cat,
                'duration_strata_256': duration_strata_summary(ep_all),
                'subset64_means': sub64_means,
            }
            print(f"{tag}: FID={quality['fid']:.3f} R1={quality['r_precision_top1_top2_top3'][0]:.3f} spd={overall_means['contact_motion_speed_cm_s']:.2f} jit={overall_means['ep_fast_jitter_rms_cm']:.3f} disp={overall_means['ep_net_disp_cm']:.2f}", flush=True)

    # Paired motion-ID cluster bootstrap CIs on 256 panel (common-valid pairs)
    comparisons = {}
    ci_keys = ['contact_motion_speed_cm_s', 'ep_fast_jitter_rms_cm', 'ep_net_disp_cm', 'ep_slow_speed_cm_s', 'ep_accel_cm_s2', 'root_speed_cm_s', 'swing_speed_cm_s', 'flat_floating_mm', 'sole_pen_gt1mm']
    for sk in ['mardm', 'ema_mardm']:
        for pair_name, a_tag, b_tag in [
            (f'C_minus_B_{sk}', f'C_101000_{sk}', f'B_101000_{sk}'),
            (f'C_minus_A_{sk}', f'C_101000_{sk}', f'A_101000_{sk}'),
            (f'B_minus_A_{sk}', f'B_101000_{sk}', f'A_101000_{sk}'),
        ]:
            # Some evaluation calls contain only a reference model or a new
            # milestone naming scheme. Skip unavailable historical pairs.
            if a_tag not in per_motion_all or b_tag not in per_motion_all:
                continue
            comparisons[pair_name] = {
                cat_lbl: {
                    k: paired_bootstrap_ci(
                        per_motion_all[a_tag], per_motion_all[b_tag], k,
                        cat_filter=(None if cat_lbl == 'overall' else ('__flat__' if k == 'flat_floating_mm' and cat_lbl == 'overall' else cat_lbl)),
                    )
                    for k in ci_keys
                }
                for cat_lbl in ['overall', 'walking', 'stationary']
            }

    (OUT_DIR / 'phase7_eval_summary.json').write_text(json.dumps({'summaries': summaries, 'paired_bootstrap': comparisons, 'runtime_s': time.time() - t0}, indent=2) + '\n')
    (OUT_DIR / 'phase7_per_motion.json').write_text(json.dumps(per_motion_all, indent=2) + '\n')
    print('Saved phase7_eval_summary.json and phase7_per_motion.json')


if __name__ == '__main__':
    main()
