#!/usr/bin/env python3
"""Phase 6: Comprehensive evaluation (physics + T2M quality + paired bootstrap CIs) on 64-item dev panel."""
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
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
SUBSET_PATH = ROOT / 'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
REF_NPZ = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
OUT_DIR = ROOT / 'experiments/from_scratch/diagnostics/phase6_extension'
GEN_DIR = OUT_DIR / 'generations'
DEVICE_INDEX = 2
EVAL_SEED = 3407

MODELS_TO_EVAL = {
    'init_96000': Path('/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/update096000.tar'),
    'A_98000': Path('/disk2/janine/endpoint_recon_preflight/arm_A_96500/latest.tar'),
    'B_98000': Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar'),
    'C_98000': Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'),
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
    """Paired bootstrap CI for mean(rows_a[key] - rows_b[key]) clustered by motion_id."""
    pairs = []
    for ra, rb in zip(rows_a, rows_b):
        if cat_filter is not None and ra['category'] != cat_filter:
            continue
        va, vb = ra.get(key), rb.get(key)
        if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb):
            pairs.append((ra['motion_id'], float(va) - float(vb)))
    if not pairs:
        return None
    ids = sorted({m for m, _ in pairs})
    by_id = {m: [d for mid, d in pairs if mid == m] for m in ids}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        chosen = rng.choice(ids, len(ids), replace=True)
        vals = [d for m in chosen for d in by_id[m]]
        boots.append(np.mean(vals))
    return {
        'mean_delta': float(np.mean([d for _, d in pairs])),
        'ci95': np.percentile(boots, [2.5, 97.5]).tolist(),
        'n_items': len(pairs),
    }


def stable_psd_frechet(mu1, sigma1, mu2, sigma2):
    """PSD-safe Fréchet distance for small development panels.

    The legacy sqrtm(sigma1 @ sigma2) can produce large imaginary components
    for nearly singular 64-sample covariances. The equivalent symmetric form
    sqrt(C1) C2 sqrt(C1) is eigendecomposed after symmetrization and roundoff
    negative eigenvalues are clipped to zero.
    """
    s1 = (np.asarray(sigma1, dtype=np.float64) + np.asarray(sigma1, dtype=np.float64).T) * 0.5
    s2 = (np.asarray(sigma2, dtype=np.float64) + np.asarray(sigma2, dtype=np.float64).T) * 0.5
    e1, v1 = np.linalg.eigh(s1)
    sqrt1 = (v1 * np.sqrt(np.clip(e1, 0.0, None))) @ v1.T
    middle = sqrt1 @ s2 @ sqrt1
    middle = (middle + middle.T) * 0.5
    em = np.linalg.eigvalsh(middle)
    trace_sqrt = np.sqrt(np.clip(em, 0.0, None)).sum()
    diff = np.asarray(mu1, dtype=np.float64) - np.asarray(mu2, dtype=np.float64)
    value = diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * trace_sqrt
    return float(max(value, 0.0))

def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(f'cuda:{DEVICE_INDEX}')
    torch.cuda.set_device(DEVICE_INDEX)

    subset = json.loads(SUBSET_PATH.read_text())
    panel_indices = np.array([int(r['panel_index']) for r in subset], dtype=np.int64)
    mean, std = np.load(DATA_ROOT / 'Mean.npy'), np.load(DATA_ROOT / 'Std.npy')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')

    refz = np.load(REF_NPZ, allow_pickle=False)
    ref_eval_64 = refz['normalized_motions'][panel_indices]

    # T2M quality evaluator
    orig_build = evaluators.build_evaluators
    def build_patched(*a, **kw):
        a = list(a)
        a[-2] = '/disk1/jaehoon/MARDM/checkpoints'
        return orig_build(*a, **kw)
    evaluators.build_evaluators = build_patched
    ev = evaluators.Evaluators('t2m', device)
    glove = GloVe('/home/sogang/jaehoon/MARDM/glove', 'our_vab')

    # Reference embeddings on 64-item subset
    ref_embs = []
    with torch.no_grad():
        for start in range(0, len(subset), 8):
            batch = sorted(subset[start : start + 8], key=lambda r: len(r['tokens']) + 2, reverse=True)
            ix = np.array([subset.index(r) for r in batch])
            words, pos, cl = text_tensors(batch, glove, device)
            L_t = torch.tensor([r['frames'] for r in batch], device=device)
            txt = [r['caption'] for r in batch]
            (_, er), _ = ev.get_co_embeddings(words, pos, cl, txt, torch.from_numpy(ref_eval_64[ix]).to(device), L_t)
            ref_embs.append(er.cpu().numpy())
    ref_emb_all = np.concatenate(ref_embs, axis=0)
    rm, rc = calculate_activation_statistics(ref_emb_all)

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)
    mardm = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', diffmlps_predict_xstart=True).to(device)

    spec = importlib.util.spec_from_file_location(
        'ui_ev6', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
    )
    ui = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ui
    spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
    b6.requires_grad_(False)
    ui_cfg = ui.Config(name='b6_eval6', arm='unrestricted')

    caps = [r['caption'] for r in subset]
    lengths = [int(r['frames']) for r in subset]
    m_lens = torch.tensor([L // 4 for L in lengths], device=device, dtype=torch.long)

    summaries = {}
    per_motion_all = {}

    for arm_name, ck_path in MODELS_TO_EVAL.items():
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        for sk in ['mardm', 'ema_mardm']:
            tag = f'{arm_name}_{sk}'
            mardm.load_state_dict(ck[sk], strict=False)
            mardm.eval()
            torch.manual_seed(EVAL_SEED)
            torch.cuda.manual_seed_all(EVAL_SEED)
            with torch.no_grad():
                latents = mardm.generate(caps, m_lens, timesteps=18, cond_scale=4.5, temperature=1.0, hard_pseudo_reorder=False)
                train_norm = ae.decode(latents).cpu().numpy()  # [64, 196, 67]
            phys = train_norm * std + mean
            eval_norm = np.zeros_like(train_norm)
            for i, L in enumerate(lengths):
                eval_norm[i, :L] = (phys[i, :L] - eval_mean) / eval_std

            np.savez_compressed(
                GEN_DIR / f'{tag}.npz',
                normalized_motions=eval_norm.astype(np.float32),
                train_normalized_motions=train_norm.astype(np.float32),
                lengths=np.array(lengths, dtype=np.int32),
                captions=np.array(caps),
                motion_ids=np.array([r['motion_id'] for r in subset]),
                panel_indices=panel_indices,
            )

            # T2M quality metrics
            gen_embs, r_prec, match_d, clip_a = [], [], [], []
            with torch.no_grad():
                for start in range(0, len(subset), 8):
                    batch = sorted(subset[start : start + 8], key=lambda r: len(r['tokens']) + 2, reverse=True)
                    ix = np.array([subset.index(r) for r in batch])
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
            random.seed(EVAL_SEED); np.random.seed(EVAL_SEED)
            quality = {
                'fid': stable_psd_frechet(rm, rc, gm, gc),
                'r_precision_top1_top2_top3': np.concatenate(r_prec).mean(0).tolist(),
                'matching_distance': float(np.concatenate(match_d).mean()),
                'diversity': float(calculate_diversity(gen_emb_all, 30)),
                'clip_alignment': float(np.mean(clip_a)),
            }

            # B6 physical metrics per motion
            per_motion = []
            ep_all = []
            for i, item in enumerate(subset):
                L = int(item['frames'])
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
                pen = np.maximum(-pts[:L, :, :, 1], 0.0) * 1000.0

                row = {
                    'panel_index': int(item['panel_index']),
                    'motion_id': item['motion_id'],
                    'category': item['category'],
                    'length': L,
                    'coverage_fraction': mm['coverage_fraction'],
                    'contact_motion_speed_cm_s': mm['contact_motion_speed_cm_s'],
                    'fixed_floor_positive_separation_mm': mm['fixed_floor_positive_separation_mm'],
                    'penetration_gt1mm': float((pen > 1.0).mean()),
                    'penetration_gt5mm': float((pen > 5.0).mean()),
                    'penetration_mean_mm': float(pen.mean()),
                    'root_speed_cm_s': rs,
                    'swing_speed_cm_s': float(np.mean(sw_list)) if sw_list else None,
                    'ep_duration_s': float(np.mean([e['duration_s'] for e in eps])) if eps else None,
                    'ep_net_disp_cm': float(np.mean([e['net_disp_cm'] for e in eps])) if eps else None,
                    'ep_fast_jitter_rms_cm': float(np.mean([e['fast_jitter_rms_cm'] for e in eps])) if eps else None,
                    'ep_accel_cm_s2': float(np.mean([e['accel_cm_s2'] for e in eps if e['accel_cm_s2'] is not None])) if any(e['accel_cm_s2'] is not None for e in eps) else None,
                }
                per_motion.append(row)

            per_motion_all[tag] = per_motion
            by_cat = {}
            for cat in ['walking', 'stationary']:
                cr = [r for r in per_motion if r['category'] == cat]
                by_cat[cat] = {
                    k: float(np.nanmean([r[k] for r in cr if r[k] is not None]))
                    for k in ['coverage_fraction', 'contact_motion_speed_cm_s', 'ep_duration_s', 'ep_net_disp_cm', 'ep_fast_jitter_rms_cm', 'ep_accel_cm_s2', 'root_speed_cm_s', 'swing_speed_cm_s', 'fixed_floor_positive_separation_mm', 'penetration_gt1mm']
                }
            summaries[tag] = {
                'step': int(ck['total_it']),
                'quality': quality,
                'overall_motion_means': {
                    k: float(np.nanmean([r[k] for r in per_motion if r[k] is not None]))
                    for k in ['coverage_fraction', 'contact_motion_speed_cm_s', 'ep_duration_s', 'ep_net_disp_cm', 'ep_fast_jitter_rms_cm', 'ep_accel_cm_s2', 'root_speed_cm_s', 'swing_speed_cm_s', 'fixed_floor_positive_separation_mm', 'penetration_gt1mm', 'penetration_gt5mm', 'penetration_mean_mm']
                },
                'by_category': by_cat,
            }
            print(f"{tag}: FID={quality['fid']:.3f} R1={quality['r_precision_top1_top2_top3'][0]:.3f} speed={summaries[tag]['overall_motion_means']['contact_motion_speed_cm_s']:.2f} jitter={summaries[tag]['overall_motion_means']['ep_fast_jitter_rms_cm']:.3f}", flush=True)

    # Paired bootstrap CIs against the common continuation checkpoint.
    comparisons = {}
    for sk in ['mardm', 'ema_mardm']:
        baseline_tag = f'baseline_101000_{sk}'
        b_tag = baseline_tag
        for model_name in MODELS_TO_EVAL:
            if model_name == 'baseline_101000':
                continue
            a_tag = f'{model_name}_{sk}'
            pair_name = f'{model_name}_minus_baseline_{sk}'
            comparisons[pair_name] = {
                cat_lbl: {
                    k: paired_bootstrap_ci(per_motion_all[a_tag], per_motion_all[b_tag], k, cat_filter=(None if cat_lbl == 'overall' else cat_lbl))
                    for k in ['contact_motion_speed_cm_s', 'ep_fast_jitter_rms_cm', 'ep_net_disp_cm', 'ep_accel_cm_s2', 'root_speed_cm_s', 'swing_speed_cm_s']
                }
                for cat_lbl in ['overall', 'walking', 'stationary']
            }

    (OUT_DIR / 'phase6_eval_summary.json').write_text(json.dumps({'summaries': summaries, 'paired_bootstrap': comparisons, 'runtime_s': time.time() - t0}, indent=2) + '\n')
    (OUT_DIR / 'phase6_per_motion.json').write_text(json.dumps(per_motion_all, indent=2) + '\n')
    print('Saved phase6_eval_summary.json and phase6_per_motion.json')


if __name__ == '__main__':
    main()
