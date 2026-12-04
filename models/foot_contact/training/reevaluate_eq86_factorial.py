"""Paired common-noise re-evaluation of saved P0--P3 Eq. (86) checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.foot_contact.manuscript_posterior import ManuscriptContactPosterior
from models.foot_contact.source.geometry import load_support_geometry
from models.foot_contact.training.fit_manuscript_posterior import (
    evaluate, feature_stats, init_markov_from_weak, load_rows,
)
from models.foot_contact.training.diagnose_eq86_factorial import evaluate_panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-run', default='/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd')
    ap.add_argument('--output', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--repeats', type=int, default=5)
    args = ap.parse_args()
    source = Path(args.source_run)
    root_out = Path(args.output)
    root_out.mkdir(parents=True, exist_ok=False)
    source_manifest = json.loads((source/'manifest.json').read_text())
    ids_train, ids_val = source_manifest['train_ids'], source_manifest['validation_ids']
    data_root = Path(source_manifest['data_root'])
    train_rows, _ = load_rows(data_root, ids_train)
    val_rows, _ = load_rows(data_root, ids_val)
    cache = torch.load(source/'text_features.pt', map_location='cpu', weights_only=False)
    embeddings = {cid: emb for cid, emb in zip(cache['clip_ids'], cache['embeddings'])}
    fm, fs = feature_stats(train_rows)
    geo = load_support_geometry()
    am = torch.tensor([geo[s]['mean'] for s in ('left', 'right')])
    ac = torch.tensor([geo[s]['covariance'] for s in ('left', 'right')])
    device = torch.device(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    torch.cuda.set_device(device)
    torch.manual_seed(int(source_manifest['seed']))
    model = ManuscriptContactPosterior(fm, fs, am, ac).to(device)
    init_markov_from_weak(model, train_rows, data_root, am, device)
    baseline = {}
    all_records = []
    checkpoints = {'init': None}
    for arm, folder in [('P0', source.parent/'eq86_factorial_20261204/arms_corrected/P0'),
                        ('P1', source.parent/'eq86_factorial_20261204/arms_remaining/P1'),
                        ('P2', source.parent/'eq86_factorial_20261204/arms_remaining/P2'),
                        ('P3', source.parent/'eq86_factorial_20261204/arms_remaining/P3')]:
        checkpoints[arm] = {step: folder/f'posterior_update_{step:02d}.pt'
                            for step in (1, 8, 16, 32, 64)}
    out = {'protocol': {'fixed_validation_ids': ids_val, 'paired_noise_repeats': args.repeats,
                        'geometry_draws_per_repeat': 4, 'same_seed_across_arm_and_checkpoint': True,
                        'seed_base': int(source_manifest['seed']) + 10000}, 'results': {}}
    for repeat in range(args.repeats):
        eval_seed = int(source_manifest['seed']) + 10000 + repeat
        # The initialization is the fixed anatomical q and p plus training-only
        # Markov count initialization; it is identical for all arms.
        model = ManuscriptContactPosterior(fm, fs, am, ac).to(device)
        init_markov_from_weak(model, train_rows, data_root, am, device)
        baseline.setdefault('init', []).append(evaluate_panel(
            model, val_rows, embeddings, 16, device, 10.0, eval_seed))
        for arm in ('P0', 'P1', 'P2', 'P3'):
            omega = 0.0 if arm in ('P2', 'P3') else 10.0
            for step, checkpoint in checkpoints[arm].items():
                obj = torch.load(checkpoint, map_location='cpu', weights_only=True)
                model.load_state_dict(obj['state_dict'], strict=True)
                result = evaluate_panel(model, val_rows, embeddings, 16, device, omega, eval_seed)
                out['results'].setdefault(arm, {}).setdefault(str(step), []).append(result)
        del model
    out['results']['init'] = {'0': baseline['init']}
    # Preserve all replicate-level values and add simple mean/range summaries.
    for arm, steps in list(out['results'].items()):
        for step, reps in list(steps.items()):
            if not isinstance(reps, list):
                continue
            numeric_keys = [k for k, v in reps[0].items() if isinstance(v, (float, int))]
            summary = {}
            for key in numeric_keys:
                values = [float(r[key]) for r in reps]
                summary[key] = {'mean': float(np.mean(values)), 'sd_across_noise_repeats': float(np.std(values, ddof=1)) if len(values)>1 else 0.,
                                'min': min(values), 'max': max(values)}
            summary['state_occupancy_mean'] = np.mean([r['state_occupancy'] for r in reps], axis=0).tolist()
            summary['expected_state_segment_duration_frames_mean'] = np.mean(
                [r['expected_state_segment_duration_frames'] for r in reps], axis=0).tolist()
            summary['posterior_geometry_mean_mean'] = np.mean([r['posterior_geometry_mean'] for r in reps], axis=0).tolist()
            summary['population_geometry_mean_mean'] = np.mean([r['population_geometry_mean'] for r in reps], axis=0).tolist()
            summary['posterior_geometry_sd_mean'] = np.mean([r['posterior_geometry_sd_mean'] for r in reps], axis=0).tolist()
            summary['population_geometry_sd_mean'] = np.mean([r['population_geometry_sd_mean'] for r in reps], axis=0).tolist()
            summary['tolerance_scales_mean'] = {k: float(np.mean([r['tolerance_scales'][k] for r in reps]))
                                                for k in reps[0]['tolerance_scales']}
            summary['replicates'] = reps
            out['results'][arm][step] = summary
    (root_out/'paired_noise_re_evaluation.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps({'status':'complete','output':str(root_out/'paired_noise_re_evaluation.json'),
                      'repeats':args.repeats,'gpu':torch.cuda.get_device_name(device)}),flush=True)


if __name__ == '__main__':
    main()
