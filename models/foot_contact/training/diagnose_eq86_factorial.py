"""Matched P0--P3 diagnostic for the Eq. (86) geometry/contact posterior.

This runner is deliberately bounded to the exact saved 512/128 train/validation
manifest and 64 updates. It never reads the HumanML3D test split.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import clip
import numpy as np
import torch

from models.foot_contact.manuscript_posterior import (
    ManuscriptContactPosterior, exact_edge_marginals, weak_contact_states,
)
from models.foot_contact.source.geometry import load_support_geometry, FOOT_JOINTS
from models.foot_contact.source.model import support_point_positions
from models.foot_contact.training.dataset import collate
from models.foot_contact.training.fit_manuscript_posterior import (
    batch_rows, captions_for, feature_stats, hash_file, init_markov_from_weak,
    load_rows, select_ids,
)


BASE_RUN = Path('/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd')
CHECKPOINTS = (1, 8, 16, 32, 64)
ARMS = {
    'P0': {'train_geometry_population': True, 'omega_weak': 10.0},
    'P1': {'train_geometry_population': False, 'omega_weak': 10.0},
    'P2': {'train_geometry_population': True, 'omega_weak': 0.0},
    'P3': {'train_geometry_population': False, 'omega_weak': 0.0},
}
GROUP_PREFIXES = {
    'geometry_transformer': ('geometry_encoder.encoder.', 'geometry_encoder.input_projection.',
                             'geometry_encoder.side_embedding.'),
    'posterior_mean_head': ('geometry_encoder.mean_head.',),
    'posterior_covariance_head': ('geometry_encoder.chol_head.',),
    'text_geometry_population': ('geometry_population.',),
    'contact_chain_prior': ('contact_prior.',),
    'physical_tolerances': ('raw_air_mean', 'raw_air_sd', 'raw_contact_sd',
                            'raw_flat_pitch_sd', 'other_pitch_mean', 'raw_other_pitch_sd',
                            'raw_stick_sd', 'raw_slide_increment', 'raw_free_increment'),
}


def parameters_by_group(model):
    named = dict(model.named_parameters())
    return {group: [(name, p) for name, p in named.items() if p.requires_grad and
                    any(name.startswith(prefix) for prefix in prefixes)]
            for group, prefixes in GROUP_PREFIXES.items()}


def group_flat(grads, params):
    pieces = []
    for g, p in zip(grads, params):
        if g is None:
            pieces.append(torch.zeros_like(p).reshape(-1))
        else:
            pieces.append(g.detach().reshape(-1))
    return torch.cat(pieces) if pieces else torch.empty(0)


def gradient_diagnostic(loss, terms, model):
    groups = parameters_by_group(model)
    out = {}
    names = ('neg_logz', 'geometry_kl', 'weak_nll')
    for group, named in groups.items():
        params = [p for _, p in named]
        if not params:
            out[group] = {'parameter_count': 0,
                          'term_gradient_norms_preclip': {name: 0.0 for name in names},
                          'pairwise_gradient_cosines': {f'{a}__{b}': None for i, a in enumerate(names)
                                                        for b in names[i + 1:]}}
            continue
        per_term = {}
        vectors = {}
        for term in names:
            scalar = terms[term].mean()
            grads = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)
            vector = group_flat(grads, params)
            vectors[term] = vector
            per_term[term] = float(vector.norm().detach().cpu())
        cosines = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                va, vb = vectors[a], vectors[b]
                denom = va.norm() * vb.norm()
                cosines[f'{a}__{b}'] = float((torch.dot(va, vb) / denom.clamp_min(1e-30)).detach().cpu())
        out[group] = {'parameter_count': sum(p.numel() for p in params),
                      'term_gradient_norms_preclip': per_term,
                      'pairwise_gradient_cosines': cosines}
    return out


def module_delta(before, after, model):
    named = dict(model.named_parameters())
    result = {}
    for group, members in parameters_by_group(model).items():
        vals = [after[n].detach() - before[n] for n, _ in members]
        result[group] = float(torch.sqrt(sum(v.square().sum() for v in vals)).cpu()) if vals else 0.0
    result['total'] = float(torch.sqrt(sum((after[n].detach() - before[n]).square().sum()
                                           for n in named)).cpu())
    return result


def geometry_order_mask(g):
    # g is (...,6), ordered (a_h,b_h,a_p,b_p,a_r,b_r).
    return ((g[..., 0] < g[..., 2]) & (g[..., 2] < g[..., 4]) &
            (g[..., 1] < g[..., 3]) & (g[..., 3] < g[..., 5]))


@torch.no_grad()
def evaluate_panel(model, rows, embeddings, batch_size, device, omega, eval_seed):
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(int(eval_seed))
    metric_sums = {'neg_logz': 0.0, 'geometry_kl': 0.0, 'weak_nll': 0.0}
    state_counts = torch.zeros(7, dtype=torch.float64)
    edge_counts = torch.zeros(7, 7, dtype=torch.float64)
    starts = torch.zeros(7, dtype=torch.float64)
    qmeans, pmeans, qcovdiag, pcovdiag = [], [], [], []
    q_valid, p_valid, q_count, p_count = 0, 0, 0, 0
    air_num = air_den = air_sq = 0.0
    count = transitions = 0
    for start in range(0, len(rows), batch_size):
        ix = list(range(start, min(start + batch_size, len(rows))))
        batch = batch_rows(rows, ix, embeddings, device)
        path = weak_contact_states(batch['ankle'], batch['toe'], batch['lengths'],
                                   model.geometry_population.anatomical_mean[batch['sides']])
        _, details = model.posterior_terms(batch['ankle'], batch['toe'], batch['lengths'],
                                            batch['sides'], batch['text'], path, 4,
                                            omega_weak=omega, generator=gen)
        for key in metric_sums:
            metric_sums[key] += float(details[key].sum().cpu())
        bsz, frames = batch['ankle'].shape[:2]
        gamma_total = torch.zeros(bsz, frames, 7, device=device)
        xi_total = torch.zeros(bsz, max(0, frames - 1), 7, 7, device=device)
        for n in range(details['geometry'].shape[0]):
            frame, edge_ll = model.compatibility(batch['ankle'], batch['toe'],
                                                  details['geometry'][n], batch['lengths'])
            init, edge = model.contact_prior(batch['text'], details['geometry'][n],
                                              batch['sides'], frames)
            gamma, xi = exact_edge_marginals(init, frame, edge + edge_ll, batch['lengths'])
            gamma_total += gamma / details['geometry'].shape[0]
            xi_total += xi / details['geometry'].shape[0]
            points = support_point_positions(batch['ankle'], batch['toe'], details['geometry'][n])
            height = points[..., 1, 1]  # pad height, matching airborne emission
            valid = torch.arange(frames, device=device)[None] < batch['lengths'][:, None]
            responsibility = gamma[..., 0] * valid
            air_num += float((responsibility * height).sum().cpu())
            air_sq += float((responsibility * height.square()).sum().cpu())
            air_den += float(responsibility.sum().cpu())
        valid = torch.arange(frames, device=device)[None] < batch['lengths'][:, None]
        state_counts += (gamma_total * valid[..., None]).sum((0, 1)).cpu().double()
        valid_edge = torch.arange(max(0, frames - 1), device=device)[None] + 1 < batch['lengths'][:, None]
        if frames > 1:
            edge_counts += (xi_total * valid_edge[..., None, None]).sum((0, 1)).cpu().double()
            transitions += int(valid_edge.sum())
        starts += (gamma_total[:, 0] * 1.0).sum(0).cpu().double()
        if frames > 1:
            incoming = xi_total.sum(-2) - xi_total.diagonal(dim1=-2, dim2=-1)
            starts += (incoming.clamp_min(0) * valid_edge[..., None]).sum((0, 1)).cpu().double()
        qmeans.append(details['q_mu'].cpu())
        pmeans.append(details['p_mu'].cpu())
        qc = details['q_chol'] @ details['q_chol'].transpose(-1, -2)
        pc = details['p_chol'] @ details['p_chol'].transpose(-1, -2)
        qcovdiag.append(qc.diagonal(dim1=-2, dim2=-1).sqrt().cpu())
        pcovdiag.append(pc.diagonal(dim1=-2, dim2=-1).sqrt().cpu())
        q_valid += int(geometry_order_mask(details['geometry']).sum().cpu())
        q_count += details['geometry'].numel() // 6
        p_noise = torch.randn(details['p_mu'].shape, device=device, generator=gen)
        p_sample = details['p_mu'] + torch.einsum('bij,bj->bi', details['p_chol'], p_noise)
        p_valid += int(geometry_order_mask(p_sample).sum().cpu())
        p_count += len(p_sample)
        count += len(ix)
    qmu, pmu = torch.cat(qmeans), torch.cat(pmeans)
    qsd, psd = torch.cat(qcovdiag), torch.cat(pcovdiag)
    occupancy = state_counts / state_counts.sum().clamp_min(1)
    expected_segments = starts.clamp_min(1e-12)
    mean_duration_frames = state_counts / expected_segments
    scales = {k: float(v.detach().cpu()) for k, v in model.scales().items()}
    air_mu = air_num / max(air_den, 1e-12)
    air_sd = max(0.0, air_sq / max(air_den, 1e-12) - air_mu * air_mu) ** 0.5
    return {
        'n_foot_sequences': count,
        'neg_logz': metric_sums['neg_logz'] / max(1, count),
        'geometry_kl': metric_sums['geometry_kl'] / max(1, count),
        'weak_path_nll': metric_sums['weak_nll'] / max(1, count),
        'weighted_weak_path_nll': omega * metric_sums['weak_nll'] / max(1, count),
        'combined_objective': (metric_sums['neg_logz'] + metric_sums['geometry_kl'] +
                               omega * metric_sums['weak_nll']) / max(1, count),
        'posterior_geometry_mean': qmu.mean(0).tolist(),
        'population_geometry_mean': pmu.mean(0).tolist(),
        'posterior_geometry_sd_mean': qsd.mean(0).tolist(),
        'population_geometry_sd_mean': psd.mean(0).tolist(),
        'posterior_mean_order_valid_fraction': float(geometry_order_mask(qmu).float().mean()),
        'population_mean_order_valid_fraction': float(geometry_order_mask(pmu).float().mean()),
        'posterior_sample_order_valid_fraction': q_valid / max(1, q_count),
        'population_sample_order_valid_fraction': p_valid / max(1, p_count),
        'posterior_mean_rms_shift_geometry_coefficients': float(torch.linalg.vector_norm(
            qmu - model.geometry_encoder.anatomical_mean[torch.tensor([r['side_id'] for r in rows], device='cpu')].cpu(), dim=-1).mean()),
        'state_occupancy': occupancy.tolist(),
        'expected_state_segment_duration_frames': mean_duration_frames.tolist(),
        'transition_rate_per_frame': float((edge_counts.sum() - edge_counts.diag().sum()) / max(1, transitions)),
        'tolerance_scales': scales,
        'air_to_contact_separation': scales['air_height_mean'] / scales['contact_height_sd'],
        'eq45_airborne_responsibility_mle_candidate': {'weighted_mean_pad_height_m': air_mu,
                                                        'weighted_sd_pad_height_m': air_sd,
                                                        'airborne_responsibility_mass': air_den},
        'finite': bool(torch.isfinite(qmu).all() and torch.isfinite(pmu).all() and
                       np.isfinite(list(scales.values())).all()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--arms', default='P0,P1,P2,P3')
    ap.add_argument('--expected-init-tolerance', type=float, default=5e-4)
    args = ap.parse_args(argv)
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=False)
    source_manifest = json.loads((BASE_RUN / 'manifest.json').read_text())
    seed = int(source_manifest['seed'])
    train_ids = source_manifest['train_ids']
    val_ids = source_manifest['validation_ids']
    data_root = Path(source_manifest['data_root'])
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    device = torch.device(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; refusing CPU fallback')
    torch.cuda.set_device(device)

    # Load exactly the selected IDs, never enumerating or opening the test split.
    train_rows, train_captions = load_rows(data_root, train_ids)
    val_rows, val_captions = load_rows(data_root, val_ids)
    feature_mean, feature_sd = feature_stats(train_rows)
    geometry = load_support_geometry()
    anatomical_mean = torch.tensor([geometry[s]['mean'] for s in ('left', 'right')])
    anatomical_cov = torch.tensor([geometry[s]['covariance'] for s in ('left', 'right')])

    # Reproduce CLIP construction RNG consumption, then use the exact saved vectors.
    clip_model, _ = clip.load('ViT-B/32', device=str(device), jit=False)
    del clip_model
    cache = torch.load(BASE_RUN / 'text_features.pt', map_location='cpu', weights_only=False)
    embeddings = {cid: emb for cid, emb in zip(cache['clip_ids'], cache['embeddings'])}
    if list(cache['clip_ids']) != train_ids + val_ids:
        raise RuntimeError('saved feature cache IDs do not exactly match the fixed source manifest')
    model = ManuscriptContactPosterior(feature_mean, feature_sd, anatomical_mean,
                                       anatomical_cov).to(device)
    weak_manifest = init_markov_from_weak(model, train_rows, data_root, anatomical_mean, device)
    init_state = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    initial = evaluate_panel(model, val_rows, embeddings, 16, device, 10.0, seed + 10000)
    # Archived original validation used the global generator. Recreate that call
    # separately below, after resetting RNG to the exact post-CLIP/model state.
    # Matching scalar values is required before the four arms are accepted.
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    # Reconstruct RNG through original operation sequence a second time.
    # (CLIP model construction is repeated intentionally for exact RNG position.)
    clip_model, _ = clip.load('ViT-B/32', device=str(device), jit=False)
    del clip_model
    model = ManuscriptContactPosterior(feature_mean, feature_sd, anatomical_mean,
                                       anatomical_cov).to(device)
    init_markov_from_weak(model, train_rows, data_root, anatomical_mean, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    from models.foot_contact.training.fit_manuscript_posterior import evaluate
    val_before = evaluate(model, val_rows, embeddings, 16, device)
    archived = json.loads((BASE_RUN / 'history.json').read_text())[0]['validation']
    match = {k: {'reproduced': float(val_before[k]), 'archived': float(archived[k]),
                 'abs_difference': abs(float(val_before[k]) - float(archived[k]))}
             for k in ('neg_logz', 'geometry_kl')}
    match['weak_nll'] = {'reproduced_correct_paired_batch': float(val_before['weak_nll']),
                         'archived_pairwise_batch_bug_invalid': float(archived['weak_nll']),
                         'comparison_valid': False}
    max_diff = max(match[k]['abs_difference'] for k in ('neg_logz', 'geometry_kl'))
    if max_diff > args.expected_init_tolerance:
        (run / 'initialization_check.json').write_text(json.dumps({'status': 'mismatch',
            'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(device),
            'max_abs_difference': max_diff, 'comparison': match}, indent=2) + '\n')
        raise RuntimeError(f'P0 exact initialization validation mismatch ({max_diff:.6g}); arms withheld')

    common_rng_cpu = torch.get_rng_state()
    common_rng_cuda = torch.cuda.get_rng_state(device)
    row_order = np.random.default_rng(seed).permutation(len(train_rows)).tolist()
    manifest = {
        'method': 'matched Eq. (86) P0-P3 64-update factorial; no test split access',
        'source_run': str(BASE_RUN), 'source_checkpoint_sha256': hash_file(BASE_RUN/'posterior_latest.pt'),
        'source_manifest_sha256': hash_file(BASE_RUN/'manifest.json'),
        'seed': seed, 'train_ids': train_ids, 'validation_ids': val_ids,
        'train_caption_sha256': source_manifest['train_caption_sha256'],
        'validation_caption_sha256': source_manifest['validation_caption_sha256'],
        'split_file_sha256': source_manifest['split_file_sha256'],
        'train_row_order_sha256': hashlib.sha256(np.asarray(row_order, dtype=np.int64).tobytes()).hexdigest(),
        'feature_cache_sha256': hash_file(BASE_RUN/'text_features.pt'),
        'initialization_validation_match': match, 'initialization_max_abs_difference': max_diff,
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(device),
        'geometry_draws': 4, 'batch_feet': 16, 'learning_rate': 2e-4,
        'optimizer': 'AdamW(weight_decay=1e-4)', 'max_global_gradient_norm': 5.0,
        'checkpoints_at_updates': list(CHECKPOINTS), 'initialization_weak_counts_sha256': hashlib.sha256(
            json.dumps(weak_manifest, sort_keys=True).encode()).hexdigest(),
        'arms': ARMS, 'evaluation_noise': 'dedicated matched CUDA generator per evaluation checkpoint; training RNG preserved',
        'validation_only': True,
    }
    (run / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (run / 'initialization_check.json').write_text(json.dumps({'status': 'matched',
        'comparison': match, 'metrics': initial}, indent=2) + '\n')
    if args.check_only:
        print(json.dumps({'status': 'matched', 'comparison': match, 'gpu': manifest['gpu']}), flush=True)
        return

    # The initial evaluate() above consumes precisely the same RNG as the original
    # run. Capture this post-evaluation state as the shared arm initialization.
    init_state = copy.deepcopy(model.state_dict())
    training_rng_cpu = torch.get_rng_state()
    training_rng_cuda = torch.cuda.get_rng_state(device)
    all_results = {}
    selected_arms = [name.strip() for name in args.arms.split(',') if name.strip()]
    if not selected_arms or any(name not in ARMS for name in selected_arms):
        raise ValueError(f'--arms must be a comma-separated subset of {list(ARMS)}')
    for arm_name in selected_arms:
        spec = ARMS[arm_name]
        model.load_state_dict(init_state)
        for p in model.geometry_population.parameters():
            p.requires_grad_(spec['train_geometry_population'])
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=2e-4, weight_decay=1e-4)
        torch.set_rng_state(training_rng_cpu)
        torch.cuda.set_rng_state(training_rng_cuda, device)
        model.train()
        arm_dir = run / arm_name
        arm_dir.mkdir()
        history = []
        per_example = []
        step = 0
        for start in range(0, len(row_order), 16):
            ix = row_order[start:start + 16]
            batch = batch_rows(train_rows, ix, embeddings, device)
            path = weak_contact_states(batch['ankle'], batch['toe'], batch['lengths'],
                                       model.geometry_population.anatomical_mean[batch['sides']])
            optimizer.zero_grad(set_to_none=True)
            loss, terms = model.posterior_terms(batch['ankle'], batch['toe'], batch['lengths'],
                                                 batch['sides'], batch['text'], path, 4,
                                                 omega_weak=spec['omega_weak'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{arm_name}: non-finite loss at update {step+1}')
            # Capture the complete first-update term decomposition before clipping.
            grad_info = gradient_diagnostic(loss, terms, model) if step in (0, 7) else None
            for i, row_index in enumerate(ix):
                per_example.append({'update': step + 1, 'clip': batch['clips'][i],
                    'side': batch['side_names'][i], 'length': int(batch['lengths'][i]),
                    'neg_logz': float(terms['neg_logz'][i].detach().cpu()),
                    'geometry_kl': float(terms['geometry_kl'][i].detach().cpu()),
                    'weak_path_nll': float(terms['weak_nll'][i].detach().cpu()),
                    'weighted_weak_path_nll': spec['omega_weak'] * float(terms['weak_nll'][i].detach().cpu()),
                    'objective': float(terms['loss_per_foot'][i].detach().cpu())})
            loss.backward()
            before = {n: p.detach().clone() for n, p in model.named_parameters()}
            preclip_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 5.0).detach().cpu())
            clip_scale = min(1.0, 5.0 / max(preclip_norm, 1e-30))
            optimizer.step()
            after = {n: p.detach() for n, p in model.named_parameters()}
            step += 1
            if grad_info is not None:
                weights = {'neg_logz': 1.0, 'geometry_kl': 1.0, 'weak_nll': spec['omega_weak']}
                grad_info['objective_weighted_term_gradient_norms_preclip'] = {
                    group: {term: norm * weights[term] for term, norm in
                            values['term_gradient_norms_preclip'].items()}
                    for group, values in grad_info.items() if group in GROUP_PREFIXES}
                grad_info['global_preclip_norm'] = preclip_norm
                grad_info['global_clip_scale'] = clip_scale
                grad_info['effective_parameter_delta_after_clip_and_adamw'] = module_delta(before, after, model)
                grad_info['update'] = step
                (arm_dir / f'gradient_update_{step:02d}.json').write_text(json.dumps(grad_info, indent=2)+'\n')
            # Per-example loss vectors are compact; retain all 64x16 rows for outlier audit.
            if step in CHECKPOINTS:
                eval_result = evaluate_panel(model, val_rows, embeddings, 16, device,
                                             spec['omega_weak'], seed + 10000)
                archived_rng_eval = None
                if arm_name == 'P0' and step == 64:
                    from models.foot_contact.training.fit_manuscript_posterior import evaluate
                    archived_rng_eval = evaluate(model, val_rows, embeddings, 16, device)
                torch.save({'state_dict': model.state_dict(), 'update': step,
                            'arm': arm_name, 'source_manifest_sha256': hash_file(run/'manifest.json')},
                           arm_dir / f'posterior_update_{step:02d}.pt')
                record = {'update': step, 'train_objective_batch': float(loss.detach().cpu()),
                          'validation': eval_result}
                if archived_rng_eval is not None:
                    record['p0_original_rng_validation_reproduction'] = archived_rng_eval
                history.append(record)
                (arm_dir / 'history.json').write_text(json.dumps(history, indent=2)+'\n')
                print(json.dumps({'arm': arm_name, 'update': step, 'objective': float(loss.detach().cpu()),
                                  'val_measurement': eval_result['neg_logz'],
                                  'val_kl': eval_result['geometry_kl'],
                                  'val_weak_nll': eval_result['weak_path_nll'],
                                  'valid_q_samples': eval_result['posterior_sample_order_valid_fraction']}), flush=True)
        per_example.sort(key=lambda r: r['objective'], reverse=True)
        (arm_dir / 'per_example_losses.json').write_text(json.dumps({
            'n_rows': len(per_example), 'objective_quantiles': np.quantile(
                [r['objective'] for r in per_example], [0, .5, .9, .99, 1]).tolist(),
            'top_50': per_example[:50]}, indent=2)+'\n')
        all_results[arm_name] = history
    (run / 'summary.json').write_text(json.dumps(all_results, indent=2)+'\n')
    print(json.dumps({'status': 'completed', 'run_dir': str(run), 'arms': list(all_results)}), flush=True)


if __name__ == '__main__':
    main()
