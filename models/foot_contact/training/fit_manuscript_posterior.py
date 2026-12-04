"""Fit and validate the separate authoritative fixed-floor Scheme 2 posterior.

Never loads or writes the recovered B6 teacher. The default run is bounded to
512 official HumanML3D train clips and 128 official validation clips.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import clip
import numpy as np
import torch
from torch.nn import functional as F

from models.foot_contact.manuscript_posterior import (
    ManuscriptContactPosterior, exact_edge_marginals, weak_contact_states,
)
from models.foot_contact.source.geometry import load_support_geometry
from models.foot_contact.training.dataset import collate


def captions_for(data_root: Path, clip_id: str) -> list[str]:
    path = data_root / 'texts' / f'{clip_id}.txt'
    if not path.exists():
        raise FileNotFoundError(f'missing HumanML3D captions for {clip_id}: {path}')
    captions = []
    for line in path.read_text().splitlines():
        fields = line.split('#')
        if fields and fields[0].strip():
            captions.append(fields[0].strip())
    return captions


def select_ids(data_root: Path, split: str, count: int, seed: int):
    ids = [x.strip() for x in (data_root / f'{split}.txt').read_text().splitlines() if x.strip()]
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    valid = []
    for clip_id in ids:
        path = data_root / 'new_joints' / f'{clip_id}.npy'
        if path.exists():
            a = np.load(path, mmap_mode='r')
            if a.ndim == 3 and a.shape[1:] == (22, 3) and len(a) >= 4:
                valid.append(clip_id)
        if len(valid) >= count:
            break
    if len(valid) != count:
        raise RuntimeError(f'{split}: requested {count} valid clips, found {len(valid)}')
    return valid


def load_rows(data_root: Path, ids: list[str]):
    from models.foot_contact.source.geometry import FOOT_JOINTS
    rows, captions = [], []
    for cid in ids:
        joints = np.load(data_root / 'new_joints' / f'{cid}.npy').astype(np.float32)
        caption = captions_for(data_root, cid)[0]
        captions.append(caption)
        for side_id, (side, (ankle, toe)) in enumerate(FOOT_JOINTS.items()):
            rows.append({'clip': cid, 'side': side, 'side_id': side_id,
                         'ankle': joints[:, ankle], 'toe': joints[:, toe], 'caption': caption})
    return rows, captions


def batch_rows(rows, indices, text_embeddings, device):
    selected = [rows[i] for i in indices]
    b = collate(selected, device=device)
    b['text'] = torch.stack([text_embeddings[r['clip']] for r in selected]).to(device)
    return b


def feature_stats(rows):
    # Construct the exact T x 15 inputs in Sec. 8.3, only on valid frames.
    values = []
    from models.foot_contact.source.model import foot_frame, FPS
    for row in rows:
        ankle = torch.from_numpy(row['ankle'])
        toe = torch.from_numpy(row['toe'])
        d, n, _, pitch = foot_frame(ankle[None], toe[None])
        v = torch.zeros_like(ankle[:, [0, 2]])
        v[1:] = FPS * (ankle[1:, :][:, [0, 2]] - ankle[:-1, :][:, [0, 2]])
        f = torch.cat((ankle, toe, d[0], n[0], pitch[0], v), -1)
        values.append(f)
    flat = torch.cat(values)
    return flat.mean(0), flat.std(0).clamp_min(1e-4)


def encode_captions(captions: list[str], device: str):
    model, _ = clip.load('ViT-B/32', device=device, jit=False)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    result = {}
    with torch.no_grad():
        for start in range(0, len(captions), 64):
            part = captions[start:start + 64]
            tokens = clip.tokenize(part, truncate=True).to(device)
            vectors = model.encode_text(tokens).float()
            for text, vector in zip(part, vectors):
                result[text] = vector.cpu()
    del model
    # Dataset captions can repeat; key by motion after encoding unique captions.
    return result


def init_markov_from_weak(model, rows, data_root, anatomical_mean, device):
    init_count = torch.ones(7, dtype=torch.float64)
    trans_count = torch.ones(7, 7, dtype=torch.float64)
    category_counts = {}
    for row in rows:
        points = np.load(data_root / 'new_joints' / f"{row['clip']}.npy").astype(np.float32)
        from models.foot_contact.source.geometry import FOOT_JOINTS
        ai, ti = FOOT_JOINTS[row['side']]
        batch_ankle = torch.from_numpy(points[:, ai])[None].to(device)
        batch_toe = torch.from_numpy(points[:, ti])[None].to(device)
        lengths = torch.tensor([len(points)], device=device)
        side = row['side_id']
        geom = anatomical_mean[side:side+1].to(device)
        path = weak_contact_states(batch_ankle, batch_toe, lengths, geom)[0].cpu()
        init_count[path[0]] += 1
        for a, b in zip(path[:-1], path[1:]): trans_count[a, b] += 1
        category_counts[str(row['clip'])] = torch.bincount(path, minlength=7).tolist()
    model.contact_prior.init_head.weight.data.zero_()
    model.contact_prior.edge_head.weight.data.zero_()
    model.contact_prior.init_head.bias.data.copy_(init_count.log().float())
    model.contact_prior.edge_head.bias.data.copy_(trans_count.log().float().reshape(-1))
    return {'initial_counts_plus_one': init_count.tolist(),
            'transition_counts_plus_one': trans_count.tolist(),
            'per_foot_path_counts': category_counts}


def hash_file(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def evaluate(model, rows, embeddings, batch_size, device, geometry_samples=4, weak=False):
    model.eval()
    metric_sums = {'neg_logz': 0., 'geometry_kl': 0., 'weak_nll': 0.}
    state_counts = torch.zeros(7, dtype=torch.float64)
    edge_counts = torch.zeros(7, 7, dtype=torch.float64)
    transition_denominator = 0
    geometry_means, geometry_sds = [], []
    count = 0
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            ix = list(range(start, min(start + batch_size, len(rows))))
            batch = batch_rows(rows, ix, embeddings, device)
            weak_path = weak_contact_states(batch['ankle'], batch['toe'], batch['lengths'],
                                            model.geometry_population.anatomical_mean[batch['sides']])
            loss, details = model.posterior_terms(batch['ankle'], batch['toe'], batch['lengths'],
                                                  batch['sides'], batch['text'], weak_path, geometry_samples)
            for k in metric_sums:
                # Details are per-foot sequence vectors. Sum examples here and
                # divide once by the total number of rows below. Averaging each
                # mini-batch and dividing by the total count applies batch-size
                # normalization twice (and used to under-report these metrics
                # by a factor of 16 for the saved 16-foot batches).
                metric_sums[k] += float(details[k].sum())
            gamma_total = torch.zeros(len(ix), batch['ankle'].shape[1], 7, device=device)
            xi_total = torch.zeros(len(ix), max(0, batch['ankle'].shape[1]-1), 7, 7, device=device)
            for n in range(geometry_samples):
                frame, edge_ll = model.compatibility(batch['ankle'], batch['toe'], details['geometry'][n], batch['lengths'])
                init, edge = model.contact_prior(batch['text'], details['geometry'][n], batch['sides'], batch['ankle'].shape[1])
                gamma, xi = exact_edge_marginals(init, frame, edge + edge_ll, batch['lengths'])
                gamma_total += gamma / geometry_samples
                xi_total += xi / geometry_samples
            valid = torch.arange(gamma_total.shape[1], device=device)[None] < batch['lengths'][:, None]
            state_counts += (gamma_total * valid[..., None]).sum((0,1)).cpu().double()
            valid_steps = torch.arange(xi_total.shape[1], device=device)[None] + 1 < batch['lengths'][:, None]
            edge_counts += (xi_total * valid_steps[..., None, None]).sum((0,1)).cpu().double()
            transition_denominator += int(valid_steps.sum())
            geometry_means.append(details['q_mu'].cpu())
            geometry_sds.append(torch.diagonal(details['q_chol'] @ details['q_chol'].transpose(-1, -2), dim1=-2, dim2=-1).sqrt().cpu())
            count += len(ix)
    result = {k: v / max(1, count) for k, v in metric_sums.items()}
    qmu = torch.cat(geometry_means); qsd = torch.cat(geometry_sds)
    result['geometry_mean_mean'] = qmu.mean(0).tolist()
    result['geometry_sd_mean'] = qsd.mean(0).tolist()
    result['state_occupancy'] = (state_counts / state_counts.sum().clamp_min(1)).tolist()
    result['transition_matrix'] = (edge_counts / edge_counts.sum(1, keepdim=True).clamp_min(1e-12)).tolist()
    result['transition_rate_per_frame'] = float((edge_counts.sum() - edge_counts.diag().sum()) / max(1, transition_denominator))
    result['tolerance_scales'] = {k: float(v.detach().cpu()) for k, v in model.scales().items()}
    result['air_to_contact_separation'] = result['tolerance_scales']['air_height_mean'] / result['tolerance_scales']['contact_height_sd']
    result['finite'] = all(np.isfinite(v) for v in result['tolerance_scales'].values()) and torch.isfinite(qmu).all().item()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', default='/disk4/jaehoon/HumanML3D')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=20261204)
    parser.add_argument('--train-clips', type=int, default=512)
    parser.add_argument('--validation-clips', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-feet', type=int, default=16)
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args(argv)
    root, run = Path(args.dataset_root), Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable; refusing CPU fallback')
        torch.cuda.set_device(device)
    train_ids = select_ids(root, 'train', args.train_clips, args.seed)
    val_ids = select_ids(root, 'val', args.validation_clips, args.seed + 1)
    train_rows, train_captions = load_rows(root, train_ids)
    val_rows, val_captions = load_rows(root, val_ids)
    feature_mean, feature_sd = feature_stats(train_rows)
    geometry = load_support_geometry()
    anatomical_mean = torch.tensor([geometry[s]['mean'] for s in ('left', 'right')])
    anatomical_cov = torch.tensor([geometry[s]['covariance'] for s in ('left', 'right')])

    # Frozen MARDM text encoder; cache only the selected official train/validation captions.
    unique_captions = list(dict.fromkeys(train_captions + val_captions))
    caption_vectors = encode_captions(unique_captions, str(device))
    text_by_clip = {cid: caption_vectors[caption] for cid, caption in zip(train_ids + val_ids, train_captions + val_captions)}
    model = ManuscriptContactPosterior(feature_mean, feature_sd, anatomical_mean, anatomical_cov).to(device)
    weak_manifest = init_markov_from_weak(model, train_rows, root, anatomical_mean, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    manifest = {
        'method': 'authoritative Eq86 Scheme2 posterior fit; separate from recovered B6 teacher',
        'seed': args.seed, 'train_split': 'HumanML3D/train.txt', 'validation_split': 'HumanML3D/val.txt',
        'train_ids': train_ids, 'validation_ids': val_ids, 'train_caption_sha256': hashlib.sha256('\n'.join(train_captions).encode()).hexdigest(),
        'validation_caption_sha256': hashlib.sha256('\n'.join(val_captions).encode()).hexdigest(),
        'split_file_sha256': {'train': hash_file(root/'train.txt'), 'val': hash_file(root/'val.txt')},
        'data_root': str(root), 'text_encoder': 'OpenAI CLIP ViT-B/32 frozen, 512D, L2-normalized',
        'geometry_draws': 4, 'omega_weak': 10., 'weak_h_threshold_m': .025, 'weak_v_threshold_m_s': .12,
        'initial_count_smoothing': 1, 'max_epochs': args.epochs, 'batch_feet': args.batch_feet,
        'learning_rate': 2e-4, 'optimizer': 'AdamW(weight_decay=1e-4)', 'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'anatomical_geometry': geometry, 'weak_train_counts': weak_manifest,
        'validation_weak_thresholds': {'h_m': .025, 'v_m_s': .12,
                                       'construction': 'diagnostic only; never used to initialize/fine-tune model'},
    }
    (run/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    first_run = run.parent / 'posterior_smoke'
    if first_run.exists() and args.train_clips == 8:
        old = first_run / 'manifest.json'
        if old.exists():
            note = json.loads(old.read_text())
            note['scientific_status'] = 'pipeline smoke only; prior count initialization included held-out validation weak labels; do not use as fitted result'
            old.write_text(json.dumps(note, indent=2)+'\n')
    torch.save({'clip_ids': train_ids + val_ids, 'captions': train_captions + val_captions,
                'embeddings': torch.stack([caption_vectors[c] for c in train_captions + val_captions])}, run/'text_features.pt')

    val_before = evaluate(model, val_rows, text_by_clip, args.batch_feet, device)
    history = [{'epoch': 0, 'validation': val_before}]
    step = 0
    epochs = min(args.epochs, 1) if args.smoke_only else args.epochs
    row_rng = np.random.default_rng(args.seed)
    for epoch in range(epochs):
        order = row_rng.permutation(len(train_rows)).tolist()
        model.train()
        losses = []
        for start in range(0, len(order), args.batch_feet):
            ix = order[start:start + args.batch_feet]
            batch = batch_rows(train_rows, ix, text_by_clip, device)
            weak_path = weak_contact_states(batch['ankle'], batch['toe'], batch['lengths'],
                                            model.geometry_population.anatomical_mean[batch['sides']])
            loss, details = model.posterior_terms(batch['ankle'], batch['toe'], batch['lengths'],
                                                  batch['sides'], batch['text'], weak_path, geometry_draws=4)
            if not torch.isfinite(loss): raise FloatingPointError(f'non-finite posterior loss at update {step}')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step(); step += 1; losses.append(float(loss.detach()))
        validation = evaluate(model, val_rows, text_by_clip, args.batch_feet, device)
        if not validation['finite']: raise FloatingPointError(f'non-finite validation at epoch {epoch+1}')
        history.append({'epoch': epoch + 1, 'updates': step, 'train_loss': float(np.mean(losses)), 'validation': validation})
        torch.save({'state_dict': model.state_dict(), 'epoch': epoch + 1, 'updates': step,
                    'manifest_sha256': hash_file(run/'manifest.json')}, run/'posterior_latest.pt')
        (run/'history.json').write_text(json.dumps(history, indent=2)+'\n')
        print(json.dumps(history[-1]), flush=True)
    print(json.dumps({'run_dir': str(run), 'updates': step, 'validation_before': val_before,
                      'validation_after': history[-1]['validation']}), flush=True)


if __name__ == '__main__':
    main()
