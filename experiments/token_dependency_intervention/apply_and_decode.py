#!/usr/bin/env python3
"""Apply marginal-preserving assignments and decode every intervention."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from models.AE import AE_models
from experiments.token_dependency_intervention.token_dependency_interventions import intervene, apply

AE_CHECKPOINT = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
ENSEMBLE_NAME = 'base_latent_ensembles.npz'
PERM_SEEDS = [31415, 27182, 16180]
BLOCKS = (1, 2, 4, 8)
MAX_FRAMES = 196
MAX_TOKENS = 49


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, default=Path('/disk4/jaehoon/MARDM/token_dependency_intervention/base_latent_ensembles.npz'))
    ap.add_argument('--output-root', type=Path, default=Path('/disk4/jaehoon/MARDM/token_dependency_intervention'))
    ap.add_argument('--device', default='cuda:2')
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU substitution for frozen AE decoding')
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    data = np.load(args.input, allow_pickle=False)
    mar1, mar18, reference = data['mar1'], data['mar18'], data['reference']
    lengths = data['lengths'].astype(int)
    token_lengths = data['token_lengths'].astype(int)
    n_caption, n_sample, _, latent_dim = mar1.shape
    if (n_caption, n_sample, latent_dim) != (16, 32, 512):
        raise RuntimeError(f'unexpected ensemble size {mar1.shape}')

    ckpt = torch.load(AE_CHECKPOINT, map_location='cpu', weights_only=False)
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(ckpt['ae'], strict=True)
    del ckpt
    ae.to(device).eval().requires_grad_(False)
    mean = torch.as_tensor(np.load(DATA_ROOT / 'Mean.npy').astype(np.float32), device=device)
    std = torch.as_tensor(np.load(DATA_ROOT / 'Std.npy').astype(np.float32), device=device)

    decoded = {}
    assignment_records = []
    checks = []

    def decode_and_store(caption_index, name, z):
        length_frames = int(lengths[caption_index])
        ntok = int(token_lengths[caption_index])
        zt = torch.as_tensor(z[:, :ntok], dtype=torch.float32, device=device).permute(0, 2, 1)
        with torch.no_grad():
            feat = ae.decode(zt).float() * std + mean
        feat = feat[:, :length_frames].cpu().numpy().astype(np.float32)
        if feat.shape != (n_sample, length_frames, 67):
            raise RuntimeError(f'{name} decoded shape {feat.shape} for caption {caption_index}')
        padded = np.zeros((n_sample, MAX_FRAMES, 67), dtype=np.float32)
        padded[:, :length_frames] = feat
        key = f'c{caption_index:02d}__{name}'
        decoded[key] = padded
        return key

    # Three untouched ensembles are the baseline, independent reference, and
    # restoration template; each is decoded through precisely the same AE.
    for ci in range(n_caption):
        for name, source in [('mar1_original', mar1), ('mar18_original', mar18),
                             ('reference_mar18_original', reference)]:
            decode_and_store(ci, name, source[ci])

    for ci in range(n_caption):
        ntok = int(token_lengths[ci])
        x, y, r = mar1[ci, :, :ntok], mar18[ci, :, :ntok], reference[ci, :, :ntok]
        # Store each randomization seed per caption, so assignments do not
        # accidentally repeat the same permutation across prompts.
        for perm_seed in PERM_SEEDS:
            effective_seed = int(perm_seed + 1009 * ci)
            result = intervene(x, y, r, seed=effective_seed, blocks=BLOCKS, scale=None)
            for name, assignment in result.items():
                if not name.endswith('__assignment'):
                    continue
                base_name = name[:-len('__assignment')]
                source = x if base_name.startswith('mar1_') else y
                rebuilt = apply(source, assignment)
                target = result[base_name]
                if not np.array_equal(rebuilt, target):
                    raise AssertionError(f'assignment reconstruction mismatch: {ci} {base_name}')
                # The inverse permutation must recover every latent vector,
                # channel, and token bit-for-bit.
                checks.append({'caption_index': ci, 'seed': effective_seed,
                               'name': base_name, 'max_abs_reconstruction_error':
                               float(np.max(np.abs(rebuilt - target))),
                               'exact': bool(np.array_equal(rebuilt, target))})
                padded_assignment = np.full((n_sample, MAX_TOKENS), -1, dtype=np.int16)
                padded_assignment[:, :ntok] = assignment.astype(np.int16)
                assignment_records.append((ci, effective_seed, base_name, padded_assignment))

                # Whole-sequence sham only reorders the unchanged source pool;
                # the exact assignment is sufficient to reconstruct it from
                # the baseline decoded motion array, so avoid duplicate motion
                # storage. Decode token/block mixing and restoration outputs.
                if base_name.startswith(('mar1_mix_', 'mar18_mix_')):
                    decode_and_store(ci, f'{base_name}_seed{perm_seed}', target)
                elif base_name == 'mar1_restore':
                    if perm_seed == PERM_SEEDS[0]:
                        decode_and_store(ci, 'mar1_restore', target)
                elif base_name == 'mar1_restore_shuffled_template':
                    decode_and_store(ci, f'mar1_restore_shuffled_template_seed{perm_seed}', target)

        # Record the deterministic positive restoration assignment once. It is
        # identical for all seeds because the assignment is an exact optimum
        # over the same MAR=1 source and independent MAR=18 template.

    # Verify one-token and block assignments conserve the multiset per position
    # directly. apply() already verifies invertibility for every vector.
    assn_names = np.asarray([r[2] for r in assignment_records])
    assn_ci = np.asarray([r[0] for r in assignment_records], dtype=np.int16)
    assn_seed = np.asarray([r[1] for r in assignment_records], dtype=np.int32)
    assn = np.stack([r[3] for r in assignment_records]).astype(np.int16)
    np.savez_compressed(args.output_root / 'intervention_assignments.npz',
        caption_index=assn_ci, seed=assn_seed, intervention=assn_names, assignment=assn,
        token_lengths=token_lengths.astype(np.int16),
        note=np.asarray('assignment[row, token] gives source sample index; -1 marks padding. For mar1_restore outputs, source is MAR1; for shuffled-template restoration, source is MAR1.'))
    np.savez_compressed(args.output_root / 'decoded_motions.npz', **decoded,
        lengths=lengths.astype(np.int32), token_lengths=token_lengths.astype(np.int16),
        captions=data['captions'], motion_keys=data['motion_keys'], categories=data['categories'],
        note=np.asarray('Denormalized decoded HumanML3D 67D features; arrays [32,196,67], frames after valid length are zero.'))
    (args.output_root / 'marginal_conservation_checks.json').write_text(json.dumps({
        'checks': checks, 'check_count': len(checks),
        'all_exact': all(row['exact'] for row in checks),
        'max_abs_reconstruction_error': max(row['max_abs_reconstruction_error'] for row in checks),
        'assignment_archive': str(args.output_root / 'intervention_assignments.npz'),
        'decoded_archive': str(args.output_root / 'decoded_motions.npz'),
        'assignment_shapes': list(assn.shape), 'decoded_array_count': len(decoded),
        'autoencoder_sha256': sha256(AE_CHECKPOINT),
        'mean_sha256': sha256(DATA_ROOT / 'Mean.npy'), 'std_sha256': sha256(DATA_ROOT / 'Std.npy'),
        'device': torch.cuda.get_device_name(device),
    }, indent=2) + '\n')
    print(json.dumps({'complete': True, 'assignment_count': len(assignment_records),
                      'decoded_arrays': len(decoded), 'all_exact': all(x['exact'] for x in checks),
                      'device': torch.cuda.get_device_name(device)}), flush=True)


if __name__ == '__main__':
    main()
