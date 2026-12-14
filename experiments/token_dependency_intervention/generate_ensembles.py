#!/usr/bin/env python3
"""Generate independent 32-sample native MARDM latent ensembles."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import types
from pathlib import Path

import numpy as np
import torch

from models.AE import AE_models
from models.MARDM import MARDM_models

ROOT = Path(__file__).resolve().parent
PANEL = Path('/disk4/jaehoon/MARDM/temporal_diffusion_head/references/heldout_denoising_inputs.npz')
CHECKPOINT = Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar')
AE_CHECKPOINT = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
MAX_TOKENS = 49


def _cfg1_forward_with_mask(self, latents, cond_vector, padding_mask, cfg=1.0,
                            mask=None, force_mask=False, hard_pseudo_reorder=False,
                            contact=None):
    """Correct masked-token CFG=1 path; mirrors native conditional prediction."""
    if cfg != 1.0:
        raise ValueError('local shim is only valid at CFG=1')
    logits = self.forward(latents, cond_vector, padding_mask,
                          force_mask=force_mask, mask=(mask if hard_pseudo_reorder else None),
                          contact=contact)
    if mask is None:
        selected = logits.reshape(-1, logits.shape[-1])
        sampled = self.DiffMLPs.sample(selected, 1.0, 1.0)
        return sampled.reshape_as(logits)
    selected = logits[mask]
    sampled = self.DiffMLPs.sample(selected, 1.0, 1.0)
    completed = latents.clone()
    completed[mask] = sampled
    return completed


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-root', type=Path, default=Path('/disk4/jaehoon/MARDM/token_dependency_intervention'))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--samples', type=int, default=32)
    ap.add_argument('--base-seed', type=int, default=20261214)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU substitution for MARDM inference')
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    panel = np.load(PANEL, allow_pickle=False)
    selection = json.loads((ROOT / 'panel_selection.json').read_text())
    category_by_index = {i: category for category, indices in selection['categories'].items() for i in indices}
    indices = sorted(category_by_index)
    if len(indices) != 16:
        raise RuntimeError(f'expected 16 selected captions, got {len(indices)}')
    captions = panel['captions'][indices].tolist()
    lengths = panel['lengths'][indices].astype(np.int32)
    keys = panel['loader_keys'][indices].astype(str)
    token_lengths = lengths // 4

    ae_state = torch.load(AE_CHECKPOINT, map_location='cpu', weights_only=False)
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(ae_state['ae'], strict=True)
    ae.to(device).eval().requires_grad_(False)
    del ae_state

    model = MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width, cond_mode='text',
                                          use_kl=False, contact_conditioning=False)
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    if 'ema_mardm' not in state:
        raise RuntimeError(f'official checkpoint has no ema_mardm; keys={list(state)[:20]}')
    missing, unexpected = model.load_state_dict(state['ema_mardm'], strict=False)
    allowed_missing = [k for k in missing if k.startswith('clip_model.')]
    if unexpected or len(allowed_missing) != len(missing):
        raise RuntimeError(f'checkpoint mismatch: missing={missing[:20]}, unexpected={unexpected[:20]}')
    del state
    model.to(device).eval().requires_grad_(False)
    model.clip_model.eval().requires_grad_(False)
    # The repository's CFG=1 branch duplicates masks but not logits and then
    # reshapes against an assumed doubled batch. Keep the native MAR schedule
    # and diffusion sampler while using the mathematically correct conditional
    # path for only the selected tokens.
    model.forward_with_CFG = types.MethodType(_cfg1_forward_with_mask, model)

    ensembles = {}
    seeds = {}
    for condition_index, (name, mar) in enumerate((('mar1', 1), ('mar18', 18), ('reference', 18))):
        rows = np.zeros((len(indices), args.samples, MAX_TOKENS, ae.output_emb_width), dtype=np.float32)
        cond_seeds = []
        for i, (caption, length_tokens) in enumerate(zip(captions, token_lengths)):
            seed = int(args.base_seed + 1_000_003 * condition_index + 1_009 * i)
            cond_seeds.append(seed)
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                z = model.generate([caption] * args.samples,
                                   torch.full((args.samples,), int(length_tokens), dtype=torch.long, device=device),
                                   timesteps=mar, cond_scale=1.0, temperature=1.0)
            # [S,D,T] -> [S,T,D], preserving exact valid latent tokens.
            z = z.permute(0, 2, 1).float().cpu().numpy()
            if z.shape != (args.samples, int(length_tokens), ae.output_emb_width):
                raise RuntimeError(f'unexpected latent shape {z.shape} for caption {i}')
            rows[i, :, :int(length_tokens)] = z
            print(json.dumps({'condition': name, 'caption_index': i, 'mar': mar,
                              'samples': args.samples, 'tokens': int(length_tokens), 'seed': seed}), flush=True)
        ensembles[name] = rows
        seeds[name] = cond_seeds

    args.output_root.mkdir(parents=True, exist_ok=True)
    out = args.output_root / 'base_latent_ensembles.npz'
    np.savez_compressed(out,
        **ensembles,
        panel_indices=np.asarray(indices, dtype=np.int32),
        motion_keys=keys,
        categories=np.asarray([category_by_index[i] for i in indices]),
        captions=np.asarray(captions),
        lengths=lengths,
        token_lengths=token_lengths.astype(np.int32),
        seeds_json=np.asarray(json.dumps(seeds, sort_keys=True)),
        cfg=np.asarray(1.0, dtype=np.float32),
        temperature=np.asarray(1.0, dtype=np.float32),
        note=np.asarray('Independent native EMA generations. Separate MAR=18 reference ensemble. Valid tokens are left-aligned; padded latent tokens are exactly zero.'))
    manifest = {
        'checkpoint': str(CHECKPOINT), 'checkpoint_sha256': sha256(CHECKPOINT),
        'checkpoint_weight_key': 'ema_mardm', 'autoencoder': str(AE_CHECKPOINT),
        'autoencoder_sha256': sha256(AE_CHECKPOINT), 'panel': str(PANEL),
        'panel_sha256': sha256(PANEL), 'device': torch.cuda.get_device_name(device),
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'samples_per_caption': args.samples, 'selected_panel_indices': indices,
        'categories': [category_by_index[i] for i in indices],
        'captions': captions, 'motion_keys': keys.tolist(), 'lengths_frames': lengths.tolist(),
        'token_lengths': token_lengths.tolist(), 'mar': {'mar1': 1, 'mar18': 18, 'reference': 18},
        'cfg': 1.0, 'temperature': 1.0, 'seeds': seeds,
        'array_shapes': {k: list(v.shape) for k, v in ensembles.items()},
        'array_semantics': '[caption, sample, token, 512 latent]; zero-padded to 49 tokens',
        'archive': str(out), 'archive_bytes': out.stat().st_size,
    }
    (args.output_root / 'generation_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'complete': True, 'archive': str(out), 'bytes': out.stat().st_size,
                      'device': torch.cuda.get_device_name(device)}), flush=True)


if __name__ == '__main__':
    main()
