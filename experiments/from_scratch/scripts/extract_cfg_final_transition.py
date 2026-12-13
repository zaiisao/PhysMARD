#!/usr/bin/env python3
"""Export the saved reverse-49 DDPM states and one-step clean predictions.

This does not run a DDPM chain. It loads the exact saved reverse-index-49 x_t
states, reconstructs the single MAR conditioning forward pass, and evaluates
the frozen denoiser once at diffusion timestep 0 for each checkpoint/seed.
The output is sharded by panel rows so every NPZ remains phone-transfer sized.
"""
import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = Path('/disk4/jaehoon/MARDM/analysis/cfg_jacobian_guidance')
DEFAULT_PANEL = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json')
DEFAULT_OUT = DEFAULT_CACHE / 'final_transition_export'
MODELS = ('B_VLB', 'C_VLB_physics')
SEEDS = (712046, 712047)
GUIDANCE_SCALE = 2.75
REVERSE_INDEX = 49
DIFFUSION_TIMESTEP = 0
SHARD_ROWS = 16


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def assemble_positions(lengths):
    return np.asarray([(i, j) for i, length in enumerate(lengths)
                       for j in range(int(length) // 4)], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', type=Path, default=Path(os.environ.get('PHYSMARD_CFG_FINAL_CACHE', DEFAULT_CACHE)))
    ap.add_argument('--panel', type=Path, default=Path(os.environ.get('PHYSMARD_CFG_PANEL', DEFAULT_PANEL)))
    ap.add_argument('--output', type=Path, default=Path(os.environ.get('PHYSMARD_CFG_FINAL_OUT', DEFAULT_OUT)))
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the single saved-state denoiser forward; no diffusion chain is run')
    torch.set_num_threads(4)
    device = torch.device(args.device)

    rows = sorted(json.loads(args.panel.read_text()), key=lambda r: int(r['panel_index']))
    if len(rows) != 64:
        raise ValueError(f'expected the immutable 64-motion panel, found {len(rows)} rows')
    lengths = np.asarray([int(r['frames']) for r in rows], dtype=np.int32)
    token_lengths = lengths // 4
    positions_np = assemble_positions(lengths)
    valid_tokens = np.arange(49)[None, :] < token_lengths[:, None]
    if len(positions_np) != int(valid_tokens.sum()):
        raise AssertionError('panel lengths and token positions do not align')
    captions = [str(r['caption']) for r in rows]

    sys.path.insert(0, str(ROOT))
    from experiments.from_scratch.scripts.run_cfg_scheduling_screen import load_model

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        'format': 'PhysMARD final DDPM transition clean-latent export',
        'reverse_index': REVERSE_INDEX,
        'diffusion_timestep': DIFFUSION_TIMESTEP,
        'guidance_scale': GUIDANCE_SCALE,
        'mar_iterations': 1,
        'ddpm_steps': 50,
        'prediction_parameterization': 'direct_x0',
        'panel_count': 64,
        'shard_rows': SHARD_ROWS,
        'tensor_shape_per_full_panel': [64, 49, 512],
        'dtype': 'float16',
        'normalization': 'latent tensors are unnormalized frozen-AE latent coordinates; no motion-feature normalization is applied',
        'panel_manifest': str(args.panel),
        'cache_dir': str(args.cache_dir),
        'source': 'saved base_traj[49].x_t from matched G2 baseline; single model forward at t=0; no DDPM sampling chain replay',
        'entries': [],
    }

    for model_name in MODELS:
        for seed in SEEDS:
            cache_path = args.cache_dir / f'{model_name}_seed{seed}_directions.pt'
            if not cache_path.exists():
                raise FileNotFoundError(cache_path)
            saved = torch.load(cache_path, map_location='cpu', weights_only=False)
            trace = saved['base_traj'].get(REVERSE_INDEX)
            if trace is None:
                raise KeyError(f'{cache_path}: saved base_traj has no reverse index {REVERSE_INDEX}')
            xt = np.asarray(trace['x_t'], dtype=np.float16)
            saved_guided = np.asarray(trace['pred_xstart'], dtype=np.float16)
            saved_positions = np.concatenate([
                np.stack((np.full(int(token_lengths[i]), i, dtype=np.int64),
                          np.arange(int(token_lengths[i]), dtype=np.int64)), axis=1)
                for i in range(len(rows)) if token_lengths[i] > 0
            ], axis=0)
            if not np.array_equal(saved_positions, positions_np):
                raise AssertionError(f'{model_name} seed {seed}: cached token ordering differs from panel order')
            if xt.shape != (len(positions_np), 512) or saved_guided.shape != xt.shape:
                raise ValueError(f'{model_name} seed {seed}: unexpected saved state shapes {xt.shape}, {saved_guided.shape}')

            model, meta = load_model(model_name, device)
            if meta['sha256'] != saved['model']['sha256']:
                raise AssertionError(f'{model_name}: current checkpoint hash differs from saved sampler cache')
            if meta['parameterization'] != 'direct_x0':
                raise AssertionError(f'{model_name}: expected direct-x0 checkpoint')
            model.eval()
            posterior_coef1 = float(model.DiffMLPs.gen_diffusion.posterior_mean_coef1[DIFFUSION_TIMESTEP])
            posterior_coef2 = float(model.DiffMLPs.gen_diffusion.posterior_mean_coef2[DIFFUSION_TIMESTEP])
            xt_t = torch.as_tensor(xt, device=device, dtype=torch.float32)
            position_to_saved = {tuple(p): i for i, p in enumerate(saved_positions.tolist())}
            current_positions = {}
            captured = {}

            def one_saved_transition(z, temperature=1.0, cfg=GUIDANCE_SCALE, mar_index=0, mar_steps=1,
                                     cfg_schedule=None, guidance_recorder=None, cfg_intervention=None,
                                     transition_callback=None, token_groups=None, cfg_jacobian_callback=None,
                                     context_latents=None, selected_positions=None):
                if mar_index != 0 or mar_steps != 1 or cfg != GUIDANCE_SCALE:
                    raise AssertionError('MARDM sampling settings differ from saved G2 baseline')
                if selected_positions is None:
                    raise AssertionError('missing selected-token positions')
                current_pos = selected_positions.detach().cpu().numpy().astype(np.int64)
                if len(current_pos) != len(saved_positions) or set(map(tuple, current_pos.tolist())) != set(position_to_saved):
                    raise AssertionError('selected-token set differs from saved panel positions')
                current_positions['positions'] = current_pos
                reorder = torch.as_tensor([position_to_saved[tuple(p)] for p in current_pos.tolist()],
                                          device=device, dtype=torch.long)
                xt_current = xt_t[reorder]
                if z.shape[0] != 2 * len(current_pos):
                    raise AssertionError(f'unexpected paired conditioning shape: {tuple(z.shape)}')
                x = torch.cat((xt_current, xt_current), dim=0)
                t = torch.zeros((len(x),), device=device, dtype=torch.long)

                def capture(**kw):
                    cond = kw['conditional_z0'].detach()
                    uncond = kw['unconditional_z0'].detach()
                    guided = uncond + GUIDANCE_SCALE * (cond - uncond)
                    captured.update(conditional=cond, unconditional=uncond, guided=guided)
                    return guided

                return model.DiffMLPs.net.forward_with_cfg(
                    x, t, z, cfg_scale=GUIDANCE_SCALE, mar_index=0, mar_steps=1,
                    reverse_index=REVERSE_INDEX, ddpm_steps=50,
                    cfg_jacobian_callback=capture,
                    context_latents=context_latents, selected_positions=selected_positions)

            sampler = model.DiffMLPs.sample
            model.DiffMLPs.sample = one_saved_transition
            try:
                # timesteps=1 reproduces the single MAR=1 masked-input/context pass.
                # The patched sampler evaluates only the saved t=0 denoiser state.
                with torch.inference_mode():
                    model.generate(captions, torch.as_tensor(token_lengths, device=device),
                                   timesteps=1, cond_scale=GUIDANCE_SCALE, temperature=1.0,
                                   cfg_jacobian_callback=lambda **kw: None)
            finally:
                model.DiffMLPs.sample = sampler
            if set(captured) != {'conditional', 'unconditional', 'guided'}:
                raise RuntimeError(f'{model_name} seed {seed}: no final transition predictions captured')

            pred = {k: v.detach().cpu().half().numpy() for k, v in captured.items()}
            runtime_to_saved = np.asarray([position_to_saved[tuple(p)] for p in current_positions['positions'].tolist()])
            saved_order_guided = pred['guided'][np.argsort(runtime_to_saved)]
            guided_delta = np.abs(saved_order_guided.astype(np.float32) - saved_guided.astype(np.float32))
            max_guided_abs = float(guided_delta.max())
            rms_guided = float(np.sqrt(np.mean(guided_delta ** 2)))
            # A CPU reconstruction guards guidance arithmetic and branch alignment.
            guided_formula = pred['unconditional'].astype(np.float32) + GUIDANCE_SCALE * (
                pred['conditional'].astype(np.float32) - pred['unconditional'].astype(np.float32))
            formula_error = float(np.max(np.abs(guided_formula - pred['guided'].astype(np.float32))))

            full = {k: np.zeros((64, 49, 512), dtype=np.float16)
                    for k in ('conditional_z0', 'unconditional_z0', 'guided_z0', 'saved_guided_z0', 'x_t')}
            cur_pos = current_positions['positions']
            for key, val in (('conditional_z0', pred['conditional']),
                             ('unconditional_z0', pred['unconditional']),
                             ('guided_z0', pred['guided']), ('x_t', xt[ runtime_to_saved])):
                full[key][cur_pos[:, 0], cur_pos[:, 1]] = val
            full['saved_guided_z0'][saved_positions[:, 0], saved_positions[:, 1]] = saved_guided
            frame_mask = np.arange(196)[None, :] < lengths[:, None]
            ckpt_name = model_name.replace('_physics', '')
            for lo in range(0, 64, SHARD_ROWS):
                hi = min(lo + SHARD_ROWS, 64)
                shard_name = f'{ckpt_name}_seed{seed}_reverse49_panel{lo:02d}-{hi-1:02d}.npz'
                shard_path = args.output / shard_name
                np.savez_compressed(
                    shard_path,
                    **{k: v[lo:hi] for k, v in full.items()},
                    valid_token_mask=valid_tokens[lo:hi], frame_mask=frame_mask[lo:hi],
                    lengths=lengths[lo:hi], token_lengths=token_lengths[lo:hi],
                    motion_ids=np.asarray([r['motion_id'] for r in rows[lo:hi]]),
                    panel_indices=np.asarray([int(r['panel_index']) for r in rows[lo:hi]], dtype=np.int64),
                    captions=np.asarray(captions[lo:hi]),
                    seed=np.asarray(seed, dtype=np.int64),
                    reverse_index=np.asarray(REVERSE_INDEX, dtype=np.int64),
                    diffusion_timestep=np.asarray(DIFFUSION_TIMESTEP, dtype=np.int64),
                    posterior_mean_coef1=np.asarray(posterior_coef1, dtype=np.float64),
                    posterior_mean_coef2=np.asarray(posterior_coef2, dtype=np.float64),
                    guidance_scale=np.asarray(GUIDANCE_SCALE, dtype=np.float32),
                    checkpoint_name=np.asarray(model_name),
                    checkpoint_sha256=np.asarray(meta['sha256']),
                    source_noise_hash=np.asarray(saved['noise_hash']),
                    token_order_sha256=np.asarray(saved['token_order_sha256']),
                    guided_vs_saved_max_abs=np.asarray(max_guided_abs, dtype=np.float32),
                    guided_vs_saved_rms=np.asarray(rms_guided, dtype=np.float32),
                    guided_formula_max_abs=np.asarray(formula_error, dtype=np.float32),
                )
                size = shard_path.stat().st_size
                if size >= 18_000_000:
                    raise RuntimeError(f'shard exceeds 18 MB ({size} bytes): {shard_path}')
                manifest['entries'].append({
                    'file': shard_name, 'bytes': size,
                    'model': model_name, 'seed': seed,
                    'panel_rows': [lo, hi - 1],
                    'motion_ids': [r['motion_id'] for r in rows[lo:hi]],
                    'checkpoint_sha256': meta['sha256'],
                    'source_noise_hash': saved['noise_hash'],
                    'token_order_sha256': saved['token_order_sha256'],
                    'guided_vs_saved_max_abs': max_guided_abs,
                    'guided_vs_saved_rms': rms_guided,
                    'guided_formula_max_abs': formula_error,
                })
                print(f'wrote {shard_path} ({size} bytes)', flush=True)
            del model, saved
            torch.cuda.empty_cache()

    manifest_path = args.output / 'manifest.json'
    manifest['phone_bundles'] = [
        {'file': f'{model.replace("_physics", "")}_seed{seed}_reverse49.zip',
         'model': model, 'seed': seed,
         'shards': [e['file'] for e in manifest['entries'] if e['model'] == model and e['seed'] == seed]}
        for model in MODELS for seed in SEEDS
    ]
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    (args.output / 'README.md').write_text(
        '# Reverse-49 clean-latent export\n\n'
        'Each of the four `*_reverse49.zip` files groups one checkpoint/seed combination and contains four '
        '16-motion NPZ shards, this manifest, and this README. Every ZIP and NPZ is checked to be smaller '
        'than 18,000,000 bytes. Tensor names, shapes, units, checkpoint hashes, noise-bank hashes, and '
        'guided-prediction parity checks are documented in `manifest.json`.\n\n'
        'Panel shard row ranges are zero-based positions in the 64-row panel sorted by `panel_index`; '
        'the actual `panel_indices` and `motion_ids` are embedded in each NPZ. Invalid padded tokens are zero.\n'
    )
    bundle_sizes = []
    for bundle in manifest['phone_bundles']:
        bundle_path = args.output / bundle['file']
        with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_STORED) as zf:
            for name in bundle['shards']:
                zf.write(args.output / name, arcname=name)
            zf.write(manifest_path, arcname='manifest.json')
            zf.write(args.output / 'README.md', arcname='README.md')
        size = bundle_path.stat().st_size
        if size >= 18_000_000:
            raise RuntimeError(f'phone bundle exceeds 18 MB ({size} bytes): {bundle_path}')
        bundle_sizes.append({'file': bundle['file'], 'bytes': size})
    print(json.dumps({'output': str(args.output), 'shards': len(manifest['entries']),
                      'largest_shard_bytes': max(x['bytes'] for x in manifest['entries']),
                      'phone_bundles': bundle_sizes,
                      'guided_max_abs': max(x['guided_vs_saved_max_abs'] for x in manifest['entries']),
                      'guided_formula_max_abs': max(x['guided_formula_max_abs'] for x in manifest['entries'])}, indent=2))


if __name__ == '__main__':
    main()
