#!/usr/bin/env python3
"""Validation-only matched-noise CFG scheduling screen for the fixed 64 panel.
Large .npz outputs are written outside the Git worktree; manifest stays in-repo.
"""
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
PANEL = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
MODEL_PATHS = {
    'Original_pretrained': (Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar'), False),
    'B_VLB': (Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar'), True),
    'C_VLB_physics': (Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'), True),
}
SCHEDULES = ('constant', 'ddpm_increasing', 'ddpm_limited', 'mar_increasing',
             'joint_increasing', 'ddpm_decreasing', 'mar_decreasing', 'early_suppression')
SEEDS = (712046, 712047)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def bank_hash(bank):
    h = hashlib.sha256()
    for key, tensor in sorted(bank.items()):
        h.update(repr(key).encode()); h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


class NoiseBank:
    def __init__(self, mode, bank=None, device=None):
        self.mode, self.bank, self.device = mode, ({} if bank is None else bank), device
        self.outer = -1; self.index = 0
        self.saved_randn, self.saved_randn_like = torch.randn, torch.randn_like
    def begin_outer(self, index): self.outer, self.index = index, 0
    def __enter__(self):
        def randn(*shape, **kwargs):
            key = (self.outer, self.index, 'randn'); self.index += 1
            if self.mode == 'capture':
                value = self.saved_randn(*shape, **kwargs); self.bank[key] = value.detach().cpu(); return value
            value = self.bank[key].to(device=kwargs.get('device', self.device), dtype=kwargs.get('dtype', torch.float32))
            if tuple(value.shape) != tuple(shape): raise AssertionError((key, tuple(value.shape), shape))
            return value
        def randn_like(tensor, *args, **kwargs):
            key = (self.outer, self.index, 'randn_like'); self.index += 1
            if self.mode == 'capture':
                value = self.saved_randn_like(tensor, *args, **kwargs); self.bank[key] = value.detach().cpu(); return value
            value = self.bank[key].to(device=tensor.device, dtype=tensor.dtype)
            if value.shape[0] != tensor.shape[0]:
                if tensor.shape[0] != 2 * value.shape[0] or tensor.shape[1:] != value.shape[1:]:
                    raise AssertionError((key, tuple(value.shape), tuple(tensor.shape)))
                value = torch.cat((value, value), dim=0)
            if tuple(value.shape) != tuple(tensor.shape): raise AssertionError((key, tuple(value.shape), tuple(tensor.shape)))
            return value
        torch.randn, torch.randn_like = randn, randn_like
        return self
    def __exit__(self, *exc):
        torch.randn, torch.randn_like = self.saved_randn, self.saved_randn_like


def load_model(name, device):
    from models.MARDM import MARDM_models
    path, xstart = MODEL_PATHS[name]
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = MARDM_models['MARDM-DDPM-XL'](
        ae_dim=512, cond_mode='text', prediction='xstart' if xstart else 'epsilon'
    ).to(device).eval()
    missing, unexpected = model.load_state_dict(checkpoint['ema_mardm'], strict=False)
    if not all(key.startswith('clip_model.') for key in missing) or unexpected:
        raise RuntimeError(f'checkpoint/model mismatch {name}: missing={missing[:5]}, unexpected={unexpected[:5]}')
    for parameter in model.parameters(): parameter.requires_grad_(False)
    meta = {'path': str(path), 'sha256': sha256_file(path), 'bytes': path.stat().st_size,
            'total_it': int(checkpoint.get('total_it', -1)), 'epoch': int(checkpoint.get('ep', -1)),
            'weights': 'ema_mardm', 'parameterization': 'direct_x0' if xstart else 'epsilon'}
    del checkpoint
    return model, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='/disk4/jaehoon/MARDM/analysis/cfg_scheduling/phaseB64')
    parser.add_argument('--models', default='C_VLB_physics', help='comma-separated model keys')
    parser.add_argument('--seeds', default='712046,712047')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--rows', default='', help='comma-separated zero-based row positions in immutable 64 panel')
    parser.add_argument('--schedules', default=','.join(SCHEDULES))
    parser.add_argument('--budget-controls', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4); device = torch.device('cuda:0')
    rows = sorted(json.loads(PANEL.read_text()), key=lambda row: int(row['panel_index']))
    if args.rows: rows = [rows[int(i)] for i in args.rows.split(',')]
    if args.limit: rows = rows[:args.limit]
    schedules = tuple(args.schedules.split(','))
    if any(name not in SCHEDULES for name in schedules): raise ValueError('unknown schedule in --schedules')
    captions = [row['caption'] for row in rows]
    lengths = np.asarray([int(row['frames']) for row in rows], dtype=np.int32)
    motion_lengths = torch.as_tensor(lengths // 4, device=device)
    seeds = tuple(int(x) for x in args.seeds.split(','))
    models = tuple(args.models.split(','))
    outdir = Path(args.output); outdir.mkdir(parents=True, exist_ok=True)
    from models.AE import AE_models
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)
    train_mean, train_std = np.load('/disk4/jaehoon/HumanML3D/Mean.npy'), np.load('/disk4/jaehoon/HumanML3D/Std.npy')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')
    manifest_path = outdir / 'generation_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('motion_ids') != [r['motion_id'] for r in rows]:
            raise ValueError('existing manifest panel does not match requested rows')
    else:
        manifest = {'panel_path': str(PANEL), 'panel_n': len(rows), 'split': 'development immutable matched 64',
                'motion_ids': [r['motion_id'] for r in rows], 'panel_indices': [int(r['panel_index']) for r in rows],
                'categories': [r.get('category', 'other') for r in rows], 'seeds': list(seeds),
                'mar_iterations': 18, 'ddpm_steps': 50, 'temperature': 1.0,
                'schedules': list(schedules), 'device': torch.cuda.get_device_name(device),
                'noise_protocol': 'Official-model CFG1 Gaussian bank captured by MAR pass and replayed across all model/schedule cells; reverse noise duplicates paired N-bank to 2N. Token order seed-reset and SHA256 checked.',
                'models': {}, 'cells': []}
    manifest['seeds'] = sorted(set(manifest.get('seeds', [])) | set(seeds))
    manifest['schedules'] = list(dict.fromkeys(manifest.get('schedules', []) + list(schedules)))
    for seed in seeds:
        seed_all(seed)
        ref, ref_meta = load_model('Original_pretrained', device)
        manifest['models']['Original_pretrained'] = ref_meta
        noise = NoiseBank('capture', device=device); outer = {'i': -1}; order = {}
        orig_cfg = ref.forward_with_CFG; orig_sample = ref.DiffMLPs.sample
        def fw(*a, **kw): outer['i'] += 1; noise.begin_outer(outer['i']); return orig_cfg(*a, **kw)
        ref.forward_with_CFG = fw
        def sample(z, temperature=1., cfg=1., mar_index=0, mar_steps=18, cfg_schedule=None, guidance_recorder=None):
            return orig_sample(z, temperature, cfg, mar_index=mar_index, mar_steps=mar_steps,
                               cfg_schedule=cfg_schedule, guidance_recorder=guidance_recorder)
        ref.DiffMLPs.sample = sample
        seed_all(seed)
        with noise, torch.inference_mode():
            baseline = ref.generate(captions, motion_lengths, timesteps=18, cond_scale=1., temperature=1.,
                                    iteration_callback=lambda s: order.setdefault('tensor', s['token_order'].detach().cpu().numpy()) if s['iteration'] == 0 else None)
        bank = noise.bank
        order_hash = hashlib.sha256(order['tensor'].tobytes()).hexdigest()
        if len(rows) == 64:
            known = json.loads(Path('/disk4/jaehoon/MARDM/analysis/cfg_projected_guidance/worktree/experiments/from_scratch/diagnostics/cfg_projected_guidance/evidence/generation_manifest.json').read_text())
            expected = next(run for run in known['runs'] if run.get('model') == 'Original_pretrained' and run.get('scale') == 1.0 and run.get('seed') == seed)
            if bank_hash(bank) != expected['noise_bank_sha256']:
                raise AssertionError(f'official Gaussian replay bank hash differs for seed {seed}')
            if order_hash != expected['token_order_sha256']:
                raise AssertionError(f'token-order replay hash differs for seed {seed}')
        del baseline
        del ref
        torch.cuda.empty_cache()
        for name in models:
            model, meta = load_model(name, device); manifest['models'][name] = meta
            orig_cfg = model.forward_with_CFG; orig_sample = model.DiffMLPs.sample
            run_specs = [('cfg1', None, 1.0)]
            run_specs += [(f'schedule_{s}', s, 4.5) for s in schedules]
            from experiments.from_scratch.scripts.cfg_schedule import budget_matched_constant_scale
            if args.budget_controls:
                run_specs += [(f'budget_constant_{s}', None, budget_matched_constant_scale(s)) for s in schedules if s != 'constant']
            run_specs += [('cfg4p5', None, 4.5)]
            for label, schedule, scale in run_specs:
                path = outdir / f'{name}_{label}_seed{seed}.npz'
                if path.exists():
                    continue
                seed_all(seed); replay = NoiseBank('replay', bank, device); outer = {'i': -1}; order = {}; from experiments.from_scratch.scripts.cfg_schedule import GuidanceBudgetRecorder
                recorder = None if label == 'cfg1' else GuidanceBudgetRecorder()
                def fw2(*a, **kw): outer['i'] += 1; replay.begin_outer(outer['i']); return orig_cfg(*a, **kw)
                model.forward_with_CFG = fw2
                def sample2(z, temperature=1., cfg=1., mar_index=0, mar_steps=18, cfg_schedule=None, guidance_recorder=None):
                    return orig_sample(z, temperature, cfg, mar_index=mar_index, mar_steps=mar_steps,
                                       cfg_schedule=cfg_schedule, guidance_recorder=guidance_recorder)
                model.DiffMLPs.sample = sample2
                seed_all(seed); t0 = time.time()
                kwargs = {'conds': captions, 'm_lens': motion_lengths, 'timesteps': 18,
                          'cond_scale': scale, 'temperature': 1., 'iteration_callback':
                          lambda s: order.setdefault('tensor', s['token_order'].detach().cpu().numpy()) if s['iteration'] == 0 else None}
                if schedule is not None: kwargs['cfg_schedule'] = schedule
                if recorder is not None: kwargs['guidance_recorder'] = recorder
                with replay, torch.inference_mode(): latents = model.generate(**kwargs)
                if outer['i'] != 17: raise AssertionError(('MAR pass count', outer['i']))
                this_order_hash = hashlib.sha256(order['tensor'].tobytes()).hexdigest()
                if this_order_hash != order_hash: raise AssertionError((label, 'token order changed'))
                if not torch.isfinite(latents).all(): raise AssertionError((label, 'nonfinite latent'))
                baseline_delta = None
                if label == 'cfg1' and len(rows) == 64:
                    reference_path = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/cfg_origin/generations') / f'{name}_cfg1_seed{seed}.npz'
                    if not reference_path.exists(): raise FileNotFoundError(reference_path)
                    reference = np.load(reference_path, allow_pickle=False)
                    ref_ids = [str(x) for x in reference['motion_ids']]
                    ref_rows = {motion_id: i for i, motion_id in enumerate(ref_ids)}
                    if not all(str(r['motion_id']) in ref_rows for r in rows): raise AssertionError('baseline motion identity changed')
                    reference_latents = np.stack([reference['latents'][ref_rows[str(r['motion_id'])]] for r in rows])
                    delta = np.abs(latents.detach().cpu().half().numpy().astype(np.float32) - reference_latents.astype(np.float32))
                    if not np.array_equal(latents.detach().cpu().half().numpy(), reference_latents):
                        raise AssertionError(f'{name} CFG1 baseline replay mismatch: max abs {delta.max()}')
                    baseline_delta = float(delta.max())
                with torch.inference_mode():
                    decoded = ae.decode(latents).float().cpu().numpy()
                physical = decoded * train_std + train_mean
                eval_normalized = np.zeros((len(rows), int(lengths.max()), 67), dtype=np.float32)
                for i, length in enumerate(lengths): eval_normalized[i, :length] = (physical[i, :length] - eval_mean) / eval_std
                cell = {'model': name, 'label': label, 'schedule': schedule, 'scale': scale, 'seed': seed,
                        'file': str(path), 'seconds': time.time()-t0, 'noise_bank_sha256': bank_hash(bank),
                        'token_order_sha256': this_order_hash, 'finite': True,
                        'baseline_reference_max_abs_latent_delta': baseline_delta,
                        'guidance_budget': recorder.summary() if recorder is not None else None}
                np.savez_compressed(path, latents=latents.detach().cpu().half().numpy(),
                                    train_normalized_motions=decoded.astype(np.float32),
                                    physical_motions=physical.astype(np.float32),
                                    eval_normalized_motions=eval_normalized,
                                    motion_ids=np.asarray([r['motion_id'] for r in rows]),
                                    panel_indices=np.asarray([r['panel_index'] for r in rows]),
                                    lengths=lengths, captions=np.asarray(captions))
                manifest['cells'].append(cell); manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
                print('saved', name, label, seed, 'seconds', round(cell['seconds'], 1), flush=True)
            model.forward_with_CFG = orig_cfg; model.DiffMLPs.sample = orig_sample
            del model; torch.cuda.empty_cache()
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    print('complete cells', len(manifest['cells']), 'device', manifest['device'], flush=True)

if __name__ == '__main__': main()
