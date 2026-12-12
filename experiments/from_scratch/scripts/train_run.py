#!/usr/bin/env python3
"""Resumable official MARDM training driver for the three registered scratch arms.

Uses upstream model, AE, dataset, masking, optimizer, scheduler and EMA code. The
only model-objective switch is DDPM epsilon versus DDPM clean-latent prediction.
DataLoader workers are set to zero and batches are indexed through a saved
permutation/cursor so an interrupted mid-epoch run can be resumed exactly.
"""
import argparse
import copy
import hashlib
import json
import os
import platform
import random
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import importlib.util
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.endpoint_reconstruction import (
    EndpointPhysicalObjective,
    _restore_rng_state,
    _save_rng_state,
    compute_validation_panel_sha256,
    evaluate_endpoint_validation,
    infer_coherent_b6_supervision,
    recover_from_ric_torch,
)
from utils.datasets import Text2MotionDataset
from utils.train_utils import update_ema, update_lr_warm_up

SEED = 3407
TOTAL_UPDATES = 191500
BATCH = 64
MAJOR = {1000, 5000, 12000, 24000, 48000, 96000, TOTAL_UPDATES}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rng_state(order_generator):
    return {
        'python': random.getstate(), 'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all(),
        'order_generator': order_generator.get_state(),
    }


def restore_rng(state, order_generator):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu']); torch.cuda.set_rng_state_all(state['torch_cuda'])
    order_generator.set_state(state['order_generator'])


@contextmanager
def preserve_non_cuda_rng():
    """Keep frozen CPU teacher calls from shifting the matched training stream."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)


def atomic_save(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def checkpoint(model, ema, optimizer, scheduler, state, path):
    payload = {
        'mardm': {k: v.detach() for k, v in model.state_dict().items() if not k.startswith('clip_model.')},
        'ema_mardm': {k: v.detach() for k, v in ema.state_dict().items() if not k.startswith('clip_model.')},
        'opt_mardm': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
        'epoch': state['epoch'], 'total_it': state['step'], 'sample_presentations': state['step'] * BATCH,
        'epoch_order': state['epoch_order'], 'cursor': state['cursor'],
        'rng': state['rng'], 'config': state['config'], 'provenance': state['provenance'],
        'metrics': state['metrics'],
    }
    atomic_save(payload, path)


def link_latest(source, latest):
    source, latest = Path(source), Path(latest)
    tmp = latest.with_name('latest.tmp')
    if tmp.exists(): tmp.unlink()
    os.link(source, tmp)
    os.replace(tmp, latest)


def environment_info(device):
    return {
        'hostname': socket.gethostname(), 'python': sys.version,
        'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(device), 'gpu_logical_index': device,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES','all host-visible GPUs'),
        'platform': platform.platform(), 'source_commit': subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=['A_DDPM_EPS', 'B_SIT', 'C_DDPM_Z0'], required=True)
    p.add_argument('--device', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--init-checkpoint', type=Path, default=None)
    p.add_argument('--max-updates', type=int, default=TOTAL_UPDATES)
    p.add_argument('--endpoint-mode', choices=['A', 'B', 'C', 'D'], default='A')
    p.add_argument('--probabilistic-mode', choices=['A','B','C','D','E'], default=None,
                   help='Endpoint-only probabilistic trajectory objective; leaves legacy endpoint modes unchanged.')
    p.add_argument('--trajectory-alpha', type=float, default=129.76040575127476)
    p.add_argument('--trajectory-beta', type=float, default=92720.4348400563)
    p.add_argument('--endpoint-subset-size', type=int, default=8)
    p.add_argument('--sigma-vel-sq', type=float, default=8.793241e-7)
    p.add_argument('--vel-duration-mode', choices=['pooled', 'inverse_duration'], default='pooled')
    p.add_argument('--sigma-anc-sq', type=float, default=8.222277e-6)
    p.add_argument('--lambda-anchor', type=float, default=1.0)
    p.add_argument('--save-milestone', type=int, action='append', default=[])
    p.add_argument('--endpoint-val-panel', type=Path, default=None)
    args = p.parse_args()

    torch.cuda.set_device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    device = torch.device('cuda', args.device)

    data_root = Path('/disk4/jaehoon/HumanML3D')
    mean_path, std_path = data_root / 'Mean.npy', data_root / 'Std.npy'
    mean, std = np.load(mean_path), np.load(std_path)
    train_ds = Text2MotionDataset(mean, std, str(data_root/'train.txt'), 't2m',
        str(data_root/'new_joint_vecs'), str(data_root/'texts'), 4, 196, 20, evaluation=False)
    val_ds = Text2MotionDataset(mean, std, str(data_root/'val.txt'), 't2m',
        str(data_root/'new_joint_vecs'), str(data_root/'texts'), 4, 196, 20, evaluation=False)
    batches_per_epoch = len(train_ds) // BATCH
    assert len(train_ds) == 24546, len(train_ds)
    assert batches_per_epoch == 383

    ae_path = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
    ae = AE_models['AE_Model'](input_width=67)
    ae_ckpt = torch.load(ae_path, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ckpt['ae']); ae.eval().to(device)
    for q in ae.parameters(): q.requires_grad_(False)

    name = 'MARDM-SiT-XL' if args.arm == 'B_SIT' else 'MARDM-DDPM-XL'
    kw = {'ae_dim': ae.output_emb_width, 'cond_mode': 'text'}
    if args.arm == 'C_DDPM_Z0': kw['diffmlps_predict_xstart'] = True
    model = MARDM_models[name](**kw).to(device)
    ema = copy.deepcopy(model).eval()
    for q in ema.parameters(): q.requires_grad_(False)

    # Common DDPM initialization is loaded for A/C; SiT shares its compatible
    # initialized tensors by construction but applies its native vector field.
    init_path = ROOT / 'experiments/from_scratch/initialization_common.pt'
    if not init_path.exists():
        alt_init = Path('/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/initialization_common.pt')
        if alt_init.exists():
            init_path = alt_init
    if not args.resume and args.init_checkpoint is None:
        initial = torch.load(init_path, map_location='cpu', weights_only=False)['mardm']
        missing, unexpected = model.load_state_dict(initial, strict=False)
        assert not unexpected and set(missing) == {k for k in model.state_dict() if k.startswith('clip_model.')}
        ema.load_state_dict(model.state_dict(), strict=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.9, 0.99), weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50000], gamma=0.1)
    order_gen = torch.Generator(device='cpu').manual_seed(SEED + 101)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    state = {
        'step': 0, 'epoch': 0, 'cursor': 0, 'epoch_order': None,
        'rng': None, 'config': {}, 'provenance': {}, 'metrics': {'train': [], 'validation': []},
    }
    config = {
        'arm': args.arm, 'model_name': name, 'parameterization': {'A_DDPM_EPS':'epsilon','B_SIT':'linear_interpolant_velocity','C_DDPM_Z0':'clean_latent'}[args.arm],
        'seed': SEED, 'batch_size': BATCH, 'dataset_records': len(train_ds), 'updates_per_epoch': batches_per_epoch,
        'target_updates': TOTAL_UPDATES, 'lr': 2e-4, 'betas': [0.9, 0.99], 'weight_decay': 1e-5,
        'warmup_updates': 2000, 'scheduler': 'MultiStepLR milestone 50000 gamma 0.1; step each update',
        'ema_decay': 0.9999, 'ema_initialized_from': 'same random initialization as raw model',
        'diffmlps_batch_mul': 4, 'precision': 'fp32; TF32 allowed', 'gradient_clipping': None,
        'num_workers': 0, 'loader_note': 'manual official-loader indexing with saved epoch permutation/cursor for exact resume; same population and marginals, different worker/RNG mechanics',
        'train_split_sha256': sha256(data_root/'train.txt'), 'val_split_sha256': sha256(data_root/'val.txt'),
        'normalization_mean_sha256': sha256(mean_path), 'normalization_std_sha256': sha256(std_path),
        'frozen_ae_sha256': sha256(ae_path), 'common_initialization_sha256': sha256(init_path),
        'driver_sha256': sha256(Path(__file__)),
        'model_source_sha256': {'MARDM.py':sha256(ROOT/'models/MARDM.py'),'DiffMLPs.py':sha256(ROOT/'models/DiffMLPs.py')},
        'source_commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'endpoint_mode_resolved': args.endpoint_mode,
        'probabilistic_mode_resolved': args.probabilistic_mode,
        'sigma_vel_sq_resolved': args.sigma_vel_sq,
        'trajectory_alpha_resolved': args.trajectory_alpha if args.probabilistic_mode else None,
        'trajectory_beta_resolved': args.trajectory_beta if args.probabilistic_mode else None,
    }
    state['config'] = config; state['provenance'] = environment_info(args.device)
    state['epoch_order'] = torch.randperm(len(train_ds), generator=order_gen)
    state['rng'] = rng_state(order_gen)
    if args.resume or args.init_checkpoint is not None:
        ck_path = (out / 'latest.tar') if args.resume else args.init_checkpoint
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['mardm'], strict=False); ema.load_state_dict(ck['ema_mardm'], strict=False)
        optimizer.load_state_dict(ck['opt_mardm']); scheduler.load_state_dict(ck['scheduler'])
        state.update({k:ck[k] for k in ['epoch','total_it','cursor','epoch_order','metrics']})
        state['step'] = state.pop('total_it')
        # Re-restore after objective/teacher construction below as those constructors
        # can consume CPU RNG even though all arms resume identical model/optimizer state.
        state['rng'] = ck['rng']
    elif (out/'latest.tar').exists():
        raise RuntimeError('latest.tar already exists; use --resume')

    objective = None
    b6_model = None
    ui_mod = None
    ui_cfg = None
    if args.probabilistic_mode is not None:
        assert args.arm == 'C_DDPM_Z0', 'Probabilistic endpoint modes require the direct-z0 DDPM model'
        from models.probabilistic_endpoint_objective import ProbabilisticEndpointObjective
        objective=ProbabilisticEndpointObjective(
            model,ae=ae,train_mean=torch.from_numpy(mean).to(device=device,dtype=torch.float32),
            train_std=torch.from_numpy(std).to(device=device,dtype=torch.float32),mode=args.probabilistic_mode,
            alpha=args.trajectory_alpha,beta=args.trajectory_beta,sigma_vel_sq=args.sigma_vel_sq,
            endpoint_subset_size=args.endpoint_subset_size).to(device)
        if args.probabilistic_mode in ('B','D','E'):
            b6_repo='/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f'
            b6_prov='/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance';sys.path.extend([b6_repo,b6_prov])
            from original_raw_B6_source.inference import load_model as load_b6_model
            ui_path=Path('/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
            spec=importlib.util.spec_from_file_location('ui_prob_train',ui_path);ui_mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ui_mod;spec.loader.exec_module(ui_mod)
            b6_model=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval();b6_model.requires_grad_(False)
            ui_cfg=ui_mod.Config(name='probabilistic_train',arm='unrestricted')
    elif args.endpoint_mode != 'A':
        assert args.arm == 'C_DDPM_Z0', 'Endpoint VLB/physical modes require C_DDPM_Z0'
        objective = EndpointPhysicalObjective(
            model,
            ae=ae,
            train_mean=torch.from_numpy(mean).to(device=device, dtype=torch.float32),
            train_std=torch.from_numpy(std).to(device=device, dtype=torch.float32),
            mode=args.endpoint_mode,
            sigma_vel_sq=args.sigma_vel_sq,
            sigma_anc_sq=args.sigma_anc_sq,
            lambda_anchor=args.lambda_anchor,
            endpoint_subset_size=args.endpoint_subset_size,
            vel_duration_mode=args.vel_duration_mode,
        ).to(device)
        if args.endpoint_mode in ('C', 'D'):
            b6_repo = '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f'
            b6_prov = '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'
            sys.path.extend([b6_repo, b6_prov])
            from original_raw_B6_source.inference import load_model as load_b6_model
            ui_path = Path('/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
            spec = importlib.util.spec_from_file_location('ui_train', ui_path)
            ui_mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui_mod; spec.loader.exec_module(ui_mod)
            b6_model = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval()
            b6_model.requires_grad_(False)
            ui_cfg = ui_mod.Config(name='b6_train', arm='unrestricted')

    if args.resume or args.init_checkpoint is not None:
        restore_rng(state['rng'], order_gen)

    # Update-zero resumption state references common initialized model tensors.
    (out/'config.json').write_text(json.dumps({**config, 'provenance':state['provenance']}, indent=2)+'\n')
    ep_panel = None
    if objective is not None and args.endpoint_mode in ('C', 'D'):
        panel_file = args.endpoint_val_panel if args.endpoint_val_panel is not None else (out / 'endpoint_val_panel.pt')
        if panel_file.exists():
            ep_panel = torch.load(panel_file, map_location='cpu', weights_only=False)
        else:
            saved_rng = _save_rng_state()
            ep_ids = torch.randperm(len(val_ds), generator=torch.Generator().manual_seed(SEED + 999))[:32].tolist()
            cb_v, mm_v, ll_v = default_collate([val_ds[i] for i in ep_ids])
            mm_v = mm_v.float(); ll_v = ll_v.to(dtype=torch.long)
            with torch.no_grad():
                zz_v = ae.encode(mm_v.to(device)).cpu()
                j_v = recover_from_ric_torch(mm_v * torch.from_numpy(std).float() + torch.from_numpy(mean).float()).numpy()
            sup_v = [infer_coherent_b6_supervision(b6_model, ui_mod, j_v[k, :int(ll_v[k].item())], ui_cfg, seed=SEED + 999 + k) for k in range(len(ep_ids))]
            vg = torch.Generator(device='cpu').manual_seed(SEED + 999)
            b_v, _, l_v = zz_v.shape
            mask_v = (torch.rand((b_v, l_v), generator=vg) < 0.5) & (torch.arange(l_v)[None, :] < (ll_v // 4)[:, None])
            noise_v = torch.randn((b_v, l_v, zz_v.shape[1]), generator=vg, dtype=zz_v.dtype)
            p_sha = compute_validation_panel_sha256(cb_v, mm_v, ll_v, sup_v, mask_v, noise_v)
            ep_panel = {
                'motion_indices': ep_ids, 'captions': list(cb_v), 'motion': mm_v, 'lengths': ll_v,
                'latents': zz_v, 'supervision': sup_v, 'mask': mask_v, 'noise_seq': noise_v, 'panel_sha256': p_sha,
            }
            atomic_save(ep_panel, panel_file)
            _restore_rng_state(saved_rng)
    if state['step'] == 0:
        atomic_save({'initialization': str(init_path), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                     'rng': state['rng'], 'epoch_order': state['epoch_order'], 'cursor':0,
                     'config':config, 'provenance':state['provenance']}, out/'update000000_state.pt')

    model.train(); start = time.time(); window_loss = []; window_grad = []; window_n = 0
    while state['step'] < min(args.max_updates, TOTAL_UPDATES):
        if state['cursor'] >= len(train_ds):
            state['epoch'] += 1; state['cursor'] = 0
            state['epoch_order'] = torch.randperm(len(train_ds), generator=order_gen)
        remaining = len(train_ds) - state['cursor']
        if remaining < BATCH:
            state['cursor'] = len(train_ds)
            continue
        ids = state['epoch_order'][state['cursor']:state['cursor']+BATCH].tolist()
        batch = default_collate([train_ds[i] for i in ids])
        state['cursor'] += BATCH
        captions, motion, lengths = batch
        # Compact fingerprint of actual sampled record/caption/crop tensors;
        # written separately so A/C exposure can be checked without retaining data.
        fingerprint = hashlib.sha256()
        fingerprint.update(np.asarray(ids, dtype=np.int32).tobytes())
        fingerprint.update('\0'.join(captions).encode('utf-8'))
        fingerprint.update(lengths.numpy().tobytes())
        fingerprint.update(motion[:, ::4, ::8].contiguous().numpy().tobytes())
        with open(out/'sample_stream.sha256','a') as f:
            f.write(f'{state["step"]+1} {fingerprint.hexdigest()}\n')
        motion = motion.detach().float().to(device)
        lengths = lengths.to(device=device, dtype=torch.long)
        with torch.no_grad(): latent = ae.encode(motion)
        conds = captions
        state['step'] += 1
        if state['step'] < 2000:
            update_lr_warm_up(state['step'], 2000, optimizer, 2e-4)
        optimizer.zero_grad(set_to_none=True)
        if args.probabilistic_mode is not None:
            b_cur=latent.shape[0];T_steps=model.DiffMLPs.train_diffusion.num_timesteps;k_ep=min(args.endpoint_subset_size,b_cur)
            perm_b=torch.randperm(b_cur,device=device);ep_sel=perm_b[:k_ep];inter_sel=perm_b[k_ep:]
            t_seq=torch.empty((b_cur,),dtype=torch.long,device=device);t_seq[ep_sel]=0;t_seq[inter_sel]=torch.randint(1,T_steps,(b_cur-k_ep,),device=device)
            t_probs=torch.full((T_steps,),float(b_cur-k_ep)/float(b_cur*(T_steps-1)),device=device);t_probs[0]=float(k_ep)/float(b_cur)
            sup_batch=None
            if args.probabilistic_mode in ('B','D','E'):
                sup_batch=[None]*b_cur;mean_t=torch.from_numpy(mean).to(device=motion.device,dtype=motion.dtype);std_t=torch.from_numpy(std).to(device=motion.device,dtype=motion.dtype)
                with torch.no_grad():joints_ep=recover_from_ric_torch(motion[ep_sel]*std_t+mean_t).cpu().numpy()
                for local_bi,bi in enumerate(ep_sel.tolist()):
                    L_bi=int(lengths[bi].item())
                    with preserve_non_cuda_rng():
                        sup_batch[bi]=infer_coherent_b6_supervision(b6_model,ui_mod,joints_ep[local_bi,:L_bi],ui_cfg,seed=state['step']*BATCH+bi)
            loss,obj_info=objective(latent,conds,lengths//4,recorded_motion=motion,supervision=sup_batch,t_seq=t_seq,timestep_probs=t_probs)
            stream = hashlib.sha256()
            stream.update(obj_info['t_seq'].cpu().numpy().tobytes())
            stream.update(obj_info['mask'].cpu().numpy().astype(np.uint8).tobytes())
            stream.update(obj_info['noise_seq'][:, ::4, ::16].contiguous().cpu().numpy().tobytes())
            if sup_batch is not None:
                for sup in sup_batch:
                    if sup is None:
                        stream.update(b'none')
                        continue
                    stream.update(sup['geom'].detach().cpu().numpy().tobytes())
                    for key in ('episodes_left', 'episodes_right'):
                        stream.update(repr(sup[key]).encode('utf-8'))
            with open(out/'stochastic_stream.sha256','a') as sf:
                sf.write(f'{state["step"]} {stream.hexdigest()}\n')
        elif args.endpoint_mode == 'A':
            loss = model.forward_loss(latent, conds, lengths // 4)
        else:
            b_cur = latent.shape[0]
            T_steps = model.DiffMLPs.train_diffusion.num_timesteps
            k_ep = min(args.endpoint_subset_size, b_cur)
            perm_b = torch.randperm(b_cur, device=device)
            ep_sel = perm_b[:k_ep]
            inter_sel = perm_b[k_ep:]
            t_seq = torch.empty((b_cur,), dtype=torch.long, device=device)
            t_seq[ep_sel] = 0
            t_seq[inter_sel] = torch.randint(1, T_steps, (b_cur - k_ep,), device=device)
            t_probs = torch.full((T_steps,), float(b_cur - k_ep) / float(b_cur * (T_steps - 1)), device=device)
            t_probs[0] = float(k_ep) / float(b_cur)

            sup_batch = None
            if args.endpoint_mode in ('C', 'D'):
                sup_batch = [None] * b_cur
                mean_t = torch.from_numpy(mean).to(device=motion.device, dtype=motion.dtype)
                std_t = torch.from_numpy(std).to(device=motion.device, dtype=motion.dtype)
                with torch.no_grad():
                    joints_ep = recover_from_ric_torch(motion[ep_sel] * std_t + mean_t).cpu().numpy()
                for local_bi, bi in enumerate(ep_sel.tolist()):
                    L_bi = int(lengths[bi].item())
                    sup_batch[bi] = infer_coherent_b6_supervision(
                        b6_model, ui_mod, joints_ep[local_bi, :L_bi], ui_cfg, seed=state['step'] * BATCH + bi
                    )
            loss, obj_info = objective(latent, conds, lengths // 4, supervision=sup_batch, t_seq=t_seq, timestep_probs=t_probs)
            sh = hashlib.sha256()
            sh.update(obj_info['t_seq'].cpu().numpy().tobytes())
            sh.update(obj_info['mask'].cpu().numpy().astype(np.uint8).tobytes())
            sh.update(obj_info['noise_seq'][:, ::4, ::16].contiguous().cpu().numpy().tobytes())
            with open(out / 'stochastic_stream.sha256', 'a') as sf:
                sf.write(f'{state["step"]} {sh.hexdigest()}\n')
        if not torch.isfinite(loss): raise FloatingPointError(f'nonfinite loss at {state["step"]}')
        loss.backward()
        grad_sq = torch.zeros((), device=device)
        for param in model.parameters():
            if param.grad is not None: grad_sq += param.grad.detach().float().square().sum()
        grad_norm = grad_sq.sqrt()
        if not torch.isfinite(grad_norm): raise FloatingPointError(f'nonfinite gradient at {state["step"]}')
        optimizer.step(); scheduler.step(); update_ema(model, ema, 0.9999)
        window_loss.append(loss.detach()); window_grad.append(grad_norm.detach()); window_n += 1
        if state['step'] % 50 == 0:
            rec = {'step':state['step'], 'epoch':state['epoch'], 'train_loss_mean50':float(torch.stack(window_loss).mean()),
                   'grad_norm_mean50':float(torch.stack(window_grad).mean()), 'lr':optimizer.param_groups[0]['lr'],
                   'updates_per_sec':window_n/max(time.time()-start,1e-6), 'gpu_memory_peak_bytes':torch.cuda.max_memory_allocated(device)}
            state['metrics']['train'].append(rec)
            with open(out/'train.jsonl','a') as f: f.write(json.dumps(rec)+'\n')
            print(json.dumps(rec), flush=True)
            (out/'status.json').write_text(json.dumps({'arm':args.arm,'step':state['step'],'epoch':state['epoch'],
                'latest_checkpoint':str(out/'latest.tar') if (out/'latest.tar').exists() else None,
                'gpu':state['provenance']['gpu'],'recent_train':[rec],
                'recent_validation':state['metrics']['validation'][-1:]},indent=2)+'\n')
            window_loss.clear(); window_grad.clear(); window_n=0; start=time.time()

        is_epoch_end = state['cursor'] >= len(train_ds) or len(train_ds)-state['cursor'] < BATCH
        if is_epoch_end:
            # The official loader drops the final partial batch.
            state['cursor'] = len(train_ds)
            model.eval(); vals=[]
            saved_val_rng = _save_rng_state()
            val_ids = torch.randperm(len(val_ds), generator=torch.Generator().manual_seed(SEED+state['epoch']))[:(len(val_ds)//BATCH)*BATCH].tolist()
            with torch.no_grad():
                for j in range(0,len(val_ids),BATCH):
                    cb, mm, ll = default_collate([val_ds[i] for i in val_ids[j:j+BATCH]])
                    mm=mm.float().to(device); ll=ll.to(device=device,dtype=torch.long)
                    zz=ae.encode(mm); vals.append(float(model.forward_loss(zz,cb,ll//4)))
            vr=float(np.mean(vals)); state['metrics']['validation'].append({'step':state['step'],'epoch':state['epoch'],'loss':vr})
            with open(out/'validation.jsonl','a') as f: f.write(json.dumps({'step':state['step'],'epoch':state['epoch'],'loss':vr})+'\n')
            print(json.dumps({'validation_step':state['step'],'epoch':state['epoch'],'loss':vr}),flush=True)
            if ep_panel is not None:
                ep_val_res = evaluate_endpoint_validation(
                    objective,
                    ep_panel['latents'].to(device),
                    ep_panel['captions'],
                    (ep_panel['lengths'] // 4).to(device),
                    ep_panel['supervision'],
                    ep_panel['mask'].to(device),
                    ep_panel['noise_seq'].to(device),
                    panel_sha256=ep_panel['panel_sha256'],
                )
                ep_val_rec = {'step': state['step'], 'epoch': state['epoch'], **ep_val_res}
                with open(out / 'endpoint_validation.jsonl', 'a') as ef:
                    ef.write(json.dumps(ep_val_rec) + '\n')
                print(json.dumps({'endpoint_validation': ep_val_rec}), flush=True)
            _restore_rng_state(saved_val_rng)
            model.train()
            state['cursor']=0
            if state['step'] < min(args.max_updates,TOTAL_UPDATES):
                state['epoch'] += 1; state['epoch_order']=torch.randperm(len(train_ds),generator=order_gen)

        state['rng']=rng_state(order_gen)
        if state['step'] % 5000 == 0 or state['step'] in MAJOR or state['step'] in args.save_milestone or state['step'] == min(args.max_updates,TOTAL_UPDATES):
            major=(state['step'] in MAJOR) or (state['step'] in args.save_milestone)
            name_ck=f'update{state["step"]:06d}.tar' if major else 'rolling.tar'
            checkpoint(model,ema,optimizer,scheduler,state,out/name_ck)
            link_latest(out/name_ck,out/'latest.tar')
            if major and (out/'rolling.tar').exists(): (out/'rolling.tar').unlink()
            print(json.dumps({'checkpoint':str(out/name_ck),'bytes':(out/name_ck).stat().st_size,'major':major}),flush=True)
            status={'arm':args.arm,'step':state['step'],'epoch':state['epoch'],'latest_checkpoint':str(out/'latest.tar'),
                    'gpu':state['provenance']['gpu'],'recent_train':state['metrics']['train'][-1:] ,'recent_validation':state['metrics']['validation'][-1:],
                    'storage':subprocess.check_output(['df','-h',str(out)],text=True).splitlines()[-1]}
            (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps({'complete':True,'step':state['step'],'arm':args.arm,'output':str(out)}),flush=True)


if __name__ == '__main__': main()
