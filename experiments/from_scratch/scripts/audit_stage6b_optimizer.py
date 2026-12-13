#!/usr/bin/env python3
"""Replay Stage 6 Arm C's first 16 saved training batches and audit updates.

This is a diagnostic replay on a temporary in-memory model. It never writes to
the Stage 6 checkpoint volume and never continues training. Per-update sample
and stochastic hashes must match the historical logs before a batch is marked
exact. Reversible AdamW updates are restored and verified after every scale.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

ROOT = Path(__file__).resolve().parents[3]
DIAG = ROOT / 'experiments/from_scratch/diagnostics/stage6b_optimizer_diagnostics'
OUT_DEFAULT = Path('/disk4/jaehoon/MARDM/analysis/stage6b_optimizer_diagnostics')
INITIAL = Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar')
STAGE6 = Path('/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA = Path('/disk4/jaehoon/HumanML3D')
ENDPOINTS = Path('/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6/endpoint_eval/stage6_endpoint_panel.json')
ALPHA = 129.76040575127476
BETA = 92720.4348400563
NORM_SCALE = 10240.0
MC_ENDPOINT = 8.0
SEED = 3407
BATCH_SIZE = 64
REPLAY_BATCHES = 16
SCALE_GRID = (0.0, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0)
SHARD_ROWS = 16


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def save_rng():
    return {
        'python': random.getstate(), 'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(), 'torch_cuda': torch.cuda.get_rng_state_all(),
    }


def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch_cpu'])
    if torch.cuda.is_available(): torch.cuda.set_rng_state_all(s['torch_cuda'])


def rng_digest(s=None):
    s = save_rng() if s is None else s
    h = hashlib.sha256()
    h.update(repr(s['python']).encode())
    h.update(repr(s['numpy'][:2]).encode()); h.update(s['numpy'][1].tobytes())
    h.update(s['torch_cpu'].numpy().tobytes())
    for x in s['torch_cuda']: h.update(x.cpu().numpy().tobytes())
    return h.hexdigest()


def sample_fingerprint(ids, captions, lengths, motion):
    h = hashlib.sha256()
    h.update(np.asarray(ids, dtype=np.int32).tobytes())
    h.update('\0'.join(captions).encode('utf-8'))
    h.update(lengths.numpy().tobytes())
    h.update(motion[:, ::4, ::8].contiguous().numpy().tobytes())
    return h.hexdigest()


def stochastic_fingerprint(t_seq, mask, noise_seq):
    h = hashlib.sha256()
    h.update(t_seq.detach().cpu().numpy().tobytes())
    h.update(mask.detach().cpu().numpy().astype(np.uint8).tobytes())
    h.update(noise_seq[:, ::4, ::16].contiguous().detach().cpu().numpy().tobytes())
    return h.hexdigest()


def read_stream(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) == 2: out[int(fields[0])] = fields[1]
    return out


def param_group(name):
    if name.startswith('DiffMLPs.'):
        if 'final_layer' in name: return 'prediction_output'
        return 'diffusion_mlp'
    if name.startswith('input_process') or name.startswith('position_enc'):
        return 'input_context_projection'
    if name.startswith('MARTransformer'): return 'transformer'
    if name.startswith('cond_emb') or name.startswith('contact_adapter'): return 'conditioning'
    return 'other'


def grad_stats(named_params, grads):
    groups = {'all': [0.0, 0], 'transformer': [0.0, 0], 'diffusion_mlp': [0.0, 0],
              'prediction_output': [0.0, 0], 'input_context_projection': [0.0, 0],
              'conditioning': [0.0, 0], 'other': [0.0, 0]}
    for (name, _), g in zip(named_params, grads):
        if g is None: continue
        v = float(g.detach().float().square().sum())
        groups['all'][0] += v; groups['all'][1] += g.numel()
        groups[param_group(name)][0] += v; groups[param_group(name)][1] += g.numel()
    return {k: {'norm': math.sqrt(v[0]), 'numel': v[1]} for k, v in groups.items()}


def pairwise_grad(grads):
    names = list(grads)
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            dot = 0.0; na = 0.0; nb = 0.0
            for ga, gb in zip(grads[a], grads[b]):
                if ga is None or gb is None: continue
                aa = ga.detach().float(); bb = gb.detach().float()
                dot += float((aa * bb).sum()); na += float(aa.square().sum()); nb += float(bb.square().sum())
            out[f'{a}_vs_{b}'] = {'dot': dot, 'cosine': dot / max(math.sqrt(na * nb), 1e-30),
                                  'norm_a': math.sqrt(na), 'norm_b': math.sqrt(nb)}
    return out


def trajectory_components(model, ae, target, recorded_motion, lengths_frames, valid, mask, pred, mean, std):
    """Re-evaluate the normalized trajectory NLL and expose position/accel parts."""
    from models.endpoint_reconstruction import recover_from_ric_torch
    from models.probabilistic_trajectory import trajectory_nll
    ep = torch.nonzero(lengths_frames > 0, as_tuple=False).flatten()
    # Caller passes only endpoint rows in this subroutine.
    coherent = torch.where(mask[..., None], pred, target)
    coherent = torch.where(valid[..., None], coherent, torch.zeros_like(coherent))
    feats = ae.decode(coherent.permute(0, 2, 1)) * std + mean
    target_world = recorded_motion * std + mean
    pj = recover_from_ric_torch(feats)
    tj = recover_from_ric_torch(target_world)
    n = len(lengths_frames)
    pos = []; acc = []; norm = []; nll = []; pos_rmse = []; vel_rmse = []; acc_rmse = []
    root_rmse = []; root_net = []; root_path = []; yaw_rmse = []; local_rmse = []
    for i in range(n):
        L = int(lengths_frames[i]); e = tj[i, :L] - pj[i, :L]
        tr = trajectory_nll(e, L, ALPHA, BETA)
        pos.append(0.5 * ALPHA * tr['position_energy'])
        acc.append(0.5 * BETA * tr['acceleration_energy'])
        norm.append(tr['normalizer']); nll.append(tr['nll'])
        pos_rmse.append(e.square().mean().sqrt())
        vel_err = pj[i, 1:L] - pj[i, :L-1] - (tj[i, 1:L] - tj[i, :L-1])
        vel_rmse.append(vel_err.square().mean().sqrt())
        ae_err = (pj[i, 2:L] - 2*pj[i, 1:L-1] + pj[i, :L-2]) - (tj[i, 2:L] - 2*tj[i, 1:L-1] + tj[i, :L-2])
        acc_rmse.append(ae_err.square().mean().sqrt() if L >= 3 else e.new_zeros(()))
        root_err = e[:, 0]
        root_rmse.append(root_err.square().mean().sqrt())
        root_net.append((pj[i, L-1, 0, [0, 2]] - pj[i, 0, 0, [0, 2]]) - (tj[i, L-1, 0, [0, 2]] - tj[i, 0, 0, [0, 2]]))
        root_path.append((pj[i, 1:L, 0, [0, 2]] - pj[i, :L-1, 0, [0, 2]]).norm(dim=-1).sum())
        local_rmse.append(e[:, 1:].square().mean().sqrt())
        yaw_rmse.append((feats[i, :L, 0] - target_world[i, :L, 0]).square().mean().sqrt())
    return {
        'features': feats, 'pred_joints': pj, 'target_joints': tj,
        'position_term': torch.stack(pos), 'acceleration_term': torch.stack(acc),
        'normalizer': torch.stack(norm), 'trajectory_nll': torch.stack(nll),
        'metrics': {'position_rmse_m': torch.stack(pos_rmse), 'velocity_rmse_m_per_frame': torch.stack(vel_rmse),
                    'acceleration_rmse_m_per_frame2': torch.stack(acc_rmse), 'root_joint_rmse_m': torch.stack(root_rmse),
                    'root_net_displacement_error_xz_m': torch.stack(root_net).norm(dim=-1),
                    'root_path_length_m': torch.stack(root_path), 'root_angular_feature_rmse': torch.stack(yaw_rmse),
                    'local_joint_rmse_m': torch.stack(local_rmse)},
    }


def moments_summary(optimizer, named_params):
    by = {}
    step_values = set()
    for name, p in named_params:
        st = optimizer.state.get(p)
        if not st: continue
        step = st['step']; step_values.add(int(step.item()) if torch.is_tensor(step) else int(step))
        g = by.setdefault(param_group(name), {'exp_avg_sq': 0.0, 'exp_avg_sq_sq': 0.0, 'exp_avg_sq_count': 0,
                                               'exp_avg': 0.0, 'exp_avg_count': 0})
        if 'exp_avg' in st:
            m = st['exp_avg'].detach().float()
            g['exp_avg'] += float(m.square().sum()); g['exp_avg_count'] += m.numel()
        if 'exp_avg_sq' in st:
            v = st['exp_avg_sq'].detach().float()
            g['exp_avg_sq'] += float(v.sum()); g['exp_avg_sq_sq'] += float(v.square().sum()); g['exp_avg_sq_count'] += v.numel()
    return {'steps': sorted(step_values), 'groups': {
        k: {'exp_avg_norm': math.sqrt(v['exp_avg']),
            'exp_avg_sq_mean': v['exp_avg_sq'] / max(v['exp_avg_sq_count'], 1),
            'exp_avg_sq_rms': math.sqrt(v['exp_avg_sq_sq'] / max(v['exp_avg_sq_count'], 1)),
            'count': v['exp_avg_count']} for k, v in by.items()}}


def optimizer_digest(optimizer, named_params):
    h = hashlib.sha256()
    for name, p in named_params:
        st = optimizer.state.get(p, {})
        h.update(name.encode())
        step = st.get('step', 0)
        h.update(str(float(step.item()) if torch.is_tensor(step) else step).encode())
        for k in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            if k in st:
                h.update(k.encode()); h.update(st[k].detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def json_clean(x):
    if isinstance(x, dict): return {str(k): json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [json_clean(v) for v in x]
    if torch.is_tensor(x): return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    return x


def save_tensor_archives(out_dir, step, arrays, metadata, rows_per_shard=8):
    """Write small, independently portable ZIP tensor shards (<18 MB each)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(next(iter(arrays.values())))
    written=[]
    for lo in range(0,n,rows_per_shard):
        hi=min(lo+rows_per_shard,n)
        path=out_dir/f'stage6b_step{step:06d}_rows{lo:02d}-{hi:02d}.zip'
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zf:
            zf.writestr('manifest.json',json.dumps({**metadata,'row_start':lo,'row_end':hi},indent=2))
            for key,array in arrays.items():
                bio=io.BytesIO(); np.save(bio,np.asarray(array[lo:hi]),allow_pickle=False)
                zf.writestr(f'{key}.npy',bio.getvalue())
        size=path.stat().st_size
        if size>=18_000_000: raise RuntimeError(f'tensor archive exceeds 18 MB: {path} ({size})')
        written.append({'path':str(path),'bytes':size,'rows':[lo,hi]})
    return written


def derivative_terms(error, length, sigma_velocity_sq, sigma_acceleration_sq):
    """Marginal Gaussian NLLs for D1(e) and D2(Pe), in metres/frame units."""
    n = int(length)
    e = error[:n]
    velocity = e[1:] - e[:-1]
    rel = e[:, 1:] - e[:, :1]
    acceleration = rel[2:] - 2.0 * rel[1:-1] + rel[:-2]
    nv, na = velocity.numel(), acceleration.numel()
    lv = 0.5 * (velocity.square().sum() / sigma_velocity_sq + nv * math.log(2 * math.pi * sigma_velocity_sq))
    la = 0.5 * (acceleration.square().sum() / sigma_acceleration_sq + na * math.log(2 * math.pi * sigma_acceleration_sq))
    return lv, la, velocity, acceleration


def clone_module_state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def module_state_equal(module, state):
    now = module.state_dict()
    return all(torch.equal(now[k], v) for k, v in state.items())


def optimizer_state_equal(optimizer, snapshot):
    current = optimizer.state_dict()
    if current['param_groups'] != snapshot['param_groups']: return False
    if current['state'].keys() != snapshot['state'].keys(): return False
    for pid, st in snapshot['state'].items():
        cur = current['state'][pid]
        if cur.keys() != st.keys(): return False
        for key, value in st.items():
            other = cur[key]
            if torch.is_tensor(value):
                if not torch.equal(value.detach().cpu(), other.detach().cpu()): return False
            elif value != other: return False
    return True


def optimizer_state_cpu_snapshot(optimizer):
    raw=optimizer.state_dict()
    return {'param_groups':copy.deepcopy(raw['param_groups']),
            'state':{pid:{k:(v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v))
                          for k,v in st.items()} for pid,st in raw['state'].items()}}


def norm_and_dot(a, b):
    dot = 0.0; na = 0.0; nb = 0.0
    for x, y in zip(a, b):
        if x is None or y is None: continue
        x = x.detach().float(); y = y.detach().float()
        dot += float((x * y).sum()); na += float(x.square().sum()); nb += float(y.square().sum())
    return {'dot': dot, 'norm_a': math.sqrt(na), 'norm_b': math.sqrt(nb),
            'cosine': dot / max(math.sqrt(na * nb), 1e-30)}


def eval_fixed_batch(model, ae, diff, batch, mean, std, sigma_v, sigma_a, alpha, beta):
    """Evaluate fixed source/held-out data without changing any RNG state."""
    from models.MARDM import lengths_to_mask
    from models.endpoint_reconstruction import recover_from_ric_torch, compute_ddpm_vlb_terms
    from models.probabilistic_trajectory import trajectory_nll
    z = batch['latent']; t_seq = batch['t_seq']; noise = batch['noise']; valid = batch['valid']
    inp = batch['input']; captions = batch['captions']; lengths = batch['lengths']
    b, l, d = z.shape
    lens = lengths // 4
    with torch.no_grad():
        cond = model.encode_text(captions)
        zc = model.forward(inp, cond, ~valid, force_mask=False)
        t = t_seq[:, None].expand(b, l).reshape(-1)
        xt = diff.q_sample(z.reshape(-1, d), t, noise=noise.reshape(-1, d))
        pred = model.DiffMLPs.net(xt, t, c=zc.reshape(-1, zc.shape[-1])).reshape(b, l, d)
        vlb = compute_ddpm_vlb_terms(diff, z.reshape(-1, d), xt, pred.reshape(-1, d), t)
        step = vlb['step_nll'].reshape(b, l)
        endpoint = t_seq == 0
        coherent = torch.where(batch['mask'][..., None], pred, z)
        coherent = torch.where(valid[..., None], coherent, torch.zeros_like(coherent))
        feats = ae.decode(coherent.permute(0, 2, 1)) * std + mean
        target_feats = batch['recorded_motion'] * std + mean
        joints = recover_from_ric_torch(feats)
        target_joints = recover_from_ric_torch(target_feats)
        rows = []
        for i in range(b):
            n = int(lengths[i])
            if n <= 0: continue
            vlb_value=float((step[i] * batch['mask'][i].float()).sum())
            if 'endpoint_eval_mask' in batch and not bool(batch['endpoint_eval_mask'][i]):
                row={'vlb':vlb_value,'is_endpoint_t0':False}
                if 'ids' in batch: row['motion_id']=batch['ids'][i]
                if 'sample_indices' in batch: row['dataset_index']=batch['sample_indices'][i]
                rows.append(row)
                continue
            e = target_joints[i, :n] - joints[i, :n]
            lv, la, _, _ = derivative_terms(e, n, sigma_v, sigma_a)
            tr = trajectory_nll(e, n, alpha, beta)
            pos_rmse = float(e.square().mean().sqrt())
            v_rmse = float((e[1:] - e[:-1]).square().mean().sqrt())
            ar = e[:, 1:] - e[:, :1]
            a_rmse = float((ar[2:] - 2 * ar[1:-1] + ar[:-2]).square().mean().sqrt()) if n >= 3 else 0.0
            root_path = float(joints[i, 1:n, 0][:, [0, 2]].sub(joints[i, :n-1, 0][:, [0, 2]]).norm(dim=-1).sum())
            target_path = float(target_joints[i, 1:n, 0][:, [0, 2]].sub(target_joints[i, :n-1, 0][:, [0, 2]]).norm(dim=-1).sum())
            row={'position_rmse_m': pos_rmse, 'velocity_rmse_m_per_frame': v_rmse,
                         'root_relative_acceleration_rmse_m_per_frame2': a_rmse,
                         'root_path_length_m': root_path, 'target_root_path_length_m': target_path,
                         'trajectory_nll': float(tr['nll']), 'velocity_nll': float(lv),
                         'acceleration_nll': float(la), 'vlb': vlb_value}
            if 'ids' in batch: row['motion_id']=batch['ids'][i]
            if 'sample_indices' in batch: row['dataset_index']=batch['sample_indices'][i]
            if 'endpoint_eval_mask' in batch: row['is_endpoint_t0']=bool(batch['endpoint_eval_mask'][i])
            if 'contexts' in batch: row['context']=batch['contexts'][i]
            rows.append(row)
        return rows


def prepare_heldout_batch(model, ae, device):
    """Recreate the fixed Stage 5 held-out panel/context/noise inputs."""
    spec = importlib.util.spec_from_file_location('stage5_e2_heldout', ROOT/'experiments/from_scratch/scripts/run_stage5_denoiser_validation.py')
    stage5 = importlib.util.module_from_spec(spec); sys.modules[spec.name]=stage5; spec.loader.exec_module(stage5)
    motion,lengths,norm,items,cal_indices,held_indices,mean,std=stage5.prepare(device)
    stored = json.loads((ROOT/'experiments/from_scratch/diagnostics/probabilistic_trajectory_likelihood/calibration_C.json').read_text())
    held_indices = stored['evaluation_indices']
    rows=[]
    with torch.no_grad():
        for i in held_indices:
            z=ae.encode(torch.as_tensor(norm[i:i+1],device=device,dtype=torch.float32)).permute(0,2,1).contiguous()
            for kind in ('partial','all_mask'):
                valid=torch.arange(z.shape[1],device=device)[None,:] < (int(lengths[i])//4)
                gen=torch.Generator(device=device).manual_seed(99107+i)
                inp,mask=stage5.context_input(model,z,valid,gen,kind)
                ng=torch.Generator(device=device).manual_seed(99107+i+1_000_003)
                noise=torch.randn(z.shape,generator=ng,device=device,dtype=z.dtype)
                rows.append({'latent':z,'valid':valid,'input':inp,'mask':mask,'noise':noise,
                    'length':int(lengths[i]),'caption':items[i]['caption'],'id':items[i]['id'],
                    'motion':torch.as_tensor(norm[i:i+1],device=device,dtype=torch.float32),
                    'context':kind,'panel_index':int(i)})
    return {
        'latent':torch.cat([r['latent'] for r in rows]),
        'valid':torch.cat([r['valid'] for r in rows]),
        'input':torch.cat([r['input'] for r in rows]),
        'mask':torch.cat([r['mask'] for r in rows]),
        'noise':torch.cat([r['noise'] for r in rows]),
        't_seq':torch.zeros(len(rows),dtype=torch.long,device=device),
        'lengths':torch.tensor([r['length'] for r in rows],device=device),
        'captions':[r['caption'] for r in rows],
        'ids':[r['id'] for r in rows], 'contexts':[r['context'] for r in rows],
        'recorded_motion':torch.cat([r['motion'] for r in rows]),
        'panel_indices':[r['panel_index'] for r in rows],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', type=Path, default=OUT_DEFAULT)
    ap.add_argument('--skip-reversible', action='store_true')
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    if device.type == 'cuda': torch.cuda.set_device(device)

    from models.AE import AE_models
    from models.MARDM import MARDM_models, lengths_to_mask
    from models.probabilistic_endpoint_objective import ProbabilisticEndpointObjective
    from models.endpoint_reconstruction import compute_ddpm_vlb_terms, recover_from_ric_torch
    from models.probabilistic_trajectory import trajectory_nll
    from utils.datasets import Text2MotionDataset
    from utils.train_utils import update_ema
    from torch.utils.data._utils.collate import default_collate

    args.out.mkdir(parents=True, exist_ok=True)
    diag_dir = ROOT / 'experiments/from_scratch/diagnostics/probabilistic_trajectory_likelihood'
    cal = json.loads((diag_dir / 'derivative_likelihood_calibration.json').read_text())
    sigma_v = cal['calibrations']['world_velocity']['variance']
    sigma_a = cal['calibrations']['root_relative_acceleration']['variance']
    data_root = Path('/disk4/jaehoon/HumanML3D')
    mean_np = np.load(data_root / 'Mean.npy'); std_np = np.load(data_root / 'Std.npy')
    mean = torch.as_tensor(mean_np, device=device, dtype=torch.float32)
    std = torch.as_tensor(std_np, device=device, dtype=torch.float32)
    ds = Text2MotionDataset(mean_np, std_np, str(data_root/'train.txt'), 't2m',
        str(data_root/'new_joint_vecs'), str(data_root/'texts'), 4, 196, 20, evaluation=False)

    # Use the exact raw model + inherited optimizer/scheduler snapshot before update 101001.
    ck = torch.load(INITIAL, map_location='cpu', weights_only=False)
    initial_sha=file_sha(INITIAL)
    ae = AE_models['AE_Model'](input_width=67).to(device)
    ae_ck = torch.load(AE_PATH, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ck['ae']); ae.eval().requires_grad_(False)
    model = MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width, cond_mode='text', diffmlps_predict_xstart=True).to(device)
    model.load_state_dict(ck['mardm'], strict=False); model.train()
    ema = copy.deepcopy(model).eval()
    ema.load_state_dict(ck['ema_mardm'], strict=False); ema.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.9, 0.99), weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50000], gamma=.1)
    optimizer.load_state_dict(ck['opt_mardm']); scheduler.load_state_dict(ck['scheduler'])
    generator = torch.Generator(device='cpu').manual_seed(3407 + 101)
    generator.set_state(ck['rng']['order_generator'])
    order = ck['epoch_order']
    cursor = int(ck['cursor'])
    rng = ck['rng']
    random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch_cpu'])
    if device.type == 'cuda':
        saved_cuda = rng['torch_cuda']
        torch.cuda.set_rng_state(saved_cuda[device.index or 0], device=device)

    obj = ProbabilisticEndpointObjective(model, ae, mean, std, mode='C', alpha=ALPHA, beta=BETA,
                                        endpoint_subset_size=8, norm_scale=NORM_SCALE)
    diff = model.DiffMLPs.train_diffusion
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    stream_expected = read_stream(STAGE6/'arm_C'/'stochastic_stream.sha256')
    sample_expected = read_stream(STAGE6/'arm_C'/'sample_stream.sha256')
    records = []; exact_all = True; first_batch_for_update = None; first_grads = None; first_losses = None
    first_actual_update_delta=None; first_optimizer_state=None; first_scheduler_state=None; first_actual_grad_match=None
    objective_captures = {}

    def net_hook(mod, inputs, output):
        objective_captures['xt'] = inputs[0]
        objective_captures['t_flat'] = inputs[1]
        objective_captures['pred'] = output

    net_handle = model.DiffMLPs.net.register_forward_hook(net_hook)
    original_model_forward = model.forward
    def captured_model_forward(*inputs, **kwargs):
        objective_captures['model_input'] = inputs[0].detach().clone()
        objective_captures['padding_mask'] = inputs[2].detach().clone()
        return original_model_forward(*inputs, **kwargs)
    model.forward = captured_model_forward
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    base_start = time.time()
    tensor_manifest=[]
    for ib in range(REPLAY_BATCHES):
        batch_ids = order[cursor:cursor+BATCH_SIZE].tolist(); cursor += BATCH_SIZE
        crop_starts=[]; original_randint=random.randint
        def tracked_randint(a,b):
            value=original_randint(a,b); crop_starts.append(value); return value
        random.randint=tracked_randint
        try: captions, motion_cpu, lengths_cpu = default_collate([ds[i] for i in batch_ids])
        finally: random.randint=original_randint
        motion = motion_cpu.detach().float().to(device); lengths = lengths_cpu.to(device=device, dtype=torch.long)
        with torch.no_grad(): latent_ch = ae.encode(motion)
        latent = latent_ch.permute(0, 2, 1).contiguous()
        sample_hash = sample_fingerprint(batch_ids, captions, lengths_cpu, motion_cpu)
        step_id = int(ck['total_it']) + ib + 1
        perm_b = torch.randperm(BATCH_SIZE, device=device); ep_sel = perm_b[:8]; inter_sel = perm_b[8:]
        t_seq = torch.empty((BATCH_SIZE,), dtype=torch.long, device=device)
        t_seq[ep_sel] = 0
        t_seq[inter_sel] = torch.randint(1, diff.num_timesteps, (BATCH_SIZE-8,), device=device)
        t_probs = torch.full((diff.num_timesteps,), float(BATCH_SIZE-8)/(BATCH_SIZE*(diff.num_timesteps-1)), device=device)
        t_probs[0] = 8.0/BATCH_SIZE
        optimizer.zero_grad(set_to_none=True); objective_captures.clear()
        loss, info = obj(latent_ch, captions, lengths//4, recorded_motion=motion,
                         supervision=None, t_seq=t_seq, timestep_probs=t_probs)
        stream_hash = stochastic_fingerprint(info['t_seq'], info['mask'], info['noise_seq'])
        exact = sample_expected.get(step_id) == sample_hash and stream_expected.get(step_id) == stream_hash
        exact_all &= exact
        if 'pred' not in objective_captures: raise RuntimeError('failed to capture denoiser prediction')
        predflat = objective_captures['pred']; pred = predflat.reshape_as(latent)
        xt = objective_captures['xt'].reshape_as(latent)
        valid = lengths_to_mask(lengths//4, latent.shape[1])
        mc = 1.0 / t_probs[t_seq]
        vlb_terms = compute_ddpm_vlb_terms(diff, latent.reshape(-1, latent.shape[-1]), xt.reshape(-1, latent.shape[-1]),
                                          predflat, objective_captures['t_flat'])
        seq_vlb = ((vlb_terms['L_T'].reshape_as(valid) + mc[:,None]*vlb_terms['step_nll'].reshape_as(valid))*info['mask'].float()).sum(1)
        loss_vlb = seq_vlb.mean()/NORM_SCALE
        ep = torch.nonzero(t_seq == 0, as_tuple=False).flatten()
        coherent = torch.where(info['mask'][...,None], pred, latent)
        coherent = torch.where(valid[...,None], coherent, torch.zeros_like(coherent))
        decoded = ae.decode(coherent[ep].permute(0,2,1))*std+mean
        target_features = motion[ep]*std+mean
        joints = recover_from_ric_torch(decoded); target_joints = recover_from_ric_torch(target_features)
        seq_tr=[]; seq_pos=[]; seq_acc=[]; seq_vel=[]; seq_accm=[]
        for j, bi in enumerate(ep.tolist()):
            nf=int(lengths[bi].item()); error=target_joints[j,:nf]-joints[j,:nf]
            tr=trajectory_nll(error,nf,ALPHA,BETA)
            lv,la,_,_=derivative_terms(error,nf,sigma_v,sigma_a)
            seq_tr.append(tr['nll']); seq_pos.append(.5*ALPHA*tr['position_energy']); seq_acc.append(.5*BETA*tr['acceleration_energy'])
            seq_vel.append(lv); seq_accm.append(la)
        motion_full = torch.zeros(BATCH_SIZE,device=device)
        motion_pos = torch.zeros_like(motion_full); motion_acc = torch.zeros_like(motion_full)
        motion_vel = torch.zeros_like(motion_full); motion_accm = torch.zeros_like(motion_full)
        motion_full[ep]=torch.stack(seq_tr); motion_pos[ep]=torch.stack(seq_pos); motion_acc[ep]=torch.stack(seq_acc)
        motion_vel[ep]=torch.stack(seq_vel); motion_accm[ep]=torch.stack(seq_accm)
        losses = {
            'vlb': loss_vlb,
            'vlb_plus_position_component': loss_vlb+(mc*motion_pos).mean()/NORM_SCALE,
            'vlb_plus_acceleration_component': loss_vlb+(mc*motion_acc).mean()/NORM_SCALE,
            'vlb_plus_trajectory_joint': loss_vlb+(mc*motion_full).mean()/NORM_SCALE,
            'vlb_plus_world_velocity_marginal': loss_vlb+(mc*motion_vel).mean()/NORM_SCALE,
            'vlb_plus_root_relative_acceleration_marginal': loss_vlb+(mc*motion_accm).mean()/NORM_SCALE,
        }
        latent_grads={}; grad_vectors={}; grad_records={}; feature_grad_records={}
        for key, scalar in losses.items():
            gg = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)
            grad_vectors[key]=gg
            grad_records[key]=grad_stats(named,gg)
            latent_grads[key]=torch.autograd.grad(scalar,predflat,retain_graph=True)[0].reshape_as(latent).detach().cpu().half().numpy()
            fg=torch.autograd.grad(scalar,decoded,retain_graph=True,allow_unused=True)[0]
            if fg is not None:
                feature_grad_records[key]={
                    'root_angular_feature_norm':float(fg[...,0].float().norm()),
                    'root_horizontal_translation_feature_norm':float(fg[...,1:3].float().norm()),
                    'root_height_feature_norm':float(fg[...,3].float().norm()),
                    'local_joint_feature_norm':float(fg[...,4:67].float().norm()),
                    'all_decoded_feature_norm':float(fg.float().norm())}
            else: feature_grad_records[key]=None
        if ib == 0:
            first_grads={k:[None if g is None else g.detach().cpu().clone() for g in gs] for k,gs in grad_vectors.items()}
            first_losses={k:float(v.detach()) for k,v in losses.items()}
            first_batch_for_update={'ids':[ds.name_list[i] for i in batch_ids],'dataset_indices':batch_ids,
                'captions':captions,'lengths':lengths.detach().clone(),'motion':motion.detach().clone(),
                'latent':latent.detach().clone(),'mask':info['mask'].detach().clone(),'valid':valid.detach().clone(),
                't_seq':t_seq.detach().clone(),'noise':info['noise_seq'].detach().clone(),'xt':xt.detach().clone(),
                'pred':pred.detach().clone(),'latent_grads':latent_grads,
                'input':objective_captures['model_input'].detach().clone()}
        loss.backward()
        if ib==0:
            first_actual_grad_match=norm_and_dot(
                [None if p.grad is None else p.grad.detach() for p in params],
                grad_vectors['vlb_plus_trajectory_joint'])
            first_optimizer_state=optimizer_state_cpu_snapshot(optimizer)
            first_scheduler_state=copy.deepcopy(scheduler.state_dict())
        before = [p.detach().clone() for p in params]
        optimizer.step(); scheduler.step()
        ema_gap_sq=0.0; ema_param_sq=0.0; ema_named=dict(ema.named_parameters())
        for name,p in named:
            ep=ema_named[name]
            ema_gap_sq+=float((p.detach().float()-ep.detach().float()).square().sum())
            ema_param_sq+=float(ep.detach().float().square().sum())
        update_ema(ema, model, .9999)
        delta_norm=0.0; param_norm=0.0; group_delta={}
        for (name,p),old in zip(named,before):
            d=p.detach()-old; delta_norm+=float(d.float().square().sum()); param_norm+=float(old.float().square().sum())
            g=group_delta.setdefault(param_group(name),[0.0,0]);g[0]+=float(d.float().square().sum());g[1]+=p.numel()
        if ib==0: first_actual_update_delta=[(p.detach()-old).cpu().clone() for p,old in zip(params,before)]
        del before
        rec={'step':step_id,'exact_sample_and_noise_stream_match':exact,'sample_sha256':sample_hash,
             'stochastic_sha256':stream_hash,'loss_total':float(loss.detach()),
             'gradient_norm_actual':float(torch.sqrt(sum((p.grad.detach().float().square().sum() for p in params if p.grad is not None),torch.zeros((),device=device)))),
             'parameter_update_norm':math.sqrt(delta_norm),'relative_parameter_update':math.sqrt(delta_norm)/max(math.sqrt(param_norm),1e-30),
             'ema_relative_parameter_update_estimate':(1-.9999)*math.sqrt(ema_gap_sq)/max(math.sqrt(ema_param_sq),1e-30),
             'optimizer_moments':moments_summary(optimizer,named),'lr_after_scheduler':optimizer.param_groups[0]['lr'],
             'gradient_component_norms':grad_records,'gradient_pairwise':pairwise_grad(grad_vectors),
             'decoded_feature_gradient_norms':feature_grad_records,
             'parameter_update_norm_by_module_group':{k:math.sqrt(v[0]) for k,v in group_delta.items()},
             'reconstructed_C_objective_abs_error':abs(float(loss.detach())-float(losses['vlb_plus_trajectory_joint'].detach())),
             'effective_update_to_gradient_norm_ratio':math.sqrt(delta_norm)/max(float(torch.sqrt(sum((p.grad.detach().float().square().sum() for p in params if p.grad is not None),torch.zeros((),device=device)))),1e-30),
             'per_motion':[
                 {'motion_key':ds.name_list[sid],'dataset_index':int(sid),'caption':captions[j],
                  'length_frames':int(lengths_cpu[j]),'timestep':int(t_seq[j]),
                  'valid_tokens':int(valid[j].sum()),'selected_tokens':int(info['mask'][j].sum()),
                  'sequence_vlb':float(seq_vlb[j]),'trajectory_nll_t0':float(motion_full[j]),
                  'position_energy_term_t0':float(motion_pos[j]),'joint_acceleration_energy_term_t0':float(motion_acc[j]),
                  'world_velocity_marginal_nll_t0':float(motion_vel[j]),
                  'root_relative_acceleration_marginal_nll_t0':float(motion_accm[j])}
                 for j,sid in enumerate(batch_ids)],
             'elapsed_sec':time.time()-base_start,
             'peak_cuda_memory_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None}
        records.append(rec)
        del grad_vectors, grad_records
        with torch.no_grad():
            all_decoded=ae.decode(coherent.permute(0,2,1))*std+mean
            all_joints=recover_from_ric_torch(all_decoded)
            recorded_physical=motion*std+mean
            recorded_joints=recover_from_ric_torch(recorded_physical)
        arrays={'target_latents':latent.detach().cpu().half().numpy(),
            'predicted_clean_latents':pred.detach().cpu().half().numpy(),
            'current_noisy_latents':xt.detach().cpu().half().numpy(),
            'diffusion_noise':info['noise_seq'].detach().cpu().half().numpy(),
            'masked_input_latents':objective_captures['model_input'].detach().cpu().half().numpy(),
            'valid_mask':valid.detach().cpu().numpy().astype(np.uint8),
            'selected_token_mask':info['mask'].detach().cpu().numpy().astype(np.uint8),
            'context_token_mask':(valid & ~info['mask']).detach().cpu().numpy().astype(np.uint8),
            'timestep_indices':t_seq.detach().cpu().numpy(),
            'frame_lengths':lengths_cpu.numpy().astype(np.int16),
            'sample_indices':np.asarray(batch_ids,dtype=np.int32),
            'motion_keys':np.asarray([ds.name_list[i] for i in batch_ids]),
            'captions':np.asarray(captions),
            'crop_starts':np.asarray(crop_starts,dtype=np.int16),
            'recorded_normalized_motion':motion_cpu.numpy().astype(np.float16),
            'recorded_physical_motion':(motion_cpu.numpy()*std_np[None,None,:]+mean_np[None,None,:]).astype(np.float16),
            'recorded_world_joints':recorded_joints.detach().cpu().half().numpy(),
            'decoded_coherent_features_physical':all_decoded.detach().cpu().half().numpy(),
            'decoded_coherent_world_joints':all_joints.detach().cpu().half().numpy(),
            'inverse_timestep_probabilities':(1.0/t_probs[t_seq]).detach().cpu().numpy().astype(np.float32),
            'normalization_mean':mean_np.astype(np.float32),'normalization_std':std_np.astype(np.float32),
            **{f'latent_gradient_{k}':v for k,v in latent_grads.items()}}
        archive_meta={'training_step':step_id,'exact_sample_and_stochastic_stream_match':exact,
            'checkpoint_total_it':int(ck['total_it']),'checkpoint_sha256':initial_sha,
            'normalization_mean_sha256':file_sha(data_root/'Mean.npy'),'normalization_std_sha256':file_sha(data_root/'Std.npy'),
            'latent_layout':'[batch,49,512]','frame_feature_layout':'[batch,196,67]',
            'joint_layout':'[batch,196,22,3]','feature_units':'HumanML3D physical features before train normalization',
            'joint_units':'metres','gradient_precision':'float16 export; computed in float32 model precision'}
        tensor_manifest.extend(save_tensor_archives(args.out/'tensor_archives',step_id,arrays,archive_meta))
        if ib%4==3: print(f'replayed {ib+1}/{REPLAY_BATCHES}; exact={exact_all}',flush=True)
    net_handle.remove()
    model.forward = original_model_forward

    reversible=[]
    if not args.skip_reversible and first_grads is not None:
        # Fixed source batch from the exact first training batch. Dropout is disabled for
        # response measurement; all MAR masks and DDPM noise are held fixed.
        base_state=clone_module_state(model)
        # Model has advanced 16 updates by this point. Restore the exact pre-step state from
        # the initialization checkpoint in-place, including the inherited AdamW state.
        model.load_state_dict(ck['mardm'],strict=False); optimizer.load_state_dict(first_optimizer_state); scheduler.load_state_dict(first_scheduler_state)
        eval_model_state=clone_module_state(model); opt_state=copy.deepcopy(first_optimizer_state); sched_state=copy.deepcopy(first_scheduler_state); rng_before=save_rng()
        start_step_batch=first_batch_for_update
        # For intervention attribution, construct each actual AdamW delta from the same
        # checkpoint and state. One direction is evaluated along the requested scale grid.
        start_step_batch['recorded_motion']=start_step_batch['motion']
        start_step_batch['mask']=start_step_batch['mask']; start_step_batch['noise']=start_step_batch['noise']
        # Adam deltas depend only on gradients and inherited moments. Snapshot all original
        # parameters before stepping each candidate, then restore and verify byte equality.
        param_start=[p.detach().clone() for p in params]
        model.eval()
        source_batch={**start_step_batch,'recorded_motion':start_step_batch['motion']}
        source_batch['ids']=start_step_batch['ids']
        source_batch['sample_indices']=start_step_batch['dataset_indices']
        source_batch['endpoint_eval_mask']=(start_step_batch['t_seq']==0)
        heldout_batch=prepare_heldout_batch(model,ae,device)
        model.eval(); ema.eval()
        baseline_eval={
            'raw_source_eval':eval_fixed_batch(model,ae,diff,source_batch,mean,std,sigma_v,sigma_a,ALPHA,BETA),
            'ema_source_eval':eval_fixed_batch(ema,ae,ema.DiffMLPs.train_diffusion,source_batch,mean,std,sigma_v,sigma_a,ALPHA,BETA),
            'raw_heldout_eval':eval_fixed_batch(model,ae,diff,heldout_batch,mean,std,sigma_v,sigma_a,ALPHA,BETA),
            'ema_heldout_eval':eval_fixed_batch(ema,ae,ema.DiffMLPs.train_diffusion,heldout_batch,mean,std,sigma_v,sigma_a,ALPHA,BETA),
        }
        delta_specs={}
        actual_update_equivalence=None
        for variant, grads in first_grads.items():
            variant_rng=save_rng()
            for p, old in zip(params,param_start): p.data.copy_(old)
            optimizer.load_state_dict(opt_state); optimizer.zero_grad(set_to_none=True)
            for p,g in zip(params,grads): p.grad=None if g is None else g.to(device=device).detach().clone()
            optimizer.step()
            delta=[(p.detach()-old).cpu().clone() for p,old in zip(params,param_start)]
            opt_after=optimizer_digest(optimizer,named)
            delta_specs[variant]={'delta':delta,'optimizer_digest':opt_after,
                'delta_norm':math.sqrt(sum(float(dv.float().square().sum()) for dv in delta))}
            if variant=='vlb_plus_trajectory_joint' and first_actual_update_delta is not None:
                diffs=[a-b for a,b in zip(delta,first_actual_update_delta)]
                actual_update_equivalence={
                    'reversible_delta_norm':delta_specs[variant]['delta_norm'],
                    'recorded_training_delta_norm':math.sqrt(sum(float(x.float().square().sum()) for x in first_actual_update_delta)),
                    'difference_norm':math.sqrt(sum(float(x.float().square().sum()) for x in diffs)),
                    'difference_over_recorded_norm':math.sqrt(sum(float(x.float().square().sum()) for x in diffs))/max(math.sqrt(sum(float(x.float().square().sum()) for x in first_actual_update_delta)),1e-30),
                    'cosine':norm_and_dot(delta,first_actual_update_delta)['cosine']}
            for p,old in zip(params,param_start): p.data.copy_(old)
            optimizer.load_state_dict(opt_state)
            if (not module_state_equal(model,eval_model_state) or not optimizer_state_equal(optimizer,opt_state)
                    or rng_digest()!=rng_digest(variant_rng)):
                raise RuntimeError(f'failed exact restore after reversible variant {variant}')
        # One bounded optimizer-state attribution: same joint objective gradient,
        # same LR/betas/decay, but zeroed Adam moments. Only the lambda=1 response is tested.
        joint_grads=first_grads['vlb_plus_trajectory_joint']
        for p,old in zip(params,param_start): p.data.copy_(old)
        fresh=torch.optim.AdamW(params,lr=opt_state['param_groups'][0]['lr'],betas=(.9,.99),weight_decay=1e-5)
        fresh.zero_grad(set_to_none=True)
        for p,g in zip(params,joint_grads): p.grad=None if g is None else g.to(device=device).detach().clone()
        fresh.step()
        delta_specs['vlb_plus_trajectory_joint_zero_moments']={
            'delta':[(p.detach()-old).cpu().clone() for p,old in zip(params,param_start)],
            'optimizer_digest':'fresh AdamW state; step 0->1',
            'delta_norm':math.sqrt(sum(float((p.detach()-old).float().square().sum()) for p,old in zip(params,param_start)))}
        for p,old in zip(params,param_start): p.data.copy_(old)
        optimizer.load_state_dict(opt_state)
        # Share the finite eval workload over all visible A6000s, including GPUs
        # currently holding idle vLLM allocations. No process is stopped or signalled.
        base_state_cpu={k:v.detach().cpu().clone() for k,v in eval_model_state.items()}
        ae_state_cpu={k:v.detach().cpu().clone() for k,v in ae.state_dict().items()}
        base_param_cpu=[p.detach().cpu().clone() for p in params]
        def cpu_batch(batch):
            return {k:(v.detach().cpu() if torch.is_tensor(v) else v) for k,v in batch.items()}
        source_cpu=cpu_batch(source_batch); heldout_cpu=cpu_batch(heldout_batch)
        visible=min(torch.cuda.device_count(),4) if device.type=='cuda' else 1
        device_ids=list(range(visible)) if device.type=='cuda' else [None]
        variants=list(delta_specs)
        assigned={i:variants[i::len(device_ids)] for i in range(len(device_ids))}
        def run_device_group(device_id):
            if device_id is None: local_device=torch.device('cpu')
            else: local_device=torch.device('cuda',device_id); torch.cuda.set_device(local_device)
            if device_id == (device.index or 0):
                local_model,local_ae=model,ae
            else:
                local_model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',diffmlps_predict_xstart=True).to(local_device)
                local_model.load_state_dict(base_state_cpu,strict=False)
                local_ae=AE_models['AE_Model'](input_width=67).to(local_device)
                local_ae.load_state_dict(ae_state_cpu); local_ae.eval().requires_grad_(False)
            local_model.eval()
            local_named=[(n,p) for n,p in local_model.named_parameters() if p.requires_grad]
            local_params=[p for _,p in local_named]
            local_base=[x.to(local_device) for x in base_param_cpu]
            local_source={k:(v.to(local_device) if torch.is_tensor(v) else v) for k,v in source_cpu.items()}
            local_held={k:(v.to(local_device) if torch.is_tensor(v) else v) for k,v in heldout_cpu.items()}
            local_mean=mean.detach().to(local_device); local_std=std.detach().to(local_device)
            local_diff=local_model.DiffMLPs.train_diffusion
            local_buffers=[b.detach().clone() for b in local_model.buffers()]
            local_rng=torch.cuda.get_rng_state(local_device) if local_device.type=='cuda' else torch.get_rng_state()
            ans=[]
            with torch.no_grad():
                for variant in assigned[device_id]:
                    dlist=[x.to(local_device) for x in delta_specs[variant]['delta']]
                    scales=[1.0] if variant.endswith('_zero_moments') else SCALE_GRID
                    for scale in scales:
                        for p,b0,dd in zip(local_params,local_base,dlist): p.copy_(b0+scale*dd)
                        src=eval_fixed_batch(local_model,local_ae,local_diff,local_source,local_mean,local_std,sigma_v,sigma_a,ALPHA,BETA)
                        held=eval_fixed_batch(local_model,local_ae,local_diff,local_held,local_mean,local_std,sigma_v,sigma_a,ALPHA,BETA)
                        ans.append({'variant':variant,'scale':scale,'device':str(local_device),
                            'direction_optimizer_digest':delta_specs[variant]['optimizer_digest'],
                            'delta_norm':delta_specs[variant]['delta_norm'],'source_metrics':src,'heldout_metrics':held})
                        for p,b0 in zip(local_params,local_base): p.copy_(b0)
                        now_rng=torch.cuda.get_rng_state(local_device) if local_device.type=='cuda' else torch.get_rng_state()
                        if any(not torch.equal(a,b) for a,b in zip(local_buffers,local_model.buffers())) or not torch.equal(local_rng,now_rng):
                            raise RuntimeError(f'buffer/RNG restoration failed on device {local_device}, {variant}, scale {scale}')
            return ans
        rng_before_workers=save_rng()
        with ThreadPoolExecutor(max_workers=len(device_ids)) as pool:
            futures=[pool.submit(run_device_group,i) for i in device_ids]
            for future in as_completed(futures): reversible.extend(future.result())
        restore_rng(rng_before_workers)
        reversible.sort(key=lambda r:(r['variant'],r['scale']))
        # Independently verify exact model and optimizer restoration against cloned snapshots.
        model.load_state_dict(ck['mardm'],strict=False); optimizer.load_state_dict(opt_state); scheduler.load_state_dict(sched_state); restore_rng(rng_before)
        restore_ok=module_state_equal(model,eval_model_state) and optimizer_state_equal(optimizer,opt_state) and scheduler.state_dict()==sched_state and rng_digest()==rng_digest(rng_before)
        model.train()
        # Paired metric changes relative to the no-update response for each direction.
        for variant in sorted(set(r['variant'] for r in reversible)):
            rows=[r for r in reversible if r['variant']==variant]
            zero=next((r for r in rows if r['scale']==0.0),None)
            if zero is None:
                ref_variant='vlb_plus_trajectory_joint'
                ref=next(r for r in reversible if r['variant']==ref_variant and r['scale']==1.0)
                r=rows[0]
                r['source_metrics_delta_vs_inherited_joint']=[{m:(x.get(m,0)-b.get(m,0)) for m in (
                    'position_rmse_m','velocity_rmse_m_per_frame','root_relative_acceleration_rmse_m_per_frame2',
                    'root_path_length_m','trajectory_nll','velocity_nll','acceleration_nll','vlb')}
                    for x,b in zip(r['source_metrics'],ref['source_metrics'])]
                r['heldout_metrics_delta_vs_inherited_joint']=[{m:(x.get(m,0)-b.get(m,0)) for m in (
                    'position_rmse_m','velocity_rmse_m_per_frame','root_relative_acceleration_rmse_m_per_frame2',
                    'root_path_length_m','trajectory_nll','velocity_nll','acceleration_nll','vlb')}
                    for x,b in zip(r['heldout_metrics'],ref['heldout_metrics'])]
                continue
            for r in rows:
                for key in ('source_metrics','heldout_metrics'):
                    base=zero[key]
                    r[key+'_delta_from_zero']=[{m:(x.get(m,0)-b.get(m,0)) for m in (
                        'position_rmse_m','velocity_rmse_m_per_frame','root_relative_acceleration_rmse_m_per_frame2',
                        'root_path_length_m','trajectory_nll','velocity_nll','acceleration_nll','vlb')}
                        for x,b in zip(r[key],base)]
    else:
        restore_ok=None

    (args.out/'stage6b_replay_results.json').write_text(json.dumps(json_clean({
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'checkpoint':str(INITIAL),'checkpoint_total_it':int(ck['total_it']),'device':str(device),
        'reversible_devices':[r['device'] for r in reversible],
        'sample_stream_exact_first16':all(r['exact_sample_and_noise_stream_match'] for r in records),
        'per_batch':records,'reversible_steps':reversible,'reversible_restoration_verified':restore_ok,
        'actual_vs_reversible_joint_update_equivalence':actual_update_equivalence,
        'actual_vs_reversible_gradient_equivalence':first_actual_grad_match,
        'initial_raw_vs_ema_eval':baseline_eval if not args.skip_reversible else None,
        'tensor_archives':tensor_manifest,
        'derivative_calibration_file':str(diag_dir/'derivative_likelihood_calibration.json'),
        'derivative_variances':{'world_velocity_m2_per_frame2':sigma_v,'root_relative_acceleration_m2_per_frame4':sigma_a},
        'normalization':{'mean_sha256':file_sha(data_root/'Mean.npy'),'std_sha256':file_sha(data_root/'Std.npy'),
                         'mean':mean_np.tolist(),'std':std_np.tolist()},
        'reversible_scale_grid':list(SCALE_GRID),
        'reversible_eval_mode':'model.eval(), frozen context input, noise and masks; source and Stage5 held-out observations',
        'limitations':['Derivative variances were fit from Stage5 Arm C EMA outputs on the fixed calibration split; their transfer to the raw training model is an audited assumption.',
                       'The panel is small (16 source-motion held-out IDs); results are diagnostic and do not establish native-generation benefit.',
                       'World velocity and root-relative acceleration are deterministic transforms of one residual. No joint independent-likelihood sum was tested.']
    }),indent=2,allow_nan=False)+'\n')
    print(json.dumps({'result':str(args.out/'stage6b_replay_results.json'),'exact_first16':all(r['exact_sample_and_noise_stream_match'] for r in records),
                      'reversible_count':len(reversible),'restored':restore_ok},indent=2),flush=True)


if __name__ == '__main__':
    import subprocess
    main()
