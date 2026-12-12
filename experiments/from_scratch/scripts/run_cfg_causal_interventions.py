#!/usr/bin/env python3
"""Matched, validation-only CFG interventions for MAR=1 and MAR=18.

Phases: calibrate (separate 8-motion development subset), b1 (64-motion panel),
b2 (single-transition paired branches under MAR=1), and b3 (early/late MAR).
All calibration objectives are realized norm budgets, never physical metrics.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
PANEL64 = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json')
PANEL256 = Path('/disk4/jaehoon/MARDM/analysis/cfg_projected_guidance/worktree/experiments/from_scratch/manifests/dev_panel_256.json')
OUT = Path('/disk4/jaehoon/MARDM/analysis/cfg_causal_intervention')
MODELS = ('B_VLB', 'C_VLB_physics')
SEEDS = (712046, 712047)
INTERVALS = {
    'early': tuple(range(0, 17)),
    'middle': tuple(range(17, 33)),
    'late': tuple(range(33, 50)),
}
MAR_GROUPS = {'early': tuple(range(0, 6)), 'late': tuple(range(12, 18))}


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def panel64():
    return sorted(json.loads(PANEL64.read_text()), key=lambda x: int(x['panel_index']))


def calibration_panel():
    fixed = panel64(); fixed_ids = {x['motion_id'] for x in fixed}
    items = json.loads(PANEL256.read_text())['items']
    independent = [x for x in items if x['motion_id'] not in fixed_ids]
    # Stratified deterministic selection across activities; never use fixed-panel rows.
    picked = []
    for category in ('walking', 'running', 'jumping', 'dancing', 'stationary', 'other'):
        row = next((x for x in independent if x.get('category') == category), None)
        if row is not None and row not in picked: picked.append(row)
    for row in independent:
        if len(picked) == 8: break
        if row not in picked: picked.append(row)
    picked = picked[:8]
    if len(picked) != 8 or fixed_ids.intersection(x['motion_id'] for x in picked):
        raise RuntimeError('could not form independent calibration subset')
    return picked


def bank_hash(bank):
    h = hashlib.sha256()
    for key, value in sorted(bank.items()):
        h.update(repr(key).encode()); h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


def new_noise_bank(mode, bank=None, device=None):
    # Reuse the exact protocol used by the completed CFG screen.
    from experiments.from_scratch.scripts.run_cfg_scheduling_screen import NoiseBank
    return NoiseBank(mode, bank=bank, device=device)


def load_inputs(rows, device):
    from models.AE import AE_models
    lengths = np.asarray([int(row['frames']) for row in rows], dtype=np.int32)
    lens = torch.as_tensor(lengths // 4, device=device)
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',
                                  map_location='cpu', weights_only=False)['ae'])
    ae.eval().to(device)
    means = np.load('/disk4/jaehoon/HumanML3D/Mean.npy')
    stds = np.load('/disk4/jaehoon/HumanML3D/Std.npy')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy')
    return [row['caption'] for row in rows], lens, lengths, ae, means, stds, eval_mean, eval_std


def install_noise_hooks(model, bank):
    original_cfg = model.forward_with_CFG
    outer = {'index': -1}
    def wrapped_cfg(*args, **kwargs):
        outer['index'] += 1
        bank.begin_outer(outer['index'])
        return original_cfg(*args, **kwargs)
    model.forward_with_CFG = wrapped_cfg
    original_sample = model.DiffMLPs.sample
    def wrapped_sample(z, temperature=1., cfg=1., mar_index=0, mar_steps=18,
                       cfg_schedule=None, guidance_recorder=None, cfg_intervention=None,
                       transition_callback=None, token_groups=None):
        return original_sample(z, temperature, cfg, mar_index=mar_index, mar_steps=mar_steps,
                               cfg_schedule=cfg_schedule, guidance_recorder=guidance_recorder,
                               cfg_intervention=cfg_intervention,
                               transition_callback=transition_callback, token_groups=token_groups)
    model.DiffMLPs.sample = wrapped_sample
    return original_cfg, original_sample, outer


def restore_noise_hooks(model, handles):
    model.forward_with_CFG, model.DiffMLPs.sample, _ = handles


def generate(model, captions, lens, mar_steps, seed, replay, intervention,
             collect_states=False, compare_states=None, return_output=False):
    from experiments.from_scratch.scripts.cfg_schedule import GuidanceBudgetRecorder
    recorder = GuidanceBudgetRecorder()
    states = {}
    def transition_callback(**event):
        key = (int(event['mar_index']), int(event['reverse_index']))
        if collect_states and (compare_states is None or key in compare_states) and key[1] in (8, 24, 41):
            half=event['x_t'].shape[0]//2
            states[(key,'x_t')] = event['x_t'][:half].cpu().numpy()
            states[(key,'mean')] = event['mean'][:half].cpu().numpy()
            if event.get('token_groups') is not None:
                states[(key,'token_groups')] = event['token_groups'].detach().cpu().numpy()
        if compare_states is not None and key in compare_states:
            current = event['x_t'][:event['x_t'].shape[0]//2].cpu().numpy()
            if not np.array_equal(current, compare_states[key]):
                raise AssertionError(f'counterfactual state diverged before intervention at {key}')
    order = {}
    handles = install_noise_hooks(model, replay)
    seed_all(seed)
    cfg_intervention = intervention if intervention is not None else {
        'name': 'paired_cfg1_control', 'scale': 1., 'reverse_indices': [], 'mar_indices': None}
    with replay, torch.inference_mode():
        latents = model.generate(captions, lens, timesteps=mar_steps, cond_scale=1., temperature=1.,
                                 guidance_recorder=recorder, cfg_intervention=cfg_intervention,
                                 iteration_callback=lambda s: order.setdefault('token_order', s['token_order'].detach().cpu().numpy()) if s['iteration'] == 0 else None,
                                 transition_callback=transition_callback if (collect_states or compare_states is not None) else None)
    restore_noise_hooks(model, handles)
    if not torch.isfinite(latents).all(): raise RuntimeError('nonfinite output')
    summary = recorder.summary()
    return latents, summary, states, sha(order['token_order'].tobytes())


def save_generation(label, model_name, seed, rows, mar_steps, model, inputs,
                    replay, intervention, states=False, compare_states=None):
    captions, lens, lengths, ae, train_mean, train_std, eval_mean, eval_std = inputs
    path = OUT / 'generations' / f'{model_name}_{label}_mar{mar_steps}_seed{seed}.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    latents, budget, captured, order_hash = generate(
        model, captions, lens, mar_steps, seed, replay, intervention,
        collect_states=states, compare_states=compare_states)
    state_file = None
    if captured:
        state_path = OUT / 'counterfactual_states' / f'{model_name}_{label}_mar{mar_steps}_seed{seed}.npz'
        state_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(state_path, **{f'{k[0][0]}_{k[0][1]}_{k[1]}': v for k,v in captured.items()})
        state_file = str(state_path)
    with torch.inference_mode(): decoded = ae.decode(latents).float().cpu().numpy()
    physical = decoded * train_std + train_mean
    eval_motions = np.zeros((len(rows), int(lengths.max()), 67), dtype=np.float32)
    for i, length in enumerate(lengths):
        eval_motions[i, :length] = (physical[i, :length] - eval_mean) / eval_std
    np.savez_compressed(path, latents=latents.detach().cpu().half().numpy(),
                        train_normalized_motions=decoded.astype(np.float32),
                        physical_motions=physical.astype(np.float32),
                        eval_normalized_motions=eval_motions,
                        motion_ids=np.asarray([r['motion_id'] for r in rows]),
                        panel_indices=np.asarray([r['panel_index'] for r in rows]),
                        lengths=lengths, captions=np.asarray(captions))
    reference_delta = None
    if label == 'cfg1' and mar_steps == 18 and len(rows) == 64:
        reference_path=Path('/disk4/jaehoon/MARDM/analysis/cfg_scheduling/phaseB64') / f'{model_name}_cfg1_seed{seed}.npz'
        reference=np.load(reference_path,allow_pickle=False)['latents']
        generated=latents.detach().cpu().half().numpy()
        reference_delta=float(np.max(np.abs(generated.astype(np.float32)-reference.astype(np.float32))))
        # Paired CFG1 evaluates conditional and unconditional examples in one
        # doubled GEMM; compare within one fp16 ULP to the historical single-branch run.
        if reference_delta > 0.01:
            raise AssertionError(f'paired CFG1 exceeds fp16 baseline tolerance: {reference_delta}')
    return {'model': model_name, 'label': label, 'seed': seed, 'mar_steps': mar_steps,
            'intervention': intervention, 'file': str(path), 'token_order_sha256': order_hash,
            'guidance_budget': budget, 'state_file': state_file,
            'cfg1_reference_max_abs_delta':reference_delta,'seconds': None}, captured


def capture_noise(rows, captions, lens, mar_steps, seed, device):
    from experiments.from_scratch.scripts.run_cfg_scheduling_screen import load_model, MODEL_PATHS
    ref, meta = load_model('Original_pretrained', device)
    bank = new_noise_bank('capture', device=device)
    _, _, outer = install_noise_hooks(ref, bank)
    order = {}
    seed_all(seed)
    with bank, torch.inference_mode():
        ref.generate(captions, lens, timesteps=mar_steps, cond_scale=1., temperature=1.,
                     iteration_callback=lambda s: order.setdefault('tensor', s['token_order'].detach().cpu().numpy()) if s['iteration'] == 0 else None)
    if outer['index'] != mar_steps - 1: raise AssertionError(('noise bank outer count', outer['index']))
    noise_digest = bank_hash(bank.bank)
    order_digest = sha(order['tensor'].tobytes())
    if len(rows) == 64 and mar_steps == 18:
        known_path=Path('/disk4/jaehoon/MARDM/analysis/cfg_projected_guidance/worktree/experiments/from_scratch/diagnostics/cfg_projected_guidance/evidence/generation_manifest.json')
        known=json.loads(known_path.read_text())
        expected=next(x for x in known['runs'] if x.get('model')=='Original_pretrained' and x.get('scale')==1.0 and x.get('seed')==seed)
        if noise_digest != expected['noise_bank_sha256'] or order_digest != expected['token_order_sha256']:
            raise AssertionError('replayed CFG1 noise/token-order does not match the established origin audit')
    return bank.bank, noise_digest, meta, order_digest


def corrected_total(summary):
    diffusion = create_beta_coefficients()
    return sum(float(row['additional_cfg_displacement_sum']) * diffusion[int(row['reverse_index'])]
               for row in summary['stages'])


def create_beta_coefficients():
    from diffusions.diffusion import create_diffusion
    d = create_diffusion('50', noise_schedule='cosine', predict_xstart=True)
    # reverse stage r=0 maps to posterior coefficient at t=49.
    return np.asarray(d.posterior_mean_coef1, dtype=np.float64)[::-1]


def run_uncached(model, captions, lens, rows, seed, mar_steps, bank, cfg):
    latents, summary, _, _ = generate(model, captions, lens, mar_steps, seed,
                                      new_noise_bank('replay', bank, torch.device('cuda:0')),
                                      cfg, return_output=True)
    return corrected_total(summary), summary, latents


def calibrate():
    from experiments.from_scratch.scripts.run_cfg_scheduling_screen import load_model
    device = torch.device('cuda:0'); torch.set_num_threads(4)
    rows = calibration_panel(); inputs = load_inputs(rows, device)
    captions, lens = inputs[0], inputs[1]
    seed = SEEDS[0]
    bank, digest, refmeta, orderhash = capture_noise(rows, captions, lens, 1, seed, device)
    bank18, digest18, _, orderhash18 = capture_noise(rows, captions, lens, 18, seed, device)
    scales = {}; details = {'panel_ids':[r['motion_id'] for r in rows], 'seed':seed,
                           'reference_noise_sha256':digest, 'reference_noise_sha256_mar18':digest18,
                           'reference_token_order_sha256':orderhash,'reference_token_order_sha256_mar18':orderhash18,
                           'reference_checkpoint':refmeta,
                           'fixed_panel_ids':[r['motion_id'] for r in panel64()], 'models':{}}
    for model_name in MODELS:
        model, meta = load_model(model_name, device); model.eval()
        upper = {}
        for interval, reverse in INTERVALS.items():
            cfg = {'name':f'cal_{interval}','scale':4.5,'reverse_indices':list(reverse),'mar_indices':None}
            budget, _, _ = run_uncached(model, captions, lens, rows, seed, 1, bank, cfg)
            upper[interval] = budget
        target = min(upper.values())
        if target <= 0: raise RuntimeError('degenerate calibration target')
        model_scales = {}
        # Bisection uses achieved reverse-mean displacement only.
        for interval, reverse in INTERVALS.items():
            lo, hi = 1., 4.5; achieved = 0.; evaluations=[]
            for _ in range(7):
                mid=(lo+hi)/2
                cfg={'name':f'cal_{interval}_{mid:.5f}','scale':mid,
                     'reverse_indices':list(reverse),'mar_indices':None}
                achieved, summary, _ = run_uncached(model, captions, lens, rows, seed, 1, bank, cfg)
                evaluations.append({'scale':mid,'reverse_mean_budget':achieved})
                if achieved < target: lo=mid
                else: hi=mid
            model_scales[f'equal_reverse_mean_{interval}']={'scale':(lo+hi)/2,
                'target_budget':target,'achieved_budget':achieved,'fullscale_budget':upper[interval],
                'evaluations':evaluations}
        lo, hi = 1., 4.5; achieved=0.; evaluations=[]
        for _ in range(7):
            mid=(lo+hi)/2
            cfg={'name':f'cal_constant_{mid:.5f}','scale':mid,
                 'reverse_indices':list(range(50)),'mar_indices':None}
            achieved, _, _=run_uncached(model,captions,lens,rows,seed,1,bank,cfg)
            evaluations.append({'scale':mid,'reverse_mean_budget':achieved})
            if achieved < target: lo=mid
            else: hi=mid
        model_scales['equal_reverse_mean_constant']={'scale':(lo+hi)/2,
            'target_budget':target,'achieved_budget':achieved,'evaluations':evaluations}
        # B3 late-DDPM window, calibrated by early-vs-late MAR group at scale cap.
        mar_upper={}
        for name, mar_indices in MAR_GROUPS.items():
            cfg={'name':f'cal_mar_{name}','scale':4.5,'reverse_indices':list(INTERVALS['late']),
                 'mar_indices':list(mar_indices)}
            mar_upper[name]=run_uncached(model,captions,lens,rows,seed,18,bank18,cfg)[0]
        mar_target=min(mar_upper.values())
        mar_cal={}
        # MAR18 requires a bank with 18 outer draws; captured once above per name, same seeded bank.
        mar_bank=bank18
        for name, mar_indices in MAR_GROUPS.items():
            lo,hi=1.,4.5; achieved=0.; evals=[]
            for _ in range(7):
                mid=(lo+hi)/2
                cfg={'name':f'cal_mar_{name}_{mid:.5f}','scale':mid,
                     'reverse_indices':list(INTERVALS['late']),'mar_indices':list(mar_indices)}
                achieved,_,_=run_uncached(model,captions,lens,rows,seed,18,mar_bank,cfg)
                evals.append({'scale':mid,'reverse_mean_budget':achieved})
                if achieved<mar_target:lo=mid
                else:hi=mid
            mar_cal[name]={'scale':(lo+hi)/2,'target_budget':mar_target,
                           'achieved_budget':achieved,'fullscale_budget':mar_upper[name],
                           'evaluations':evals}
        details['models'][model_name]={'checkpoint':meta,'stage_fullscale_budget':upper,
                                       'stage_target':target,'scales':model_scales,
                                       'mar18_fullscale_budget':mar_upper,'mar18_target':mar_target,
                                       'mar18_scales':mar_cal}
        scales[model_name]={'scales':model_scales,'mar18_scales':mar_cal}
        del model; torch.cuda.empty_cache()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'calibration.json').write_text(json.dumps(details,indent=2)+'\n')
    print('calibration saved; IDs',details['panel_ids'],'path',OUT/'calibration.json',flush=True)


def bank_for_mar(rows, inputs, seed, device, mar_steps):
    # Deterministically recapture the exact same bank in calibration/evaluation processes.
    return capture_noise(rows, inputs[0], inputs[1], mar_steps, seed, device)[0]


def make_b1_specs(calibration, model_name):
    stage_nominal_budget = 1.12  # <= 3.5 * 16 / 50, keeping every scale <= 4.5.
    specs=[('cfg1', {'name':'paired_cfg1_control','scale':1.,'reverse_indices':[],'mar_indices':None}),
           ('constant_2p75', {'name':'constant_2p75','scale':2.75,'reverse_indices':list(range(50)),'mar_indices':None}),
           ('constant_4p5', {'name':'constant_4p5','scale':4.5,'reverse_indices':list(range(50)),'mar_indices':None}),
           ('constant_equal_nominal', {'name':'constant_equal_nominal','scale':1+stage_nominal_budget,'reverse_indices':list(range(50)),'mar_indices':None})]
    for interval, indices in INTERVALS.items():
        scale=1+stage_nominal_budget*50/len(indices)
        specs.append((f'equal_nominal_{interval}', {'name':f'equal_nominal_{interval}','scale':scale,
            'reverse_indices':list(indices),'mar_indices':None}))
    scales=calibration['models'][model_name]['scales']
    for interval,indices in INTERVALS.items():
        scale=scales[f'equal_reverse_mean_{interval}']['scale']
        specs.append((f'equal_reverse_mean_{interval}', {'name':f'equal_reverse_mean_{interval}','scale':scale,
            'reverse_indices':list(indices),'mar_indices':None}))
    sc=scales['equal_reverse_mean_constant']['scale']
    specs.append(('equal_reverse_mean_constant', {'name':'equal_reverse_mean_constant','scale':sc,
        'reverse_indices':list(range(50)),'mar_indices':None}))
    return specs


def run_phase(phase):
    from experiments.from_scratch.scripts.run_cfg_scheduling_screen import load_model
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable in this environment')
    torch.set_num_threads(4); device=torch.device('cuda:0')
    rows=panel64(); inputs=load_inputs(rows,device)
    captions,lens=inputs[:2]
    calibration=json.loads((OUT/'calibration.json').read_text()) if phase in ('b1','b3') else None
    manifest_path=OUT/f'{phase}_manifest.json'
    manifest={'phase':phase,'panel_ids':[r['motion_id'] for r in rows],
              'panel_indices':[int(r['panel_index']) for r in rows], 'seeds':list(SEEDS),
              'models':{},'cells':[],'noise_protocol':'same initial and reverse Gaussian tensors replayed across paired conditions; torch RNG reset per cell for identical MAR remasking/token order'}
    if manifest_path.exists(): manifest=json.loads(manifest_path.read_text())
    for seed in SEEDS:
        mar_steps=18 if phase=='b3' else 1
        bank,digest,refmeta,orderhash=capture_noise(rows,captions,lens,mar_steps,seed,device)
        manifest.setdefault('noise_banks',{})[str(seed)]={'sha256':digest,'token_order_sha256':orderhash,'reference_checkpoint':refmeta}
        for model_name in MODELS:
            model,meta=load_model(model_name,device);model.eval();manifest['models'][model_name]=meta
            if phase=='b1': specs=make_b1_specs(calibration,model_name)
            elif phase=='b2':
                specs=[('cfg1',{'name':'paired_cfg1_control','scale':1.,'reverse_indices':[],'mar_indices':None})]
                specs += [(f'local_reverse_{r}',{'name':f'local_reverse_{r}','scale':2.75,
                          'reverse_indices':[r],'mar_indices':None}) for r in (8,24,41)]
            elif phase=='b3':
                specs=[('cfg1',{'name':'paired_cfg1_control','scale':1.,'reverse_indices':[],'mar_indices':None})]
                for outer in ('early','late'):
                    scale=calibration['models'][model_name]['mar18_scales'][outer]['scale']
                    specs.append((f'mar_{outer}_late_ddpm',{'name':f'mar_{outer}_late_ddpm',
                        'scale':scale,'reverse_indices':list(INTERVALS['late']),
                        'mar_indices':list(MAR_GROUPS[outer])}))
            else: raise ValueError(phase)
            for label,cfg in specs:
                cell_key=f'{model_name}|{label}|seed{seed}'
                if any(c.get('key')==cell_key for c in manifest['cells']): continue
                if phase=='b2' and label!='cfg1':
                    base=next((c for c in manifest['cells'] if c.get('key')==f'{model_name}|cfg1|seed{seed}'),None)
                    # Run/store its paired CFG1 base before any local branch.
                    if base is None:
                        baseline,states=save_generation('cfg1',model_name,seed,rows,1,model,inputs,
                            new_noise_bank('replay',bank,device),
                            {'name':'paired_cfg1_control','scale':1.,'reverse_indices':[],'mar_indices':None},states=True)
                        baseline['key']=f'{model_name}|cfg1|seed{seed}';baseline['noise_bank_sha256']=digest
                        baseline['counterfactual_state_file']=baseline['state_file']
                        manifest['cells'].append(baseline);manifest_path.write_text(json.dumps(manifest)+'\n')
                        base=baseline
                    state_archive=np.load(base['counterfactual_state_file'],allow_pickle=False)
                    local_r = int(label.rsplit('_', 1)[1])
                    intervention,captured=save_generation(label,model_name,seed,rows,1,model,inputs,
                        new_noise_bank('replay',bank,device),cfg,states=True,
                        compare_states={(0,local_r): state_archive[f'0_{local_r}_x_t']})
                else:
                    intervention,captured=save_generation(label,model_name,seed,rows,mar_steps,model,inputs,
                        new_noise_bank('replay',bank,device),cfg,states=(phase=='b2' and label=='cfg1'))
                intervention.update({'key':cell_key,'noise_bank_sha256':digest,
                                     'checkpoint_sha256':meta['sha256']})
                ref_cell=next((c for c in manifest['cells'] if c.get('key')==f'{model_name}|cfg1|seed{seed}'),None)
                if ref_cell is not None and intervention['token_order_sha256'] != ref_cell['token_order_sha256']:
                    raise AssertionError(f'token ordering changed across intervention cells: {cell_key}')
                if phase=='b2' and label=='cfg1':
                    intervention['counterfactual_state_file']=intervention['state_file']
                manifest['cells'].append(intervention)
                manifest_path.write_text(json.dumps(manifest)+'\n')
                print('saved',cell_key,'scale',cfg['scale'],'bank',digest[:10],flush=True)
            del model;torch.cuda.empty_cache()
    print('phase complete',phase,'cells',len(manifest['cells']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=('calibrate','b1','b2','b3'),required=True)
    args=parser.parse_args()
    if args.phase=='calibrate':calibrate()
    else:run_phase(args.phase)
