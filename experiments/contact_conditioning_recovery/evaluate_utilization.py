#!/usr/bin/env python3
"""Paired fixed-draw held-out contact-plan denoising evaluation."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import physmard_manuscript


def load_h2_state(path):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    base=torch.load('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar',
                    map_location='cpu',weights_only=False)
    state={k:v.clone() for k,v in base['ema_mardm'].items()}
    for k,v in base['mardm'].items():
        if k.startswith('contact_adapter.state_') or k.startswith('contact_adapter.ordered_state_') or '.contact_cross_attn.' in k:
            state[k]=v.clone()
    return saved,state


def shift_states(states,lengths,seed):
    out=states.clone(); rng=np.random.default_rng(seed)
    for b,n_tok in enumerate(lengths.tolist()):
        n_frames=4*int(n_tok)
        if n_tok<2: continue
        for foot in range(2):
            amount=int(rng.integers(1,n_tok))
            out[b,foot,:n_frames]=torch.roll(out[b,foot,:n_frames],4*amount,dims=-1)
    return out


def eval_batch(model,clean,captions,lengths,geometry,states,selected,times,noise_seed,device,disabled=False):
    b,l,d=clean.shape
    padding=torch.arange(l,device=device)[None,:]>=lengths[:,None]
    clean=clean.masked_fill(padding[...,None],0.)
    latent_input=torch.where(selected[...,None],model.mask_latent.expand(b,l,-1),clean)
    with torch.no_grad(): cond=model.encode_text(captions)
    contact=model.contact_tokens(geometry,states,padding)
    if disabled:
        contact=(contact[0],None,None)
    hidden=model.forward(latent_input,cond,padding,contact=contact)
    flat_mask=selected.reshape(-1)
    flat_indices=flat_mask.nonzero(as_tuple=True)[0]
    targets=clean.reshape(b*l,d)[flat_indices]
    condition=hidden.reshape(b*l,-1)[flat_indices]
    tokens_per_motion=selected.sum(1).tolist()
    targets=targets.repeat(model.diffmlps_batch_mul,1)
    condition=condition.repeat(model.diffmlps_batch_mul,1)
    t=times.reshape(-1)[flat_indices].repeat(model.diffmlps_batch_mul)
    torch.manual_seed(noise_seed); torch.cuda.manual_seed_all(noise_seed)
    _,pred,_=model.DiffMLPs(z=condition,target=targets,t=t)
    err=(pred-targets).square().mean(-1).reshape(model.diffmlps_batch_mul,-1)
    result=[]; offset=0
    for n in tokens_per_motion:
        result.append(float(err[:,offset:offset+n].mean().cpu()))
        offset+=n
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=('A','B','C','L','S','P0','P1'),required=True)
    ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--device',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--n-motions',type=int,default=32)
    ap.add_argument('--batch-size',type=int,default=4)
    args=ap.parse_args()
    device=torch.device(args.device);torch.cuda.set_device(device);torch.set_num_threads(4)
    seed=2026121602;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    ref=np.load('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz',allow_pickle=False)
    conds=np.load('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3/p3_conditions.npz',allow_pickle=False)
    if not np.array_equal(ref['motion_ids'],conds['motion_ids']): raise RuntimeError('validation panel order mismatch')
    panel=json.loads(Path('private/experiments/recovery_closeout_20261203/dev_panel_256.json').read_text())['items']
    indices=np.linspace(0,255,args.n_motions,dtype=np.int64)
    ae=AE_models['AE_Model'](input_width=67)
    ae_ckpt=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False)
    ae.load_state_dict(ae_ckpt['ae'],strict=True);ae.eval().requires_grad_(False).to(device)
    model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,
        contact_conditioning=True,contact_attention_mode='aligned_local',physics_weighting='inverse_variance',
        physics_mask='full',physics_ddim_steps=0,c_pidm=0.,use_penetration=False).to(device).eval()
    saved,h2=load_h2_state(args.checkpoint)
    model.load_state_dict(h2,strict=False)
    raw_bad=model.load_state_dict(saved['raw_contact'],strict=False)
    ema_bad=model.load_state_dict(saved['ema_contact'],strict=False)
    # Materialize both variants without changing any frozen backbone weights.
    raw_state={k:v.clone() for k,v in model.state_dict().items()};raw_state.update(saved['raw_contact'])
    ema_state={k:v.clone() for k,v in model.state_dict().items()};ema_state.update(saved['ema_contact'])
    means=np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype(np.float32)
    stds=np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype(np.float32)
    rows=[]
    for start in range(0,len(indices),args.batch_size):
        ix=indices[start:start+args.batch_size]
        motion=torch.as_tensor(ref['normalized_motions'][ix],device=device,dtype=torch.float32)
        frame_lengths=torch.as_tensor(ref['lengths'][ix],device=device,dtype=torch.long)
        latent_lengths=frame_lengths//4
        with torch.no_grad(): clean=ae.encode(motion).transpose(1,2)
        b,l,d=clean.shape
        valid=torch.arange(l,device=device)[None,:]<latent_lengths[:,None]
        ordinary=torch.zeros((b,l),device=device,dtype=torch.bool)
        for bi,mi in enumerate(ix):
            ordinary[bi,:int(latent_lengths[bi])]=((torch.arange(int(latent_lengths[bi]),device=device)+int(mi))%2)==0
        ordinary &= valid
        high=valid.clone()
        token_times={}
        rng=torch.Generator(device=device).manual_seed(20261216+int(start))
        t_uniform=torch.randint(0,50,(b,l),generator=rng,device=device)
        t_high=torch.randint(25,50,(b,l),generator=rng,device=device)
        token_times['ordinary_partial']=t_uniform
        token_times['high_noise_all_mask']=t_high
        geometry=torch.as_tensor(conds['geometry'][ix],device=device,dtype=torch.float32)
        correct=torch.as_tensor(conds['contact_states'][ix,:,:4*l],device=device,dtype=torch.long)
        wrong=shift_states(correct,latent_lengths,20261217+start)
        neutral=correct
        captions=[str(ref['captions'][i]) for i in ix]
        for variant,state in (('raw',raw_state),('ema',ema_state)):
            model.load_state_dict(state,strict=True);model.eval()
            for context_name,selected in (('ordinary_partial',ordinary),('high_noise_all_mask',high)):
                times=token_times[context_name]
                variants=(('correct',correct,False),('shifted',wrong,False),('contact_disabled',neutral,True))
                for plan_name,plan,disabled in variants:
                    vals=eval_batch(model,clean,captions,latent_lengths,geometry,plan,selected,times,
                                    73301+start,device,disabled)
                    for bi,mi in enumerate(ix):
                        rows.append(dict(arm=args.arm,checkpoint_step=int(saved['step']),variant=variant,
                            context=context_name,plan=plan_name,motion_id=str(ref['motion_ids'][mi]),
                            panel_index=int(mi),length=int(frame_lengths[bi]),mse=vals[bi]))
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'Saved {len(rows)} paired held-out denoising records for {args.arm} update {saved["step"]}.',flush=True)


if __name__=='__main__': main()
