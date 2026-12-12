#!/usr/bin/env python3
"""Runtime check for the one-outer-pass CFG=1 sampler contract and observer neutrality."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace'); sys.path.insert(0,str(ROOT))
from models.MARDM import MARDM_models
PANEL=ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
CKPT=Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar')
OUT=ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/sampler_contract_verification.json'
DEVICE=torch.device('cuda:2')

def main():
    torch.cuda.set_device(DEVICE)
    rows=json.loads(PANEL.read_text())[:2]
    m=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(DEVICE).eval()
    ck=torch.load(CKPT,map_location='cpu',weights_only=False); m.load_state_dict(ck['ema_mardm'],strict=False)
    captions=[r['caption'] for r in rows]; lens=torch.tensor([int(r['frames'])//4 for r in rows],device=DEVICE)
    calls=[]; orig=m.DiffMLPs.net.forward
    def observe_forward(x,t,c):
        calls.append({'batch':int(x.shape[0]),'t':int(t[0].item())})
        return orig(x,t,c)
    m.DiffMLPs.net.forward=observe_forward
    torch.manual_seed(960731); torch.cuda.manual_seed_all(960731)
    with torch.no_grad(): plain=m.generate(captions,lens,timesteps=1,cond_scale=1.0,temperature=1.0,hard_pseudo_reorder=False)
    m.DiffMLPs.net.forward=orig
    trace=[]
    torch.manual_seed(960731); torch.cuda.manual_seed_all(960731)
    with torch.no_grad(): observed=m.generate(captions,lens,timesteps=1,cond_scale=1.0,temperature=1.0,hard_pseudo_reorder=False,iteration_callback=trace.append)
    st=trace[0]; valid=st['valid_mask']; pad=~valid
    assert len(calls)==50 and all(c['batch']==int(valid.sum()) for c in calls)
    assert torch.equal(st['mask'],valid)
    assert not st['previously_committed'].any()
    assert torch.equal(st['newly_committed'],valid)
    assert torch.count_nonzero(observed.masked_select(pad[:,None,:]))==0
    assert torch.equal(plain,observed)
    out={'checkpoint':str(CKPT),'total_it':int(ck['total_it']),'cuda_device':torch.cuda.get_device_name(DEVICE),
        'inner_ddpm_steps':int(m.DiffMLPs.gen_diffusion.num_timesteps),'outer_iterations':1,'cfg':1.0,
        'batch_lengths_tokens':lens.cpu().tolist(),'valid_token_count':int(valid.sum()),'padding_token_count':int(pad.sum()),
        'initial_mask_equals_valid_mask':bool(torch.equal(st['mask'],valid)),'previously_committed_token_count':int(st['previously_committed'].sum()),
        'each_valid_token_newly_committed_once':bool(torch.equal(st['newly_committed'],valid)),
        'padding_output_zero':bool(torch.count_nonzero(observed.masked_select(pad[:,None,:]))==0),
        'cfg1_inner_forward_calls':len(calls),'cfg1_inner_forward_batch_sizes':sorted(set(c['batch'] for c in calls)),
        'traced_equals_untraced_bitwise':bool(torch.equal(plain,observed)),
        'text_conditioning':'active conditional forward (force_mask=False)',
        'positional_conditioning':'active through MARDM.forward -> position_enc',
        'diffusion_parameterization':'direct x0 prediction; no code or checkpoint changes'}
    OUT.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
