#!/usr/bin/env python3
"""Matched clean-context visibility sensitivity using the persisted 32-motion panel."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models, lengths_to_mask
from models.endpoint_reconstruction import EndpointPhysicalObjective, evaluate_endpoint_validation

PANEL=ROOT/'experiments/from_scratch/diagnostics/phase10a_validation/endpoint_val_panel.pt'
OUT=ROOT/'experiments/from_scratch/diagnostics/phase10a_validation/endpoint_context_sensitivity.json'
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
MEAN=Path('/disk4/jaehoon/HumanML3D/Mean.npy')
STD=Path('/disk4/jaehoon/HumanML3D/Std.npy')
SIGMA_P=9.26723980366322e-7
C_Q=2.1993878435933332e-5
MASK_RATES=(0.25,0.50,0.75)

CHECKPOINTS={
 'B_96500':Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar'),
 'C_101000':Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'),
 'P_103000':Path('/disk2/janine/phase9_pilot/arm_P_pooled/update103000.tar'),
 'Q_103000':Path('/disk2/janine/phase9_pilot/arm_Q_inv_dur/update103000.tar'),
}

def main():
    start=time.time(); device=torch.device('cuda:2'); torch.cuda.set_device(2)
    panel=torch.load(PANEL,map_location='cpu',weights_only=False)
    mean=torch.from_numpy(np.load(MEAN)).to(device=device,dtype=torch.float32)
    std=torch.from_numpy(np.load(STD)).to(device=device,dtype=torch.float32)
    ae=AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']); ae.eval().to(device)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(device)
    lat=panel['latents'].to(device); mlen=(panel['lengths']//4).to(device)
    valid=lengths_to_mask(mlen,lat.shape[-1]); y=panel['captions']
    noise=panel['noise_seq'].to(device)
    # Nested, matched mask sets. Every rate shares one fixed random rank tensor and the same diffusion noise.
    rng=torch.Generator(device='cpu').manual_seed(20261212)
    rank=torch.rand((len(y),lat.shape[-1]),generator=rng)
    panel_masks={float(rate):((rank<rate)&valid.cpu()).to(device) for rate in MASK_RATES}
    result={'panel_sha256':panel['panel_sha256'],'n_motions':len(y),'mask_rates':list(MASK_RATES),'mask_semantics':'masked tokens are reconstructed; unmasked tokens are clean reference latents. Higher rate means less clean context. Same nested masks and noise across checkpoint arms.','target_semantics':'B6 sticking episode masks remain temporally aligned to each reference reconstruction; no mask is applied to free generations.','checkpoints':{}}
    for name,path in CHECKPOINTS.items():
        ck=torch.load(path,map_location='cpu',weights_only=False)
        source_step=int(ck.get('total_it',ck.get('step',-1)))
        result['checkpoints'][name]={'path':str(path),'step':source_step,'weights':{}}
        variants=[]
        if 'mardm' in ck: variants.append(('raw',ck['mardm']))
        if 'ema_mardm' in ck: variants.append(('ema',ck['ema_mardm']))
        for weight,state in variants:
            model.load_state_dict(state,strict=False); model.eval()
            vmode='inverse_duration' if name.startswith('Q_') else 'pooled'
            s2=C_Q if vmode=='inverse_duration' else SIGMA_P
            obj=EndpointPhysicalObjective(model,ae=ae,train_mean=mean,train_std=std,mode='B',sigma_vel_sq=s2,vel_duration_mode=vmode).to(device)
            rows={}
            for rate,mask in panel_masks.items():
                rows[str(rate)]=evaluate_endpoint_validation(obj,lat,y,mlen,panel['supervision'],mask,noise,panel_sha256=panel['panel_sha256'])
            result['checkpoints'][name]['weights'][weight]=rows
        print(f'completed {name} step={source_step}',flush=True)
    result['runtime_s']=time.time()-start
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(f'wrote {OUT} in {result["runtime_s"]:.1f}s',flush=True)

if __name__=='__main__': main()
