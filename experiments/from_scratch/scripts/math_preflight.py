#!/usr/bin/env python3
"""Numerically verify official DDPM epsilon/x0 identities and summarize SiT path."""
import json, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
from diffusions.diffusion.gaussian_diffusion import get_named_beta_schedule

torch.manual_seed(20261206)
betas=torch.tensor(get_named_beta_schedule('cosine',50),dtype=torch.float64)
abar=torch.cumprod(1-betas,0)
snr=abar/(1-abar)
inv=1/snr
ampl=((1-abar)/abar).sqrt()
z0=torch.randn(7,13,dtype=torch.float64); eps=torch.randn_like(z0)
rows=[]
for ti in range(50):
    a=abar[ti].sqrt(); s=(1-abar[ti]).sqrt()
    zt=a*z0+s*eps
    x0hat=z0+0.07*torch.randn_like(z0)
    epshat=(zt-a*x0hat)/s
    lhs=(eps-epshat).square().mean()
    rhs=snr[ti]*(z0-x0hat).square().mean()
    rows.append({'t':ti,'alpha_bar':float(abar[ti]),'snr':float(snr[ti]),'inverse_snr':float(inv[ti]),
        'eps_to_x0_jacobian':float(ampl[ti]),'epsilon_mse':float(lhs),'snr_x0_mse':float(rhs),
        'absolute_identity_error':float((lhs-rhs).abs())})
out={'schedule':'official cosine, 50 betas (max beta .999)','steps':rows,
     'max_identity_abs_error':max(r['absolute_identity_error'] for r in rows),
     'sit_path':{'x_t':'(1-t) noise + t data','target_velocity':'data - noise',
        'time_distribution':'Uniform[0,1] per selected token','loss_weight':'1',
        'clean_estimate_from_velocity':'x_data_hat = x_t + (1-t) * v_hat',
        'clean_estimate_jacobian_wrt_v':'1-t',
        'sampler':'probability-flow ODE, Dopri5, t=0..1, 50 saved points, atol=1e-6, rtol=1e-3'}}
p=ROOT/'experiments/from_scratch/manifests/diffusion_math_preflight.json'
p.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'alpha_bar_first':rows[0]['alpha_bar'],'alpha_bar_last':rows[-1]['alpha_bar'],
    'snr_first':rows[0]['snr'],'snr_last':rows[-1]['snr'],'x0_amplification_last':rows[-1]['eps_to_x0_jacobian'],
    'max_identity_abs_error':out['max_identity_abs_error']},indent=2))
