#!/usr/bin/env python3
"""Numerical identities for CFG under epsilon and direct-x0 parameterizations."""
import argparse
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from diffusions.diffusion.gaussian_diffusion import GaussianDiffusion, ModelMeanType, ModelVarType, LossType

parser=argparse.ArgumentParser()
parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
args=parser.parse_args()
OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_origin/cfg_math_identity_tests.json'
torch.manual_seed(17711)
if args.device=='cuda' and not torch.cuda.is_available():
 raise RuntimeError('CUDA requested but unavailable in this Python environment')
dev=torch.device('cuda' if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else 'cpu')
T=50
betas=torch.linspace(1e-4,.02,T,dtype=torch.float64).cpu().numpy()
diff=GaussianDiffusion(betas=betas,model_mean_type=ModelMeanType.EPSILON,model_var_type=ModelVarType.FIXED_SMALL,loss_type=LossType.MSE)
rows=[]
for dtype in (torch.float32,torch.float64):
 for tval in (0,1,7,24,48,49):
  x0=torch.randn(11,512,dtype=dtype,device=dev);eps=torch.randn_like(x0);t=torch.full((11,),tval,device=dev,dtype=torch.long)
  xt=diff.q_sample(x0,t,noise=eps).to(dev)
  a=torch.as_tensor(diff.sqrt_recip_alphas_cumprod[t.cpu().numpy()],device=dev,dtype=dtype).reshape(-1,1).expand_as(xt)
  b=torch.as_tensor(diff.sqrt_recipm1_alphas_cumprod[t.cpu().numpy()],device=dev,dtype=dtype).reshape(-1,1).expand_as(xt)
  eps_c=torch.randn_like(x0);eps_u=torch.randn_like(x0)
  x0_c=a*xt-b*eps_c;x0_u=a*xt-b*eps_u
  for w in (0.,1.,2.,3.,4.5):
   eps_w=eps_u+w*(eps_c-eps_u);x0_from_eps_w=a*xt-b*eps_w
   x0_w=x0_u+w*(x0_c-x0_u);eps_from_x0_w=(a*xt-x0_w)/b
   rows.append({'dtype':str(dtype),'t':tval,'w':w,'max_abs_x0_mix_vs_eps_to_x0':float((x0_from_eps_w-x0_w).abs().max()),'max_abs_epsilon_roundtrip':float((eps_from_x0_w-eps_w).abs().max())})
# Exact conditional path contract: w=1 collapses to c; w=0 collapses to u, all values remain finite.
x_c=torch.randn(8,512,device=dev);x_u=torch.randn_like(x_c)
for w in (0.,1.,2.,3.,4.5):
 z=x_u+w*(x_c-x_u)
 assert torch.allclose(z,x_u if w==0 else x_c,atol=1e-6,rtol=1e-6) if w in (0.,1.) else torch.isfinite(z).all()
maxeq=max(x['max_abs_x0_mix_vs_eps_to_x0'] for x in rows)
assert maxeq < (2e-4 if dev.type=='cuda' else 3e-4),maxeq
out={'device':str(dev),'tested_timesteps':[0,1,7,24,48,49],'guidance_scales':[0,1,2,3,4.5],'identity':'eps_w = eps_u + w(eps_c-eps_u); x0_w = sqrt(1/alpha_bar)*x_t - sqrt(1/alpha_bar-1)*eps_w; affine conversion commutes with CFG when x_t,t fixed','max_abs_x0_branch_linearity_error':maxeq,'tests':rows}
OUT.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'device':str(dev),'max_error':maxeq,'rows':len(rows)}))
