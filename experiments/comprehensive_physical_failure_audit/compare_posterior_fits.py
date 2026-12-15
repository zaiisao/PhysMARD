#!/usr/bin/env python3
"""Paired validation comparison of defective, corrected, and P3 posteriors.

No fitting occurs here. All three posterior checkpoints are evaluated on the
same deterministic HumanML3D validation sources and common geometry draws.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, random, sys
from pathlib import Path
import numpy as np
import torch
import clip
from torch.utils.data._utils.collate import default_collate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.foot_contact.manuscript_posterior import ManuscriptContactPosterior, exact_edge_marginals
from models.foot_contact.source.geometry import load_support_geometry
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric

DATA=Path('/disk4/jaehoon/HumanML3D')
P3=Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
OLD=Path('/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd/posterior_latest.pt')
NEW=Path('/disk4/jaehoon/physmard_posterior_bug_corrected_20261215/run_512_128_seed20261204/posterior_latest.pt')
SEED=20261215

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def model(path,device):
 state=torch.load(path,map_location='cpu',weights_only=True)['state_dict']
 enc=state['geometry_encoder.feature_mean']; sd=state['geometry_encoder.feature_sd']
 anatomy=load_support_geometry()
 am=torch.tensor([anatomy[s]['mean'] for s in ('left','right')])
 ac=torch.tensor([anatomy[s]['covariance'] for s in ('left','right')])
 m=ManuscriptContactPosterior(enc,sd,am,ac).to(device)
 m.load_state_dict(state,strict=True); m.eval().requires_grad_(False)
 return m

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--motions',type=int,default=32); ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/corrected_posterior_comparison'); a=ap.parse_args()
 d=torch.device(a.device)
 if d.type!='cuda' or not torch.cuda.is_available(): raise RuntimeError(f'CUDA unavailable: {d}')
 torch.cuda.set_device(d); torch.set_num_threads(2); random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
 out=(ROOT/a.output).resolve(); out.mkdir(parents=True,exist_ok=True)
 paths={'buggy_source_64':OLD,'corrected_refit_64':NEW,'P3_inherited_buggy_init':P3}
 models={k:model(v,d) for k,v in paths.items()}
 mean_np=np.load(DATA/'Mean.npy').astype(np.float32); std_np=np.load(DATA/'Std.npy').astype(np.float32)
 mean=torch.tensor(mean_np,device=d); std=torch.tensor(std_np,device=d)
 ds=Text2MotionDataset(mean_np,std_np,str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
 by={}
 for i,key in enumerate(ds.name_list):
  base=key[2:] if len(key)>2 and key[1]=='_' else key; by.setdefault(base,i)
 chosen=random.Random(SEED).sample(list(by.items()),min(a.motions,len(by)))
 clip_model,_=clip.load('ViT-B/32',device='cpu',jit=False); clip_model.to(d).eval().requires_grad_(False)
 rows=[]; manifest=[]; geom_ids=(('flat_left',0),('flat_right',1),('lift_left',2),('lift_right',3),('pitch_left',4),('pitch_right',5))
 with torch.no_grad():
  for mi,(sid,idx) in enumerate(chosen):
   caption,motion,length=ds[idx]; n=int(length)//4*4
   if n<40: continue
   x=torch.tensor(motion[None],device=d,dtype=torch.float32); x[:,n:]=0
   joints=recover_from_ric(x*std[None,None]+mean[None,None],22)
   joints[:,n:]=joints[:,n-1:n]
   ankle=torch.stack((joints[:,:,7],joints[:,:,8]),1).reshape(2,196,3)
   toe=torch.stack((joints[:,:,10],joints[:,:,11]),1).reshape(2,196,3)
   lens=torch.full((2,),n,device=d,dtype=torch.long); sides=torch.tensor([0,1],device=d)
   text=clip_model.encode_text(clip.tokenize([caption],truncate=True).to(d)).float().expand(2,-1)
   manifest.append({'motion_index':mi,'source_id':sid,'key':ds.name_list[idx],'caption':caption,'length':n,'dataset_index':idx})
   # Fixed observation perturbation: same +0.15 m/s world-X drift in every model.
   phys=x*std[None,None]+mean[None,None]; t=torch.arange(n,device=d)/20.; desired=torch.zeros(n,3,device=d); desired[:,0]=.15*t
   q,_=__import__('utils.motion_process',fromlist=['recover_root_rot_pos']).recover_root_rot_pos(phys[:,:n]); dp=torch.zeros_like(desired); dp[1:]=desired[1:]-desired[:-1]
   from utils.motion_process import qrot
   local=qrot(q[0,1:n],dp[1:n]); phys[0,:n-1,1]+=local[:,0]; phys[0,:n-1,2]+=local[:,2]
   xd=(phys-mean[None,None])/std[None,None]; xd[:,n:]=x[:,n:]
   jd=recover_from_ric(phys,22); jd[:,n:]=jd[:,n-1:n]
   ad=torch.stack((jd[:,:,7],jd[:,:,8]),1).reshape(2,196,3); td=torch.stack((jd[:,:,10],jd[:,:,11]),1).reshape(2,196,3)
   for cond,(aa,tt) in [('gt',(ankle,toe)),('root_drift_015mps',(ad,td))]:
    for name,m in models.items():
     lengths=torch.full((2,),n,device=d,dtype=torch.long)
     qmu,qchol=m.geometry_encoder(aa,tt,lengths,sides)
     # Common antithetic-like deterministic draws across model variants.
     draw_gam=[]; draw_xi=[]; q_draws=[]
     for draw in range(4):
      gen=torch.Generator(device=d).manual_seed(SEED+mi*100+draw)
      eps=torch.randn(qmu.shape,device=d,generator=gen)
      g=qmu+torch.matmul(qchol,eps.unsqueeze(-1)).squeeze(-1); q_draws.append(g)
      fl,el=m.compatibility(aa,tt,g,lengths); init,edge=m.contact_prior(text,g,sides,196)
      gam,xi=exact_edge_marginals(init,fl,edge+el,lengths); draw_gam.append(gam); draw_xi.append(xi)
     gam=torch.stack(draw_gam).mean(0); xi=torch.stack(draw_xi).mean(0)
     valid=torch.arange(196,device=d)<n; ve=torch.arange(195,device=d)+1<n
     stick=gam[...,1]+gam[...,3]+gam[...,5]; slide=gam[...,2]+gam[...,4]+gam[...,6]; air=gam[...,0]
     stickedge=xi[...,1,1]+xi[...,3,3]+xi[...,5,5]
     # Geometry is converted to standardized posterior means and marginal SDs.
     sdq=torch.diagonal(qchol,dim1=-2,dim2=-1)
     for side in range(2):
      row={'motion_index':mi,'source_id':sid,'condition':cond,'posterior':name,'side':side,
       'stick_occupancy':float(stick[side,valid].mean()),'slide_occupancy':float(slide[side,valid].mean()),'air_occupancy':float(air[side,valid].mean()),
       'persistent_stick_transition':float(stickedge[side,ve].mean()),
       'geometry_mu_l2':float(qmu[side].norm()),'geometry_sd_mean':float(sdq[side].mean()),
       'geometry_mu_0':float(qmu[side,0]),'geometry_mu_1':float(qmu[side,1]),'geometry_mu_2':float(qmu[side,2]),
       'geometry_mu_3':float(qmu[side,3]),'geometry_mu_4':float(qmu[side,4]),'geometry_mu_5':float(qmu[side,5]),
       'geometry_sd_0':float(sdq[side,0]),'geometry_sd_1':float(sdq[side,1]),'geometry_sd_2':float(sdq[side,2]),
       'geometry_sd_3':float(sdq[side,3]),'geometry_sd_4':float(sdq[side,4]),'geometry_sd_5':float(sdq[side,5])}
      rows.append(row)
 if rows:
  with (out/'per_motion.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 (out/'panel.json').write_text(json.dumps(manifest,indent=2))
 summary={'seed':SEED,'panel_count':len(manifest),'condition_names':['gt','root_drift_015mps'],'posterior_paths':{k:str(v) for k,v in paths.items()},'posterior_sha256':{k:sha(v) for k,v in paths.items()},'note':'Geometry posterior moments are encoded directly from observed ankle/toe trajectories. State marginals average four matched geometry draws. This compares posterior inference, not generator causal impact.'}
 (out/'manifest.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
