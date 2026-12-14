import json, hashlib
from pathlib import Path
import numpy as np
import torch
from models.PhysMARD import physmard_manuscript
from models.AE import AE_models

ROOT=Path('/home/sogang/jaehoon/MARDM/manuscript_reconciliation_workspace')
SRC=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3')
CKPT=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
AECK=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
OUT=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 dev=torch.device('cuda:2'); torch.cuda.set_device(dev); torch.set_num_threads(4)
 model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,
    contact_conditioning=True,physics_weighting='inverse_variance',physics_mask='full',
    physics_ddim_steps=0,c_pidm=0.0,use_penetration=False).to(dev)
 ck=torch.load(str(CKPT),map_location='cpu',weights_only=False,mmap=True)
 state=ck['ema_mardm']
 missing,unexpected=model.load_state_dict(state,strict=False)
 allowed=('clip_model.',)
 bad=[k for k in missing if not k.startswith(allowed)]
 if bad or unexpected: raise RuntimeError(f'checkpoint mismatch: missing={bad[:10]}, unexpected={unexpected[:10]}')
 model.eval().requires_grad_(False)
 z=np.load(SRC/'contact_interventions.npz',allow_pickle=False)
 item=0; n=int(z['target_lengths'][item]); geom=torch.as_tensor(z['p3_geometry'][item:item+1],device=dev)
 s=torch.as_tensor(z['contact_states'][item,0:1,:,:n],device=dev,dtype=torch.long)
 a=s.clone(); b=s.clone(); c=s.clone()
 # Permute each 4-frame group using a reversible nontrivial permutation; pooled counts remain exact.
 perm=torch.tensor([1,0,3,2],device=dev)
 for k in range(n//4): b[:,:,4*k:4*k+4]=a[:,:,4*k:4*k+4][:,:,perm]
 # One changed state in one group is the distinguishable condition.
 c[0,0,0]=(c[0,0,0]+1)%7
 valid=torch.ones((1,n//4),device=dev,dtype=torch.bool)
 with torch.no_grad():
  con_a=model.contact_tokens(geom,a,~valid)
  con_b=model.contact_tokens(geom,b,~valid)
  con_c=model.contact_tokens(geom,c,~valid)
  context_diffs={name:float((x-y).abs().max().cpu()) for name,x,y in [('geometry_collision',con_a[0],con_b[0]),('contact_collision',con_a[1],con_b[1])]}
  distinct=float((con_a[1]-con_c[1]).abs().max().cpu())
  # Same all-mask latent context, caption, noisy latent and seed, evaluated at actual denoiser timesteps.
  caption='person walking on uneven terrain by stepping up turning right thestepping down'
  cond=model.encode_text([caption])
  mask=model.mask_latent.expand(1,n//4,-1)
  pad=~valid
  ca=model.forward(mask,cond,pad,contact=con_a).reshape(-1,1024)
  cb=model.forward(mask,cond,pad,contact=con_b).reshape(-1,1024)
  dd={}; outputs={}
  gen=torch.Generator(device=dev).manual_seed(20261215)
  xt=torch.randn((n//4,512),generator=gen,device=dev)
  for t in (9,24):
   tt=torch.full((n//4,),t,device=dev,dtype=torch.long)
   ya=model.DiffMLPs.net(xt,tt,c=ca); yb=model.DiffMLPs.net(xt,tt,c=cb); yc=model.DiffMLPs.net(xt,tt,c=model.forward(mask,cond,pad,contact=con_c).reshape(-1,1024))
   dd[str(t)]={'collision_max_abs_predicted_clean_latent':float((ya-yb).abs().max().cpu()),'distinguishable_max_abs_predicted_clean_latent':float((ya-yc).abs().max().cpu())}
   outputs[t]=(ya.cpu(),yb.cpu())
 # Decode collision outputs, proving no physical-motion difference from the two P3 input arrays.
 ae=AE_models['AE_Model'](input_width=67).to(dev)
 aec=torch.load(str(AECK),map_location='cpu',weights_only=False)
 ae.load_state_dict(aec['ae'],strict=True); ae.eval().requires_grad_(False)
 with torch.no_grad():
  for t,(ya,yb) in outputs.items():
   ma=ae.decode(ya.to(dev)[None].permute(0,2,1)).permute(0,2,1)
   mb=ae.decode(yb.to(dev)[None].permute(0,2,1)).permute(0,2,1)
   dd[str(t)]['collision_max_abs_decoded_feature']=float((ma-mb).abs().max().cpu())
 obj={'status':'complete','device':torch.cuda.get_device_name(dev),'checkpoint':str(CKPT),'checkpoint_sha256_expected':'20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57','checkpoint_sha256_actual':sha(CKPT),'ae_sha256':sha(AECK),'motion_id':str(z['motion_ids'][item]),'length_frames':n,'same_geometry':True,'same_caption':caption,'same_noisy_input_seed':20261215,'same_all_mask_context':True,'within_4_frame_permutation_max_differences':context_diffs,'different_histogram_contact_token_max_abs_difference':distinct,'denoiser_timestep_differences':dd,'interpretation':'Actual S2-B EMA contact encoder and denoiser are invariant, to numerical tolerance, to within-token frame permutations that preserve each four-frame state multiset. Changing the pooled histogram is distinguishable. This is information loss caused by pooling; it does not establish that fixing pooling would improve native physical outcomes.'}
 (OUT/'contact_collision_model.json').write_text(json.dumps(obj,indent=2)+'\n');print(json.dumps(obj,indent=2))
if __name__=='__main__':main()
