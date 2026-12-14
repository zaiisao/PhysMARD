#!/usr/bin/env python3
"""Small matched native-epsilon E1 probe. No optimizer or checkpoint writes."""
import csv, hashlib, importlib.util, json, random, sys
from pathlib import Path
import numpy as np
import torch

REPO=Path('/home/sogang/jaehoon/MARDM/manuscript_reconciliation_workspace')
PG=Path('/home/sogang/jaehoon/MARDM/physical_gradient_workspace')
OUT=Path(__file__).resolve().parent
CKPT=Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar')
AECK=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
PANEL=REPO/'private/experiments/recovery_closeout_20261203/dev_panel_256.json'
DATA=Path('/disk4/jaehoon/HumanML3D')
B6=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def load_ui():
 p='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
 s=importlib.util.spec_from_file_location('e1_unrestricted_support_ui',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m

def physics(feat, nframes, sup, ae, mean, std, dev):
 from models.endpoint_reconstruction import recover_from_ric_torch, support_point_positions_torch, velocity_residual, gaussian_episode_nll
 decoded=ae.decode(feat.transpose(1,2))[0,:nframes]*std+mean
 joints=recover_from_ric_torch(decoded[None])[0]
 nll=decoded.new_zeros(()); speed=[]; world=[]; root=[]; rel=[]
 root_xz=joints[:nframes,0][:,[0,2]]
 for side,ai,ti,key in [(0,7,10,'episodes_left'),(1,8,11,'episodes_right')]:
  pts=support_point_positions_torch(joints[None,:,ai],joints[None,:,ti],sup['geom'][side:side+1].to(dev).float()).squeeze(0)
  for lm,a,b in sup[key]:
   if b-a<=1: continue
   p=pts[a:b,lm][:,[0,2]]
   d=(p[1:]-p[:-1])*20.0
   nll=nll+gaussian_episode_nll(velocity_residual(p),b-a,8.793241e-7)
   speed.extend(d.norm(dim=-1).detach().cpu().tolist())
   rv=(root_xz[a+1:b]-root_xz[a:b-1])*20
   uv=d-rv
   world.extend(d.detach().cpu().tolist());root.extend(rv.detach().cpu().tolist());rel.extend(uv.detach().cpu().tolist())
 return nll,decoded,joints,{'mean_fixed_support_speed_mps':float(np.mean(speed)) if speed else None,
                             'n_stick_transitions':len(speed),'world_v':np.asarray(world),'root_v':np.asarray(root),'relative_v':np.asarray(rel)}

def main():
 device=torch.device('cuda:0'); torch.cuda.set_device(device); torch.set_num_threads(4)
 sys.path.insert(0,str(REPO)); sys.path.insert(0,str(PG))
 sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
 from models.MARDM import MARDM_models
 from models.AE import AE_models
 from models.endpoint_reconstruction import infer_coherent_b6_supervision
 from original_raw_B6_source.inference import load_model as load_b6_model
 ck=torch.load(CKPT,map_location='cpu',weights_only=False)
 if 'ema_mardm' not in ck: raise KeyError('official checkpoint missing ema_mardm')
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text').to(device)
 missing,unexpected=model.load_state_dict(ck['ema_mardm'],strict=False)
 if unexpected or any(not k.startswith('clip_model.') for k in missing): raise RuntimeError(f'checkpoint mismatch missing={missing} unexpected={unexpected}')
 model.eval().requires_grad_(False)
 ae=AE_models['AE_Model'](input_width=67).to(device); ae.load_state_dict(torch.load(AECK,map_location='cpu',weights_only=False)['ae'],strict=True); ae.eval().requires_grad_(False)
 panel=json.load(open(PANEL)); rawpanel=np.load(REF,allow_pickle=False)
 # Stratified and motion-unique sample, deterministically allocated: 4 stationary,4 walking,2 running,3 jumping,3 dancing.
 target={'stationary':4,'walking':4,'running':2,'jumping':3,'dancing':3}; rng=np.random.default_rng(20261215)
 indices=[]
 for cat,k in target.items():
  candidates=[i for i,row in enumerate(panel['items']) if row['category']==cat]
  bymid={}
  for i in candidates: bymid.setdefault(panel['items'][i]['motion_id'],i)
  ids=list(bymid.values()); rng.shuffle(ids); indices.extend(ids[:k])
 rng.shuffle(indices)  # randomize before the 8/8 calibration/held-out split
 rows=[panel['items'][i] for i in indices]
 ref_ids=rawpanel['motion_ids'].tolist(); ref_idx=[ref_ids.index(r['motion_id']) for r in rows]
 evm=np.load(REPO/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32); evs=np.load(REPO/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
 physical=rawpanel['normalized_motions'][ref_idx]*evs[None,None]+evm[None,None]
 lengths=np.asarray([int(rawpanel['lengths'][i]) for i in ref_idx]); captions=[r['caption'] for r in rows]
 tm=torch.tensor(np.load(DATA/'Mean.npy'),device=device,dtype=torch.float32); ts=torch.tensor(np.load(DATA/'Std.npy'),device=device,dtype=torch.float32)
 x=torch.as_tensor((physical-tm.cpu().numpy()[None,None].astype(np.float32))/ts.cpu().numpy()[None,None].astype(np.float32),device=device)
 b=len(rows); max_t=int(lengths.max()); max_l=max_t//4
 # crop to AE-aligned valid lengths; panel guarantees multiples of four
 x=x[:,:max_l*4]
 with torch.no_grad():
  z0=ae.encode(x).permute(0,2,1).contiguous()
  cond=model.encode_text(captions)
 b6=load_b6_model('cpu',checkpoint=str(B6)).eval().to(device); b6.requires_grad_(False); ui=load_ui(); cfg=ui.Config(name='e1_reconciliation',arm='unrestricted')
 sups=[]
 for i in range(b):
  L=int(lengths[i]); jj=__import__('models.endpoint_reconstruction',fromlist=['recover_from_ric_torch']).recover_from_ric_torch(torch.as_tensor(physical[i,:L],device=device)[None])[0].detach().cpu().numpy()
  sups.append(infer_coherent_b6_supervision(b6,ui,jj,cfg,seed=66400+i))
 diffusion=model.DiffMLPs.train_diffusion; tvals=(0,9,24); rowsout=[]; base=[]
 selected_masks=[]; noisetensors=[]
 gen_noise=torch.Generator(device=device).manual_seed(2026121501)
 for i in range(b):
  n=int(lengths[i]//4); lmask=torch.zeros((n,),device=device,dtype=torch.bool)
  rr=np.random.default_rng(8000+i); order=rr.permutation(n); lmask[torch.as_tensor(order[:max(1,n//2)],device=device)]=True
  selected_masks.append(lmask)
  noisetensors.append(torch.randn((n,512),generator=gen_noise,device=device))
 # calibration from t0 partial only; one scalar, not tuned on held-out cases
 norms=[]
 for i in range(8):
  n=int(lengths[i]//4); clean=z0[i,:n]
  inp=clean.clone(); inp[selected_masks[i]]=model.mask_latent[0,0]
  pad=torch.zeros((1,n),device=device,dtype=torch.bool); c=model.forward(inp[None],cond[i:i+1],pad)[0]
  tt=torch.zeros((n,),device=device,dtype=torch.long); zt=diffusion.q_sample(clean,tt,noise=noisetensors[i])
  with torch.no_grad(): eps=model.DiffMLPs.net(zt,tt,c=c)
  abar=torch.as_tensor(diffusion.alphas_cumprod[0],device=device,dtype=clean.dtype)
  xhat=((zt-torch.sqrt(1-abar)*eps)/torch.sqrt(abar)).detach()
  v=xhat.clone().requires_grad_(True)
  native_eps=(zt-torch.sqrt(abar)*v)/torch.sqrt(1-abar)
  native=((native_eps[ selected_masks[i] ]-noisetensors[i][selected_masks[i]])**2).mean()
  coh=torch.where(selected_masks[i][:,None],v,clean)
  phys,_,_,_=physics(coh[None],int(lengths[i]),sups[i],ae,tm,ts,device)
  gn=torch.autograd.grad(native,v,retain_graph=True)[0][selected_masks[i]].norm()
  gp=torch.autograd.grad(phys,v)[0][selected_masks[i]].norm()
  norms.append((float(gn),float(gp)))
 lam=0.05*np.mean([x[0] for x in norms])/max(np.mean([x[1] for x in norms]),1e-30)
 print('calibration_lambda',lam,flush=True)
 for i,row in enumerate(rows):
  n=int(lengths[i]//4); clean=z0[i,:n]; mask=selected_masks[i]; noise=noisetensors[i]; pad=torch.zeros((1,n),device=device,dtype=torch.bool)
  with torch.no_grad():
   ref_dec=ae.decode(clean[None].transpose(1,2))[0,:int(lengths[i])]*ts+tm
   from models.endpoint_reconstruction import recover_from_ric_torch
   ref_joints=recover_from_ric_torch(ref_dec[None])[0]
  inp=clean.clone(); inp[mask]=model.mask_latent[0,0]
  with torch.no_grad(): c=model.forward(inp[None],cond[i:i+1],pad)[0]
  for t in tvals:
   tt=torch.full((n,),t,device=device,dtype=torch.long); zt=diffusion.q_sample(clean,tt,noise=noise)
   with torch.no_grad(): eps=model.DiffMLPs.net(zt,tt,c=c)
   abar=torch.as_tensor(diffusion.alphas_cumprod[t],device=device,dtype=clean.dtype)
   xhat=((zt-torch.sqrt(1-abar)*eps)/torch.sqrt(abar)).detach()
   for context in ('partial','all'):
    usemask=mask if context=='partial' else torch.ones_like(mask)
    # For all-mask context, recompute MAR context using every valid token masked.
    if context=='all': inp2=model.mask_latent[0,0].expand_as(clean); c2=model.forward(inp2[None],cond[i:i+1],pad)[0]
    else: c2=c
    # Predictions differ with context; use its actual predicted epsilon/x0.
    with torch.no_grad(): eps2=model.DiffMLPs.net(zt,tt,c=c2)
    xh=((zt-torch.sqrt(1-abar)*eps2)/torch.sqrt(abar)).detach()
    v=xh.clone().requires_grad_(True)
    epred=(zt-torch.sqrt(abar)*v)/torch.sqrt(1-abar)
    native=((epred[usemask]-noise[usemask])**2).mean()
    coh=torch.where(usemask[:,None],v,clean)
    phys,decoded,joints,pm=physics(coh[None],int(lengths[i]),sups[i],ae,tm,ts,device)
    frame_mask=usemask.repeat_interleave(4)[:int(lengths[i])]
    local=((decoded[frame_mask]-ref_dec[frame_mask])/ts).square().mean()
    global_pos=(joints[frame_mask]-ref_joints[frame_mask]).square().sum(-1).mean()
    # Component gradients are in predicted clean-latent coordinates.
    gn=torch.autograd.grad(native,v,retain_graph=True)[0]; gp=torch.autograd.grad(phys,v,retain_graph=True)[0]
    gl=torch.autograd.grad(local,v,retain_graph=True)[0]; gg=torch.autograd.grad(global_pos,v,retain_graph=True)[0]
    gnorm=float(gn[usemask].norm()); pnorm=float(gp[usemask].norm()); dot=float((gn[usemask]*gp[usemask]).sum())
    cosine=dot/(gnorm*pnorm) if gnorm*pnorm else None
    lnorm=float(gl[usemask].norm()); wnorm=float(gg[usemask].norm())
    native_local_cos=float((gn[usemask]*gl[usemask]).sum()/(gnorm*lnorm)) if gnorm*lnorm else None
    native_global_cos=float((gn[usemask]*gg[usemask]).sum()/(gnorm*wnorm)) if gnorm*wnorm else None
    local_phys_cos=float((gl[usemask]*gp[usemask]).sum()/(lnorm*pnorm)) if lnorm*pnorm else None
    world_phys_cos=float((gg[usemask]*gp[usemask]).sum()/(wnorm*pnorm)) if wnorm*pnorm else None
    comb=gn+lam*gp
    for obj,g in [('native',gn),('b6',gp),('native_plus_b6',comb)]:
     for radius in (0.005,0.025):
      select=g[usemask]; denom=select.norm().clamp_min(1e-30); dz=torch.zeros_like(v); dz[usemask]=-select*(radius*clean[usemask].norm()/denom)
      vnew=(xh+dz).detach(); cohnew=torch.where(usemask[:,None],vnew,clean)
      plnew,decnew,jnew,pnew=physics(cohnew[None],int(lengths[i]),sups[i],ae,tm,ts,device)
      posrmse=float(torch.sqrt(((jnew-joints.detach())**2).sum(-1).mean()).detach())
      rowsout.append(dict(motion_id=row['motion_id'],category=row['category'],caption=row['caption'],split='calibration' if i<8 else 'heldout',timestep=t,mask=context,objective=obj,trust_radius=radius,
       native_grad_norm=gnorm,b6_grad_norm=pnorm,b6_to_native_ratio=pnorm/max(gnorm,1e-30),gradient_cosine=cosine,lambda_calibrated=lam,
       calibrated_b6_to_native_ratio=lam*pnorm/max(gnorm,1e-30),
       local_reconstruction_grad_norm=lnorm,world_position_grad_norm=wnorm,
       native_local_gradient_cosine=native_local_cos,native_world_gradient_cosine=native_global_cos,
       local_b6_gradient_cosine=local_phys_cos,world_b6_gradient_cosine=world_phys_cos,
       fixed_b6_nll_before=float(phys.detach()),fixed_b6_nll_after=float(plnew.detach()),
       local_feature_mse_before=float(local.detach()),
       local_feature_mse_after=float((((decnew[frame_mask]-ref_dec[frame_mask])/ts).square().mean()).detach()),
       world_position_mse_before=float(global_pos.detach()),
       world_position_mse_after=float(((jnew[frame_mask]-ref_joints[frame_mask]).square().sum(-1).mean()).detach()),
       fixed_b6_sticking_speed_before=pm['mean_fixed_support_speed_mps'],fixed_b6_sticking_speed_after=pnew['mean_fixed_support_speed_mps'],
       world_joint_change_rmse_m=posrmse,selected_latent_step_norm_ratio=float(dz[usemask].norm()/clean[usemask].norm())))
 print('rows',len(rowsout),flush=True)
 with open(OUT/'E1_per_case.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rowsout[0]));w.writeheader();w.writerows(rowsout)
 manifest={'status':'completed_bounded_probe','device':torch.cuda.get_device_name(device),'gpu_index':2,'checkpoint':str(CKPT),'checkpoint_sha256':sha(CKPT),'ae_checkpoint':str(AECK),'ae_sha256':sha(AECK),'b6_checkpoint':str(B6),'b6_sha256':sha(B6),'prediction':'native epsilon; direct-z0 not substituted','timesteps':list(tvals),'masks':['deterministic 50% partial','all-mask'],'noise':'one common noise tensor per motion shared over mask/timestep','split':'8 calibration, 8 held-out source motions','selected_motion_ids':[r['motion_id'] for r in rows],'panel_indices':indices,'selection_seed':20261215,'lambda':float(lam),'sigma_vel_sq':8.793241e-7,'no_optimizer_steps':True,'parameter_updates':False,'analysis':'native epsilon and fixed B6 gradients wrt predicted clean latents; nonlinear trust-radius responses','output_rows':len(rowsout)}
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps({'status':manifest['status'],'lambda':lam,'rows':len(rowsout)},indent=2))

if __name__=='__main__': main()
