#!/usr/bin/env python3
"""Frozen-AE latent-only contact-loss feasibility diagnostic; no model updates."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]; EXP=ROOT/'experiments'/'from_scratch'; OUT=EXP/'diagnostics'/'mar_free_physical_supervision'
sys.path.insert(0,str(ROOT)); sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from models.AE import AE_models
from models.endpoint_reconstruction import recover_from_ric_torch, support_point_positions_torch
from original_raw_B6_source.inference import load_model as load_b6_model
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric

AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'); REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz'); DATA=Path('/disk4/jaehoon/HumanML3D')
DEVICE=torch.device('cuda:2'); FPS=20.; SIG_V=8.793240543442016e-7; SIG_A=8.222277092057588e-6

def ui_module():
 p='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'; s=importlib.util.spec_from_file_location('ui_latent_opt',p); m=importlib.util.module_from_spec(s); sys.modules[s.name]=m; s.loader.exec_module(m); return m

def runs(mask):
 d=np.diff(np.r_[False,np.asarray(mask,bool),False].astype(np.int8)); return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))

def make_cases():
 items=json.loads((EXP/'diagnostics'/'representation_diagnostic'/'subset_64_manifest.json').read_text()); selected=[]
 for cat in ('stationary','walking','jumping','dancing'):
  rr=[r for r in items if r.get('category')==cat]
  if rr: selected.append(sorted(rr,key=lambda x:int(x['panel_index']))[0])
 rz=np.load(REF,allow_pickle=False); idx=[int(r['panel_index']) for r in selected]; lengths=rz['lengths'][idx].astype(int)
 evm=np.load(ROOT/'utils'/'eval_mean_std'/'t2m'/'eval_mean.npy'); evs=np.load(ROOT/'utils'/'eval_mean_std'/'t2m'/'eval_std.npy'); rec=rz['normalized_motions'][idx].astype(np.float32)*evs+evm
 q=EXP/'diagnostics'/'mar_cfg_ablation'/'generations'/'M3_final.npz'; z=np.load(q,allow_pickle=False); lut={int(v):i for i,v in enumerate(z['panel_indices'])}; ix=[lut[i] for i in idx]
 return selected,lengths,rec,z['physical_motions'][ix].astype(np.float32),z['latents'][ix].astype(np.float32)

def episode_masks(state,points,length):
 # learned fixed B6 MAP sticking states, split at active support landmark changes
 states=np.asarray(state).argmax(-1); out=[]
 for side in range(2):
  lm=np.where(np.isin(states[side],[1,3]),1,np.where(states[side]==5,2,-1))
  for a,b in runs(np.isin(states[side],[1,3,5])):
   if b-a>=4:
    # split if PAD/TOE support target changes
    for aa,bb in runs(lm[a:b]==1):
     if bb-aa>=4: out.append((side,1,a+aa,a+bb,'b6_sticking'))
    for aa,bb in runs(lm[a:b]==2):
     if bb-aa>=4: out.append((side,2,a+aa,a+bb,'b6_sticking'))
 # B6-independent fixed geometry proxy: initially within 20mm of plane and |vy| <= 0.15 m/s.
 y=points[...,1]; vy=np.zeros_like(y); vy[1:]=(y[1:]-y[:-1])*FPS
 for side in range(2):
  idx=np.argmin(np.abs(y[:,side,1:3]),axis=-1)+1; h=np.take_along_axis(y[:,side],idx[:,None],axis=1)[:,0]; v=np.take_along_axis(vy[:,side],idx[:,None],axis=1)[:,0]
  active=(np.abs(h)<=.02)&(np.abs(v)<=.15)
  for a,b in runs(active):
   if b-a>=4:
    # Region choice is frozen from initial motion.
    reg=int(np.median(idx[a:b])); out.append((side,reg,a,b,'geometry_near20_vy15'))
 return out

def physical_losses(phys,geom,episodes):
 joints=recover_from_ric_torch(phys[None]); pts=torch.stack([support_point_positions_torch(joints[:,:,7],joints[:,:,10],geom[0:1]).squeeze(0),support_point_positions_torch(joints[:,:,8],joints[:,:,11],geom[1:2]).squeeze(0)],dim=1)
 losses={'velocity':phys.new_zeros(()),'anchor':phys.new_zeros(())}; nvel=nanc=0
 for side,reg,a,b,tag in episodes:
  if b-a<4: continue
  xy=pts[a:b,side,reg][:,[0,2]]
  if len(xy)>1:
   losses['velocity']=losses['velocity']+((xy[1:]-xy[:-1])**2).sum()/SIG_V; nvel+=len(xy)-1
   losses['anchor']=losses['anchor']+((xy-xy.mean(0,keepdim=True))**2).sum()/SIG_A; nanc+=len(xy)
 losses['velocity']=losses['velocity']/max(nvel*2,1); losses['anchor']=losses['anchor']/max(nanc*2,1)
 return losses,joints.squeeze(0),pts

def metrics(z,z0,phys0,phys,j0,j,pts,episodes):
 # fixed-mask residuals plus B6-independent geometric/kinematic preservation metrics
 dlatent=torch.linalg.norm(z-z0)/torch.linalg.norm(z0).clamp_min(1e-12)
 mpjpe=torch.linalg.norm(j-j0,dim=-1).mean(); root_rms=torch.linalg.norm(j[:,0][:,[0,2]]-j0[:,0][:,[0,2]],dim=-1).square().mean().sqrt()
 root_speed=torch.linalg.norm(torch.diff(j[:,0][:,[0,2]],dim=0)*FPS,dim=-1).mean(); joint_acc=torch.linalg.norm(torch.diff(j,n=2,dim=0)*FPS**2,dim=-1).mean()
 pts_np=pts.detach().cpu().numpy(); yy=pts_np[...,1]; abs_y=np.abs(yy[:,:,1:3]); idx=np.argmin(abs_y,axis=-1)+1; minabs=np.min(abs_y,axis=-1); minh=np.take_along_axis(yy[:,:,1:3],np.argmin(abs_y,axis=-1)[...,None],axis=-1)[...,0]
 near=minabs<=.02; dv=np.diff(pts_np,axis=0)*FPS; hv=np.zeros((len(dv),2))
 for t in range(1,len(pts_np)):
  for side in range(2): hv[t-1,side]=np.linalg.norm(dv[t-1,side,idx[t,side],[0,2]])
 near_trans=near[1:]&near[:-1]; nearv=hv[near_trans]
 fixed_speeds=[]; fixed_nets=[]
 for side,reg,a,b,_ in episodes:
  if b-a<2: continue
  q=pts[a:b,side,reg][:,[0,2]]; fixed_speeds.extend(torch.linalg.norm(torch.diff(q,dim=0)*FPS,dim=-1).detach().cpu().tolist()); fixed_nets.append(float(torch.linalg.norm(q[-1]-q[0]).item()))
 return {'relative_latent_displacement':float(dlatent.item()),'joint_mpjpe_from_initial_m':float(mpjpe.item()),'root_xz_rms_shift_m':float(root_rms.item()),'root_speed_mps':float(root_speed.item()),'joint_acceleration_mps2':float(joint_acc.item()),'near20_coverage':float(near.mean()),'near20_penetration_gt5mm_fraction':float(np.mean(minh[near]<-.005)) if near.any() else None,'near20_horizontal_speed_mps':float(nearv.mean()) if nearv.size else None,'fixed_mask_contact_speed_mps':float(np.mean(fixed_speeds)) if fixed_speeds else None,'fixed_mask_episode_net_displacement_m':float(np.mean(fixed_nets)) if fixed_nets else None}

def main():
 OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); torch.cuda.set_device(DEVICE)
 items,lengths,rec,gen,zgen=make_cases(); ui=ui_module(); b6=load_b6_model(DEVICE,checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval(); b6.requires_grad_(False); cfg=ui.Config(name='mar_free_latent',arm='unrestricted')
 tm=torch.as_tensor(np.load(DATA/'Mean.npy'),device=DEVICE,dtype=torch.float32); ts=torch.as_tensor(np.load(DATA/'Std.npy'),device=DEVICE,dtype=torch.float32)
 ae=AE_models['AE_Model'](input_width=67).to(DEVICE); ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']); ae.eval(); ae.requires_grad_(False)
 out=[]; reps={}; strengths=(.1,1.,10.); regs=(.1,1.)
 for case in ('generated_MAR1_CFG1','recorded_AE_reconstruction'):
  basephys=gen if case.startswith('generated') else rec
  if case.startswith('generated'): zbase=torch.as_tensor(zgen,device=DEVICE,dtype=torch.float32)
  else:
   with torch.no_grad(): zbase=ae.encode((torch.as_tensor(rec,device=DEVICE)-tm)/ts)
  for i,item in enumerate(items):
   L=int(lengths[i]); p0=basephys[i,:L]
   jnp=recover_from_ric(p0)
   pot=ui.foot_potentials(b6,jnp,samples=8,seed=664101+int(item['panel_index'])); post=ui.infer(pot,cfg); state=post['state']
   points=pot['mean_points'].transpose(1,0,2,3); episodes=episode_masks(state,points,L)
   # posterior mean geometry exactly matches foot_potentials' zero-noise mean_geometry path
   batch=ui.make_batch(jnp,DEVICE); params=b6.encode(batch['ankle'],batch['toe'],batch['lengths']); sides=batch['sides']
   gnoise=torch.zeros((1,2,6),device=DEVICE,dtype=batch['ankle'].dtype)
   geom,_=b6.geometry_posterior.sample_and_kl(params,b6.geometry_mean[sides],b6.geometry_cov[sides],gnoise); geom=geom.squeeze(0).detach()
   z0=zbase[i:i+1,:,:L].detach(); zvar=z0.var().clamp_min(1e-6)
   with torch.no_grad():
    phys0=(ae.decode(z0)*ts+tm).squeeze(0)[:L]; j0=recover_from_ric_torch(phys0[None]).squeeze(0)
    l0,_,_=physical_losses(phys0,geom,episodes)
   for maskname in ('b6_sticking','geometry_near20_vy15'):
    eps=[e for e in episodes if e[4]==maskname]
    if not eps: continue
    with torch.no_grad(): l0mask,_,_=physical_losses(phys0,geom,eps)
    # Explicit no-optimization row for this frozen contact set.
    out.append({'source':case,'motion_id':item['motion_id'],'category':item.get('category','other'),'mask':maskname,'objective':'none','physical_strength':0.,'latent_regularization':0.,'initial_velocity_nll':float(l0mask['velocity'].item()),'initial_anchor_nll':float(l0mask['anchor'].item()),'final_velocity_nll':float(l0mask['velocity'].item()),'final_anchor_nll':float(l0mask['anchor'].item()),**metrics(z0,z0,phys0,phys0,j0,j0,physical_losses(phys0,geom,eps)[2],eps)})
    for method in ('velocity','anchor','combined'):
     for strength in strengths:
      for reg in regs:
       z=torch.nn.Parameter(z0.clone()); opt=torch.optim.Adam([z],lr=.01)
       for _ in range(24):
        opt.zero_grad(set_to_none=True); phys=ae.decode(z)*ts+tm; phys=phys[0,:L]
        ls,j,pts=physical_losses(phys,geom,eps)
        pl=ls['velocity'] if method=='velocity' else ls['anchor'] if method=='anchor' else ls['velocity']+ls['anchor']
        latent_reg=((z-z0)**2).mean()/zvar
        loss=strength*pl+reg*latent_reg; loss.backward(); torch.nn.utils.clip_grad_norm_([z],5.); opt.step()
       with torch.no_grad():
        pf=ae.decode(z)*ts+tm; pf=pf[0,:L]; lf,jf,ptf=physical_losses(pf,geom,eps)
        fixed=lf['velocity'] if method=='velocity' else lf['anchor'] if method=='anchor' else lf['velocity']+lf['anchor']
        init_fixed=l0mask['velocity'] if method=='velocity' else l0mask['anchor'] if method=='anchor' else l0mask['velocity']+l0mask['anchor']
        row={'source':case,'motion_id':item['motion_id'],'category':item.get('category','other'),'mask':maskname,'objective':method,'physical_strength':strength,'latent_regularization':reg,'initial_velocity_nll':float(l0mask['velocity'].item()),'initial_anchor_nll':float(l0mask['anchor'].item()),'final_velocity_nll':float(lf['velocity'].item()),'final_anchor_nll':float(lf['anchor'].item()),'selected_objective_ratio_final_over_initial':float((fixed/init_fixed.clamp_min(1e-12)).item()),**metrics(z.detach(),z0,phys0,pf,j0,jf,ptf,eps)}
        out.append(row)
        if strength==1. and reg==1.:
         reps[f'{case}_{item["motion_id"]}_{maskname}_{method}']=pf.detach().cpu().numpy().astype(np.float32)
   print('optimized',case,item['motion_id'],len(episodes),flush=True)
 results={'device':torch.cuda.get_device_name(DEVICE),'model_parameters_updated':False,'ae_parameters_updated':False,'n_motion_ids':len(items),'motions':[{'motion_id':r['motion_id'],'category':r.get('category')} for r in items],'fixed_contact_states':'B6 MAP sticking or B6-independent initial 20-mm/vertical-speed geometric episodes; masks, region and geometry fixed during each optimization','contact_supervision_limitation':'No force-plate or externally verified ground-truth contact trajectories exist in this HumanML3D panel; recorded-reference B6 paths are teacher proxies, not ground truth.','optimizer':'Adam on z only; 24 steps, lr 0.01; z regularization normalized by initial latent variance; physical strengths .1/1/10; regularization .1/1.','results':out}
 (OUT/'latent_optimization_results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n'); np.savez_compressed(OUT/'latent_optimization_representatives.npz',**reps)
 # Summary table/figure: tradeoff between fixed physical objective and pose distortion.
 fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
 for meth in ('velocity','anchor','combined'):
  rr=[r for r in out if r['objective']==meth and r['physical_strength']==1. and r['latent_regularization']==1. and r['mask']=='b6_sticking']
  ax.scatter([r['joint_mpjpe_from_initial_m']*100 for r in rr],[r['final_velocity_nll']+r['final_anchor_nll'] for r in rr],label=meth,alpha=.8)
 ax.set_xlabel('Pose distortion from initial (MPJPE, cm)'); ax.set_ylabel('Fixed B6 physical NLL proxy'); ax.set_title('Latent-only correction tradeoff (B6 masks fixed)'); ax.grid(alpha=.25); ax.legend(); fig.savefig(OUT/'latent_optimization_tradeoff.png',dpi=180); plt.close(fig)
 print('saved',OUT/'latent_optimization_results.json',flush=True)

if __name__=='__main__': main()
