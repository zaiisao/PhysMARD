#!/usr/bin/env python3
"""Capture direct-x0 estimates through native MAR=1, CFG=1 DDPM sampling."""
import argparse, importlib.util, json, random, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]; EXP=ROOT/'experiments'/'from_scratch'; OUT=EXP/'diagnostics'/'mar_free_physical_supervision'/'ddpm_trajectory'
sys.path.insert(0,str(ROOT)); sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from models.MARDM import MARDM_models
from models.AE import AE_models
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric, smooth_linear_extrap
from models.endpoint_reconstruction import support_point_positions_torch
from original_raw_B6_source.inference import load_model as load_b6_model

CKPT=Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'); AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'); DATA=Path('/disk4/jaehoon/HumanML3D')

def get_ui():
 p='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'; s=importlib.util.spec_from_file_location('ui_ddpm_traj',p); m=importlib.util.module_from_spec(s); sys.modules[s.name]=m; s.loader.exec_module(m); return m

def intervals(mask):
 d=np.diff(np.r_[False,np.asarray(mask,bool),False].astype(np.int8)); return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--motion-slot',type=int,required=True); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--seed',type=int,default=712046); args=ap.parse_args()
 torch.set_num_threads(4); device=torch.device(args.device); torch.cuda.set_device(device); OUT.mkdir(parents=True,exist_ok=True)
 panel=json.loads((EXP/'diagnostics'/'representation_diagnostic'/'subset_64_manifest.json').read_text())
 selected=[]
 for cat in ('stationary','walking','jumping','dancing'):
  rr=[r for r in panel if r.get('category')==cat]
  if rr: selected.append(sorted(rr,key=lambda x:int(x['panel_index']))[0])
 item=selected[args.motion_slot]; length=int(item['frames']); n_tok=length//4
 ck=torch.load(CKPT,map_location='cpu',weights_only=False); model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(device); model.load_state_dict(ck['ema_mardm'],strict=False); model.eval(); model.requires_grad_(False)
 ae=AE_models['AE_Model'](input_width=67).to(device); ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']); ae.eval(); ae.requires_grad_(False)
 trm=torch.as_tensor(np.load(DATA/'Mean.npy'),device=device,dtype=torch.float32); trs=torch.as_tensor(np.load(DATA/'Std.npy'),device=device,dtype=torch.float32)
 torch.manual_seed(args.seed+args.motion_slot); torch.cuda.manual_seed_all(args.seed+args.motion_slot); np.random.seed(args.seed+args.motion_slot); random.seed(args.seed+args.motion_slot)
 captured=[]; orig=model.DiffMLPs.net.forward
 def hook(x,t,c):
  y=orig(x,t,c); captured.append({'t':int(t[0].item()),'xt':x.detach().to(torch.float16).cpu().numpy(),'x0':y.detach().to(torch.float16).cpu().numpy()}); return y
 model.DiffMLPs.net.forward=hook
 with torch.no_grad():
  lat=model.generate([item['caption']],torch.tensor([n_tok],device=device),timesteps=1,cond_scale=1.,temperature=1.,hard_pseudo_reorder=False)
 model.DiffMLPs.net.forward=orig
 assert len(captured)==50, f'expected 50 inner steps, got {len(captured)}'
 # Decode all direct-x0 estimates in reverse-timestep call order.
 trm_cpu=trm; trs_cpu=trs
 xs=[]; phys=[]; ts=[]
 for rr in captured:
  z=torch.as_tensor(rr['x0'],device=device,dtype=torch.float32).reshape(1,n_tok,512).permute(0,2,1)
  with torch.no_grad(): mm=ae.decode(z)*trs_cpu+trm_cpu
  phys.append(mm[0,:length].detach().cpu().numpy().astype(np.float32)); ts.append(rr['t'])
  xs.append(rr['x0'].reshape(n_tok,512))
 final_phys=phys[-1]; final_j=recover_from_ric(final_phys)
 # Infer one terminal B6 state/geometry sample and freeze its active point labels along the denoising path.
 ui=get_ui(); b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval(); b6.requires_grad_(False); cfg=ui.Config(name='mar_free_ddpm_trajectory',arm='unrestricted')
 pot=ui.foot_potentials(b6,final_j,samples=8,seed=822013+int(item['panel_index'])); post=ui.infer(pot,cfg); states=np.asarray(post['state']).argmax(-1)
 batch=ui.make_batch(final_j,'cpu'); params=b6.encode(batch['ankle'],batch['toe'],batch['lengths']); noise=torch.zeros((1,2,6),dtype=batch['ankle'].dtype); geom,_=b6.geometry_posterior.sample_and_kl(params,b6.geometry_mean[batch['sides']],b6.geometry_cov[batch['sides']],noise); geom=geom.squeeze(0)
 reg_by_side=[]
 for side in range(2):
  state=states[side]; reg=np.where(np.isin(state,[1,2,3,4]),1,np.where(np.isin(state,[5,6]),2,-1)); eps=[]
  for r in (1,2):
   for a,b in intervals(reg==r):
    if b-a>=3: eps.append((r,a,b))
  reg_by_side.append(eps)
 rows=[]
 for k,(t,feat) in enumerate(zip(ts,phys)):
  j=recover_from_ric(feat); jt=torch.as_tensor(j,dtype=torch.float32)[None]; pp=torch.stack([support_point_positions_torch(jt[:,:,7],jt[:,:,10],geom[0:1]).squeeze(0),support_point_positions_torch(jt[:,:,8],jt[:,:,11],geom[1:2]).squeeze(0)],dim=1).numpy()
  stick_v=[]; ground_v=[]; drift=[]; jitter=[]; nets=[]
  for side in range(2):
   for reg,a,b in reg_by_side[side]:
    q=pp[a:b,side,reg][:,[0,2]]; v=np.linalg.norm(np.diff(q,axis=0)*20,axis=-1); ground_v.extend(v.tolist());
    ss=np.isin(states[side,a+1:b],[1,3,5]); stick_v.extend(v[ss].tolist())
    w=5 if b-a>=5 else 3; sm=smooth_linear_extrap(q,w); drift.extend(np.linalg.norm(np.diff(sm,axis=0)*20,axis=-1).tolist()); jitter.append(float(np.sqrt(np.mean(np.sum((q-sm)**2,axis=-1)))))
    nets.append(float(np.linalg.norm(q[-1]-q[0])))
  rootv=np.linalg.norm(np.diff(j[:,0][:,[0,2]],axis=0)*20,axis=-1).mean(); acc=np.linalg.norm(np.diff(j,n=2,axis=0)*400,axis=-1).mean()
  rows.append({'ddpm_call_index':k,'timestep':int(t),'mean_terminal_mask_grounded_speed_mps':float(np.mean(ground_v)) if ground_v else None,'mean_terminal_mask_sticking_speed_mps':float(np.mean(stick_v)) if stick_v else None,'low_frequency_speed_mps':float(np.mean(drift)) if drift else None,'high_frequency_jitter_cm':float(np.mean(jitter)*100) if jitter else None,'episode_net_displacement_cm':float(np.mean(nets)*100) if nets else None,'root_speed_mps':float(rootv),'joint_acceleration_mps2':float(acc),'motion_mpje_from_final_m':float(np.linalg.norm(j-final_j,axis=-1).mean())})
 out={'motion_id':item['motion_id'],'category':item.get('category'),'panel_index':int(item['panel_index']),'device':torch.cuda.get_device_name(device),'checkpoint_total_it':int(ck['total_it']),'outer_MAR_iterations':1,'CFG':1.0,'inner_steps':len(captured),'seed':args.seed+args.motion_slot,'step_results':rows,'fixed_contact_mask':'terminal generated sequence B6 MAP grounded state and support region; held fixed over the same DDPM reverse trajectory; not a reference mask'}
 stem=f"motion_{args.motion_slot}_{item['motion_id']}"
 np.savez_compressed(OUT/f'{stem}.npz',direct_x0=np.stack(xs).astype(np.float16),decoded_physical_motions=np.stack(phys).astype(np.float16),timesteps=np.asarray(ts),terminal_b6_states=states.astype(np.int8),terminal_geometry=geom.detach().numpy().astype(np.float32))
 (OUT/f'{stem}.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True); x=np.arange(50)
 for key,label in [('mean_terminal_mask_grounded_speed_mps','grounded speed'),('mean_terminal_mask_sticking_speed_mps','sticking speed'),('low_frequency_speed_mps','low-frequency drift')]: axs[0].plot(x,[r[key] if r[key] is not None else np.nan for r in rows],label=label)
 axs[1].plot(x,[r['high_frequency_jitter_cm'] if r['high_frequency_jitter_cm'] is not None else np.nan for r in rows],label='jitter'); axs[1].plot(x,[r['motion_mpje_from_final_m']*100 for r in rows],label='pose distance to final (cm)')
 for ax in axs: ax.grid(alpha=.25); ax.set_xlabel('DDPM call index (0 = highest noise, 49 = clean)')
 axs[0].set_ylabel('m/s'); axs[1].set_ylabel('cm'); axs[0].legend(); axs[1].legend(); fig.suptitle(f"{item['motion_id']} {item.get('category')}: MAR1 CFG1 reverse trajectory"); fig.savefig(OUT/f'{stem}.png',dpi=170); plt.close(fig)
 print('saved',OUT/f'{stem}.json',flush=True)

if __name__=='__main__': main()
