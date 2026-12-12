#!/usr/bin/env python3
"""Matched root/heading/limb cancellation decomposition on saved motions."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import math

ROOT=Path(__file__).resolve().parents[3]; EXP=ROOT/'experiments'/'from_scratch'; OUT=EXP/'diagnostics'/'physical_gradient_coordination'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
DATA=Path('/disk4/jaehoon/HumanML3D')
IDS=['001637','M009433','M005441','M014280','M012187']

def ui_module():
 p='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'; s=importlib.util.spec_from_file_location('ui_coord',p); m=importlib.util.module_from_spec(s); sys.modules[s.name]=m; s.loader.exec_module(m); return m

def moving_average(x,w=5):
 if len(x)==0:return x
 pad=w//2; xp=np.pad(x,((pad,pad),(0,0)),mode='edge'); return np.stack([xp[i:i+w].mean(0) for i in range(len(x))],axis=0)

def get_runs(mask):
 d=np.diff(np.r_[False,np.asarray(mask,bool),False].astype(np.int8)); return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))

def sanitize(x):
 if isinstance(x,dict):return {k:sanitize(v) for k,v in x.items()}
 if isinstance(x,list):return [sanitize(v) for v in x]
 if isinstance(x,(float,np.floating)) and not math.isfinite(float(x)):return None
 if isinstance(x,np.generic):return x.item()
 return x

def decompose(feat,length,sup,geom):
 from models.endpoint_reconstruction import recover_from_ric_torch,support_point_positions_torch
 ft=torch.as_tensor(feat[:length],dtype=torch.float32)[None]
 joints=recover_from_ric_torch(ft)[0]
 # Convert ankle/toe local RIC coordinates to the same support points in local yaw coordinates.
 local=ft[...,4:67].reshape(1,length,21,3)
 lp=support_point_positions_torch(local[:,:,6],local[:,:,9],geom[0:1]).squeeze(0)
 rp=support_point_positions_torch(local[:,:,7],local[:,:,10],geom[1:2]).squeeze(0)
 ang=torch.zeros(length); ang[1:]=ft[0,:-1,0]; ang=torch.cumsum(ang,dim=0); theta=-2*ang
 c,s=torch.cos(theta),torch.sin(theta)
 root=joints[:,0][:,[0,2]].numpy()
 points_local=torch.stack([lp,rp]).numpy() # [side,T,landmark,xyz]
 eps=[]
 for side,key in enumerate(['episodes_left','episodes_right']):
  for lm,a,b in sup[key]:
   if b-a<2:continue
   q=points_local[side,a:b,lm][:,[0,2]]
   # R_y(theta) in HumanML3D x,z convention.
   u=np.stack([c[a:b].numpy()*q[:,0]+s[a:b].numpy()*q[:,1],-s[a:b].numpy()*q[:,0]+c[a:b].numpy()*q[:,1]],axis=-1)
   # Independently compare with world-space geometry helper.
   wpts=support_point_positions_torch(joints[None,:,7+side],joints[None,:,10+side],geom[side:side+1]).squeeze(0).detach().numpy()[a:b,lm][:,[0,2]]
   if np.max(np.abs((root[a:b]+u)-wpts))>2e-4:
    raise RuntimeError(f'local/world support-point transform mismatch {np.max(np.abs((root[a:b]+u)-wpts))}')
   rr=np.diff(root[a:b],axis=0); du=np.diff(u,axis=0); dp=np.diff(wpts,axis=0)
   # Further split root-relative motion into heading change and local limb/support-point change.
   q0=q[:-1]; q1=q[1:]; c0=c[a:b-1].numpy(); s0=s[a:b-1].numpy(); c1=c[a+1:b].numpy(); s1=s[a+1:b].numpy()
   u_heading=np.stack([(c1-c0)*q0[:,0]+(s1-s0)*q0[:,1],-(s1-s0)*q0[:,0]+(c1-c0)*q0[:,1]],axis=-1)
   u_limb=np.stack([c1*(q1[:,0]-q0[:,0])+s1*(q1[:,1]-q0[:,1]),-s1*(q1[:,0]-q0[:,0])+c1*(q1[:,1]-q0[:,1])],axis=-1)
   recon=rr+u_heading+u_limb
   for band,rv,uv in [('all',rr,du)]:
    er=np.sum(rv*rv,axis=-1); eu=np.sum(uv*uv,axis=-1); cross=2*np.sum(rv*uv,axis=-1); ep=np.sum(dp*dp,axis=-1)
   centered_cross=float(2*np.mean(np.sum((rv-rv.mean(0,keepdims=True))*(uv-uv.mean(0,keepdims=True)),axis=-1)))
   lag_alignment={}
   for lag in range(-3,4):
    if lag<0: aa,bb=rr[-lag:],du[:len(du)+lag]
    elif lag>0: aa,bb=rr[:-lag],du[lag:]
    else: aa,bb=rr,du
    lag_alignment[str(lag)]=float(-np.sum(aa*bb)/(np.sqrt(np.sum(aa*aa)*np.sum(bb*bb))+1e-15)) if len(aa) else None
   # low/high frequency decomposition with reflected-endpoint moving averages.
   rl=moving_average(rr); ul=moving_average(du); rh=rr-rl; uh=du-ul
   dur=(b-a)/20
   eps.append({'side':side,'landmark':lm,'start':a,'end':b,'duration_s':dur,'n_transitions':len(rr),
    'root_energy':float(er.mean()),'relative_energy':float(eu.mean()),'cross_moment_twice':float(cross.mean()),'centered_cross_covariance_twice':centered_cross,'world_foot_energy':float(ep.mean()),'energy_identity_abs_error':float(abs((er+eu+cross-ep).mean())),
    'root_rel_direction_cosine':float(np.mean(np.sum(rr*du,axis=-1))/(np.sqrt(er.mean()*eu.mean())+1e-15)),
    'root_relative_magnitude_ratio':float(np.sqrt(er.mean()/(eu.mean()+1e-15))),
    'root_vs_negative_relative_velocity_alignment_by_lag':lag_alignment,
    'cancellation_efficiency':float(1-ep.mean()/(er.mean()+eu.mean()+1e-15)),
    'heading_energy':float(np.sum(u_heading*u_heading,axis=-1).mean()),'limb_energy':float(np.sum(u_limb*u_limb,axis=-1).mean()),
    'heading_limb_cross_twice':float((2*np.sum(u_heading*u_limb,axis=-1)).mean()),
    'lf_root_energy':float(np.sum(rl*rl,axis=-1).mean()),'lf_relative_energy':float(np.sum(ul*ul,axis=-1).mean()),'lf_cross_twice':float((2*np.sum(rl*ul,axis=-1)).mean()),'lf_world_energy':float(np.sum((rl+ul)**2,axis=-1).mean()),
    'hf_root_energy':float(np.sum(rh*rh,axis=-1).mean()),'hf_relative_energy':float(np.sum(uh*uh,axis=-1).mean()),'hf_cross_twice':float((2*np.sum(rh*uh,axis=-1)).mean()),'hf_world_energy':float(np.sum((rh+uh)**2,axis=-1).mean()),
    'heading_limb_reconstruction_error':float(np.max(np.abs(du-recon+rr)))})
 return eps

def main():
 OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
 sys.path.insert(0,str(ROOT)); sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
 from models.endpoint_reconstruction import infer_coherent_b6_supervision
 from utils.motion_process import recover_from_ric
 from original_raw_B6_source.inference import load_model as load_b6_model
 b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval(); b6.requires_grad_(False); ui=ui_module(); cfg=ui.Config(name='coord_decomposition',arm='unrestricted')
 z=np.load(REF,allow_pickle=False); ids=z['motion_ids'].tolist(); allidx=[ids.index(k) for k in IDS]; lens=z['lengths'][allidx].astype(int); evm=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'); evs=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy'); recorded=z['normalized_motions'][allidx]*evs+evm
 context=np.load(EXP/'diagnostics/mar_free_physical_supervision/context_probe_motions.npz',allow_pickle=False)
 prev=json.load(open(EXP/'diagnostics/mar_free_physical_supervision/context_probe_results.json')); p_rows={r['motion_id']:r for r in prev['per_motion_physics'] if r['condition']=='C0_recorded_latent_AE_reconstruction'}
 item_manifest=json.load(open(EXP/'diagnostics/representation_diagnostic/subset_64_manifest.json')); itemidx={r['motion_id']:int(r['panel_index']) for r in item_manifest}; context_idx={r['motion_id']:i for i,r in enumerate(item_manifest[:32])}
 rows=[]; summary={}
 conds=['Recorded','C0_recorded_latent_AE_reconstruction','C1_partial_clean_context_t0','C2_all_masked_t0','C3_all_masked_t24','C5_native_MAR1_CFG1','C6_native_MAR18_CFG1']
 for i,mid in enumerate(IDS):
  L=int(lens[i])
  # motion_process API is torch based in this checkout.
  from models.endpoint_reconstruction import recover_from_ric_torch
  refj=recover_from_ric_torch(torch.as_tensor(recorded[i,:L].astype(np.float32))[None])[0].numpy()
  ref_sup=infer_coherent_b6_supervision(b6,ui,refj,cfg,seed=77301+i)
  for name in conds:
   f=recorded[i] if name=='Recorded' else context[name][context_idx[mid]]
   LL=L
   if name in ('C5_native_MAR1_CFG1','C6_native_MAR18_CFG1'):
    gj=recover_from_ric_torch(torch.as_tensor(f[:LL].astype(np.float32))[None])[0].numpy()
    sup=infer_coherent_b6_supervision(b6,ui,gj,cfg,seed=88001+itemidx[mid]+(1 if name.startswith('C5') else 2))
   else: sup=ref_sup
   geo=sup['geom'].float()
   ee=decompose(f,LL,sup,geo)
   for e in ee:e.update({'motion_id':mid,'condition':name,'category':next(r['category'] for r in item_manifest if r['motion_id']==mid),'contact_source':'reference_fixed' if name not in ('C5_native_MAR1_CFG1','C6_native_MAR18_CFG1') else 'generated_motion_own_B6'})
   rows.extend(ee)
 for name in conds:
  rr=[r for r in rows if r['condition']==name]; summary[name]={}
  for dur,fn in [('short',lambda e:e['duration_s']<.5),('medium',lambda e:.5<=e['duration_s']<1.5),('long',lambda e:e['duration_s']>=1.5),('all',lambda e:True)]:
   ee=[r for r in rr if fn(r)]; summary[name][dur]={'n_episodes':len(ee)}
   for k in ['root_energy','relative_energy','cross_moment_twice','centered_cross_covariance_twice','world_foot_energy','cancellation_efficiency','root_rel_direction_cosine','root_relative_magnitude_ratio','heading_energy','limb_energy','heading_limb_cross_twice','lf_root_energy','lf_relative_energy','lf_cross_twice','lf_world_energy','hf_root_energy','hf_relative_energy','hf_cross_twice','hf_world_energy']:
    vals=np.asarray([e[k] for e in ee],float); summary[name][dur][k+'_mean']=float(np.mean(vals)) if len(vals) else None
   summary[name][dur]['lag_alignment_mean']={str(lag):(float(np.mean(vv)) if (vv:=[e['root_vs_negative_relative_velocity_alignment_by_lag'][str(lag)] for e in ee if e['root_vs_negative_relative_velocity_alignment_by_lag'][str(lag)] is not None and np.isfinite(e['root_vs_negative_relative_velocity_alignment_by_lag'][str(lag)])]) else None) for lag in range(-3,4)}
 # paired motion changes across matched denoising conditions
 paired={}
 for other in conds[2:5]+conds[5:]:
  paired[other+'_minus_C0']={}
  for k in ['root_energy','relative_energy','cross_moment_twice','world_foot_energy','cancellation_efficiency']:
   deltas={}
   for mid in IDS:
    a=[e[k] for e in rows if e['motion_id']==mid and e['condition']=='C0_recorded_latent_AE_reconstruction']; b=[e[k] for e in rows if e['motion_id']==mid and e['condition']==other]
    if a and b:deltas[mid]=float(np.mean(b)-np.mean(a))
   paired[other+'_minus_C0'][k]={'motion_paired_mean_delta':float(np.mean(list(deltas.values()))) if deltas else None,'per_motion_delta':deltas}
 out={'fps':20,'motion_ids':IDS,'conditions':conds,'n_episode_rows':len(rows),'fixed_contact_episode_rule':'For Recorded and C0-C3, one clean-reference B6 geometry/state path is reused. For unrelated free C5/C6 generations, B6 paths are inferred from each generated motion itself; no reference framewise contact masks are transferred.','coordinate_convention':'World horizontal foot support point p=r+u; root includes integrated x/z translation; u is yaw-aligned local B6 support point. Δu is split into heading change plus limb/support-point change.','summary':summary,'paired_motion_deltas':paired,'per_episode':rows}
 out=sanitize(out); (OUT/'root_foot_coordination.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 keys=['root_energy','relative_energy','cross_moment_twice','world_foot_energy']; fig,ax=plt.subplots(figsize=(12,5),constrained_layout=True); x=np.arange(len(conds)); width=.19
 for j,k in enumerate(keys): ax.bar(x+(j-1.5)*width,[summary[c]['all'][k+'_mean'] for c in conds],width,label=k)
 ax.set_xticks(x); ax.set_xticklabels(['Recorded','AE','partial t0','all-mask t0','all-mask t24','MAR1','MAR18'],rotation=15);ax.set_ylabel('mean squared horizontal displacement / transition (m²)');ax.set_title('Root–foot displacement energy and cross-moment; matched denoising masks');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.25);fig.savefig(OUT/'root_foot_coordination.png',dpi=180);plt.close(fig)
 print(json.dumps({k:v['all'] for k,v in summary.items()},indent=2),flush=True)

if __name__=='__main__':main()
