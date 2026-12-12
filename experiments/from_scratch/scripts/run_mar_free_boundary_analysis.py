#!/usr/bin/env python3
"""Matched motion-level latent-boundary diagnostic on saved CFG=1 outputs."""
import gzip, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/'experiments'/'from_scratch'
OUT=EXP/'diagnostics'/'mar_free_physical_supervision'
sys.path.insert(0,str(ROOT))
sys.path.extend([
 '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f',
 '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from original_raw_B6_source.inference import load_model as load_b6_model
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric
from experiments.from_scratch.scripts.run_contact_regime_diagnostic import series_stats
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import smooth_linear_extrap
from models.endpoint_reconstruction import support_point_positions_torch

BASE=EXP/'diagnostics'/'mar_cfg_ablation'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
MEAN=Path('/disk4/jaehoon/HumanML3D/Mean.npy'); STD=Path('/disk4/jaehoon/HumanML3D/Std.npy')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
FPS=20.; DEVICE='cuda:2'
PAD_STICK={1,3}; TOE_STICK={5}

def import_ui():
 p=Path('/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
 spec=importlib.util.spec_from_file_location('ui_mar_free_boundary',p); m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m); return m

def runs(x):
 d=np.diff(np.r_[False,np.asarray(x,bool),False].astype(np.int8)); return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))

def motion_sources():
 panel=json.loads((EXP/'diagnostics'/'representation_diagnostic'/'subset_64_manifest.json').read_text())
 items=sorted(panel,key=lambda r:int(r['panel_index'])); ids=[int(r['panel_index']) for r in items]
 rz=np.load(REF,allow_pickle=False); lengths=rz['lengths'][ids].astype(int)
 evm=np.load(ROOT/'utils'/'eval_mean_std'/'t2m'/'eval_mean.npy'); evs=np.load(ROOT/'utils'/'eval_mean_std'/'t2m'/'eval_std.npy')
 tm=np.load(MEAN); ts=np.load(STD)
 rec=rz['normalized_motions'][ids].astype(np.float32)*evs+evm
 gen=BASE/'generations'
 def phys(path):
  z=np.load(path,allow_pickle=False); lut={int(v):i for i,v in enumerate(z['panel_indices'])}; ix=[lut[i] for i in ids]; return z['physical_motions'][ix].astype(np.float32)
 out={'Recorded':rec}
 # AE reconstruction in the same physical convention as all saved outputs.
 from models.AE import AE_models
 ae=AE_models['AE_Model'](input_width=67); ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']); ae.eval().to(DEVICE)
 with torch.no_grad():
  x=torch.as_tensor((rec-tm)/ts,device=DEVICE); z=ae.encode(x); out['AE']= (ae.decode(z).cpu().numpy()*ts+tm).astype(np.float32)
 out['PhysMARD_C_MAR1_CFG1']=phys(gen/'M3_final.npz')
 out['PhysMARD_C_MAR18_CFG1']=phys(gen/'M2_final.npz')
 out['PhysMARD_B_MAR18_CFG1']=phys(BASE/'extension'/'generations'/'B_MAR18_CFG1.npz')
 # The preceding CFG audit saved the official pretrained model at CFG=1 in 64-item chunks.
 ext=Path('/disk4/jaehoon/MARDM/analysis/cfg_projected_guidance/worktree/experiments/from_scratch/diagnostics/cfg_projected_guidance/phase1_256/generations')
 chunk_rows={}
 for ci in range(4):
  q=ext/f'Original_pretrained_cfg1_seed712046_chunk{ci}.npz'
  if q.exists():
   zz=np.load(q,allow_pickle=False)
   for j,panel_i in enumerate(zz['panel_indices']): chunk_rows[int(panel_i)]=zz['physical_motions'][j].astype(np.float32)
 if all(i in chunk_rows for i in ids): out['Baseline_MARDM_CFG1']=np.stack([chunk_rows[i] for i in ids])
 return items,lengths,out

def analyze_one(phys, item, length, b6, ui, cfg, seed):
 L=int(length); joints=recover_from_ric(phys[:L]); pot=ui.foot_potentials(b6,joints,samples=8,seed=seed)
 post=ui.infer(pot,cfg); p=np.asarray(post['state'],np.float64) # side, frame, state
 points=np.asarray(pot['mean_points'],np.float64).transpose(1,0,2,3) # frame,side,region,xyz
 # posterior-selected PAD / toe-tip location, with all grounded mass retained
 pad=p[...,1:5].sum(-1); toe=p[...,5:7].sum(-1); ground=pad+toe; stick=p[..., [1,3,5]].sum(-1)
 xyz=(pad.T[...,None]*points[:, :, 1, :]+toe.T[...,None]*points[:, :, 2, :])/np.maximum(ground.T[...,None],1e-12)
 root=joints[:,0,:][:,None,:]
 local=xyz-root
 dv=np.zeros_like(xyz); dr=np.zeros_like(xyz); dl=np.zeros_like(xyz)
 dv[1:]=(xyz[1:]-xyz[:-1])*FPS; dr[1:]=(root[1:]-root[:-1])*FPS; dl[1:]=(local[1:]-local[:-1])*FPS
 # Boundary distance is indexed by decoded-frame transitions; token stride is four.
 tr=np.arange(1,L); aligned=np.minimum(tr%4,4-tr%4)
 speed=np.linalg.norm(dv[1:,...,[0,2]],axis=-1); rootv=np.linalg.norm(dr[1:,...,[0,2]],axis=-1); localv=np.linalg.norm(dl[1:,...,[0,2]],axis=-1)
 slowv=np.zeros_like(rootv); jitter=np.zeros((L,2),dtype=np.float64)
 wt=ground.T[1:]; sw=stick.T[1:]
 # Contact episodes use posterior MAP state and active PAD/toe region, mirroring Phase 8D.
 st=p.argmax(-1); stick_map=np.isin(st,np.array([1,3,5]));
 episode_metrics=[]
 for side in range(2):
  for a,b in runs(stick_map[side]):
   if b-a<3: continue
   # boundary and shifted-boundary controls compare transitions within the same episode.
   t=np.arange(max(1,a+1),min(L,b)); w=stick[side,t]
   if not len(t): continue
   sv=speed[t-1,side]; rv=rootv[t-1,side]; lv=localv[t-1,side]
   qslow=smooth_linear_extrap(xyz[a:b,side][:,[0,2]],5 if b-a>=5 else (3 if b-a>=3 else 1))
   # Per-transition high-frequency residual relative to local episode smooth path.
   qfast=xyz[a:b,side][:,[0,2]]-qslow
   if b-a>1:
    slowv[a:b-1,side]=np.linalg.norm(np.diff(qslow,axis=0)*FPS,axis=-1)
   jitter[a:b,side]=np.linalg.norm(qfast,axis=-1)
   local_frame=np.arange(a,b)
   nearest=np.minimum(local_frame%4,4-local_frame%4)
   nearb=np.isin(local_frame%4,[0])
   # Keep episode-level metrics for motion/episode duration aggregation.
   root_net=root[b-1,0,[0,2]]-root[a,0,[0,2]]
   local_net=local[b-1,side,[0,2]]-local[a,side,[0,2]]
   episode_metrics.append({'duration_s':(b-a)/FPS,'stick_weight_mean':float(stick[side,a:b].mean()),
       'net_world_cm':float(np.linalg.norm(xyz[b-1,side,[0,2]]-xyz[a,side,[0,2]])*100),
       'root_net_cm':float(np.linalg.norm(root_net)*100),'root_relative_foot_net_cm':float(np.linalg.norm(local_net)*100),
       'root_relative_cancellation_fraction':float(1-np.linalg.norm(xyz[b-1,side,[0,2]]-xyz[a,side,[0,2]])/max(np.linalg.norm(root_net)+np.linalg.norm(local_net),1e-12)),
       'path_world_cm':float(np.linalg.norm(np.diff(xyz[a:b,side][:,[0,2]],axis=0),axis=-1).sum()*100),
       'jitter_rms_cm':float(np.sqrt(np.mean(np.sum(qfast**2,axis=-1)))*100),
       'n_boundary_frames':int(nearb.sum()),'mean_abs_root_rel_cancellation':float(np.mean(np.linalg.norm(dr[a:b,side][:,[0,2]]+dl[a:b,side][:,[0,2]],axis=-1)))})
 # Transition-level stats weighted by posterior sticking probability.
 bins={}
 for phase in range(4):
  d=np.minimum((tr-phase)%4,4-((tr-phase)%4))
  # aligned phase=0 and shifted controls phases 1..3
  key=f'phase{phase}'
  for k,mask in [('boundary',d==0),('near_1frame',d<=1),('interior_ge2',d>=2)]:
   ww=sw[mask]; ss=speed[mask]; rr=rootv[mask]; ll=localv[mask]
   bins[f'{key}_{k}']={'weighted_sticking_speed_mps':float(np.sum(ww*ss)/max(ww.sum(),1e-12)),
       'weighted_ground_speed_mps':float(np.sum(wt[mask]*ss)/max(wt[mask].sum(),1e-12)),
       'weighted_low_frequency_speed_mps':float(np.sum(ww*slowv[mask])/max(ww.sum(),1e-12)),
       'weighted_high_frequency_jitter_cm':float(np.sqrt(np.sum(ww*jitter[1:][mask]**2)/max(ww.sum(),1e-12))*100),
       'weighted_root_speed_mps':float(np.sum(ww*rr)/max(ww.sum(),1e-12)),
       'weighted_root_relative_speed_mps':float(np.sum(ww*ll)/max(ww.sum(),1e-12)),
       'root_relative_cancellation_fraction':float(np.sum(ww*(1-np.linalg.norm(dv[1:,...,[0,2]][mask],axis=-1)/np.maximum(rootv[mask]+localv[mask],1e-12)))/max(ww.sum(),1e-12)),
       'cancellation_residual_mps':float(np.average(np.linalg.norm((dv[1:,...,[0,2]]-dr[1:,...,[0,2]]-dl[1:,...,[0,2]])[mask],axis=-1),weights=np.maximum(ww,1e-12))) if mask.any() else None,
       'n_transitions':int(mask.sum()),'stick_mass':float(ww.sum())}
 # moving-average drift and jitter per 3-state MAP sticking episode; use episode stats above.
 return {'panel_index':int(item['panel_index']),'motion_id':item['motion_id'],'category':item.get('category','other'),
         'frame_count':L,'token_count':int(np.ceil(L/4)),'bins':bins,'sticking_episodes':episode_metrics,
         'grounded_probability':float(ground.mean()),'sticking_probability':float(stick.mean()),'sliding_probability':float((pad+toe-stick).mean()),
         'root_foot_decomposition_max_abs_residual_mps':float(np.max(np.abs(dv-dr-dl)))}

def main():
 OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
 items,lengths,sources=motion_sources(); ui=import_ui(); b6=load_b6_model(DEVICE,checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval(); b6.requires_grad_(False); cfg=ui.Config(name='mar_free_boundary',arm='unrestricted')
 result={'fps':20,'latent_stride_frames':4,'token_boundary_definition':'decoded frame-transition index divisible by 4, plus phase-shifted boundaries 1/2/3 as controls','sources':{},'panel_indices':[int(r['panel_index']) for r in items]}
 for name,arr in sources.items():
  rows=[]
  for i,item in enumerate(items): rows.append(analyze_one(arr[i],item,lengths[i],b6,ui,cfg,91003+int(item['panel_index'])))
  result['sources'][name]=rows
  print('done',name,flush=True)
 # paired source-cluster bootstrap on per-motion boundary-minus-interior contrasts
 metrics=['weighted_sticking_speed_mps','weighted_ground_speed_mps','weighted_low_frequency_speed_mps','weighted_high_frequency_jitter_cm','weighted_root_speed_mps','weighted_root_relative_speed_mps','root_relative_cancellation_fraction']
 summary={}
 for source,rows in result['sources'].items():
  summary[source]={}
  for phase in range(4):
   summary[source][f'phase{phase}']={}
   for metric in metrics:
    ds=[]
    for r in rows:
     a=r['bins'][f'phase{phase}_boundary'][metric]; b=r['bins'][f'phase{phase}_interior_ge2'][metric]
     if np.isfinite(a) and np.isfinite(b): ds.append((r['motion_id'].split('_')[-1].lstrip('M'),a-b))
    clusters=sorted({c for c,_ in ds}); vals={c:[v for cc,v in ds if cc==c] for c in clusters}; rng=np.random.default_rng(731+phase+len(source)+len(metric)); boot=[]
    if clusters:
     for _ in range(4000):
      cc=rng.choice(clusters,len(clusters),replace=True); boot.append(np.mean([v for c in cc for v in vals[c]]))
    summary[source][f'phase{phase}'][metric]={'n_motions':len(ds),'n_source_clusters':len(clusters),'boundary_minus_interior_mean':float(np.mean([v for _,v in ds])) if ds else None,'ci95':np.percentile(boot,[2.5,97.5]).tolist() if boot else None}
 result['paired_boundary_effects']=summary
 (OUT/'boundary_analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 # Compact plot for primary arms and references.
 names=[x for x in ['Recorded','AE','Baseline_MARDM_CFG1','PhysMARD_C_MAR1_CFG1','PhysMARD_B_MAR18_CFG1','PhysMARD_C_MAR18_CFG1'] if x in result['sources']]
 fig,axs=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
 for name in names:
  rows=result['sources'][name]; xs=np.arange(4); ys=[]
  for phase in range(4):
   vals=[r['bins'][f'phase{phase}_boundary']['weighted_sticking_speed_mps'] for r in rows]; ys.append(np.nanmean(vals))
  axs[0].plot(xs,ys,marker='o',label=name)
 # Boundary-distance curve for actual phase 0: bins use d=0 / <=1 / >=2
 for name in names:
  rows=result['sources'][name]; ys=[]
  for key in ['boundary','near_1frame','interior_ge2']:
   ys.append(np.mean([r['bins'][f'phase0_{key}']['weighted_sticking_speed_mps'] for r in rows]))
  axs[1].plot([0,1,2],ys,marker='o',label=name)
 axs[0].set_xticks(xs,['0','1','2','3']); axs[0].set_xlabel('Boundary phase control (frame offset modulo 4)'); axs[0].set_ylabel('B6 sticking posterior weighted speed (m/s)'); axs[0].set_title('Actual vs shifted token boundaries')
 axs[1].set_xticks([0,1,2],['boundary','within 1 frame','interior ≥2']); axs[1].set_title('Speed vs distance from true boundary')
 for ax in axs: ax.grid(alpha=.25); ax.legend(fontsize=7)
 fig.savefig(OUT/'latent_boundary_effects.png',dpi=180); plt.close(fig)
 print('saved',OUT/'boundary_analysis.json',flush=True)

if __name__=='__main__': main()
