#!/usr/bin/env python3
"""No-update context/noise probe for endpoint-supervised direct-x0 MARDM."""
import json, sys, time, importlib.util
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]; EXP=ROOT/'experiments'/'from_scratch'
OUT=EXP/'diagnostics'/'mar_free_physical_supervision'
sys.path.insert(0,str(ROOT))
sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from models.MARDM import MARDM_models
from models.AE import AE_models

CKPT=Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
DATA=Path('/disk4/jaehoon/HumanML3D'); DEVICE=torch.device('cuda:2')

def main():
 OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); torch.cuda.set_device(DEVICE)
 items=json.loads((EXP/'diagnostics'/'representation_diagnostic'/'subset_64_manifest.json').read_text())[:32]
 rz=np.load(REF,allow_pickle=False); idx=np.asarray([int(r['panel_index']) for r in items]); lengths=rz['lengths'][idx].astype(int); caps=[r['caption'] for r in items]
 evm=np.load(ROOT/'utils'/'eval_mean_std'/'t2m'/'eval_mean.npy'); evs=np.load(ROOT/'utils'/'eval_mean_std'/'t2m'/'eval_std.npy')
 tm=torch.as_tensor(np.load(DATA/'Mean.npy'),device=DEVICE,dtype=torch.float32); ts=torch.as_tensor(np.load(DATA/'Std.npy'),device=DEVICE,dtype=torch.float32)
 refphys=torch.as_tensor(rz['normalized_motions'][idx].astype(np.float32)*evs+evm,device=DEVICE)
 ae=AE_models['AE_Model'](input_width=67).to(DEVICE); ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']); ae.eval(); ae.requires_grad_(False)
 ck=torch.load(CKPT,map_location='cpu',weights_only=False)
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(DEVICE); model.load_state_dict(ck['ema_mardm'],strict=False); model.eval(); model.requires_grad_(False)
 with torch.no_grad():
  xtrain=(refphys-tm)/ts; zref=ae.encode(xtrain).permute(0,2,1).contiguous()
  cond=model.encode_text(caps)
 B,L,D=zref.shape; lens_tok=torch.as_tensor(lengths//4,device=DEVICE,dtype=torch.long)
 pad=torch.arange(L,device=DEVICE)[None,:]>=lens_tok[:,None]
 gen=torch.Generator(device=DEVICE).manual_seed(441029)
 # Matched subset mask/noise. C1 matches endpoint training's partial clean context; C2/C3 use the native all-mask context.
 mask=torch.zeros((B,L),device=DEVICE,dtype=torch.bool)
 for i,n in enumerate(lens_tok.tolist()):
  order=torch.randperm(n,generator=gen,device=DEVICE); mask[i,order[:max(1,n//2)]]=True
 noise=torch.randn(zref.shape,generator=gen,device=DEVICE,dtype=zref.dtype)
 outputs={}; diagnostics={}
 with torch.no_grad():
  outputs['C0_recorded_latent_AE_reconstruction']=ae.decode(zref.permute(0,2,1))*ts+tm
  # Training-like partial context: the selected mask follows MAR masking, then masked tokens are a 10% random / 88% mask-token mixture.
  inp=zref.clone()
  for i in range(B):
   m=torch.where(mask[i])[0]; order=m[torch.randperm(len(m),generator=gen,device=DEVICE)]
   nrand=int(round(.10*len(m))); nmask=int(round(.88*max(len(m)-nrand,0)))
   if nrand: inp[i,order[:nrand]]=torch.randn((nrand,D),device=DEVICE,generator=gen,dtype=inp.dtype)
   if nmask: inp[i,order[nrand:nrand+nmask]]=model.mask_latent[0,0]
  # Context tokens visible to Transformer are clean everywhere outside the selected MAR mask.
  zc=model.forward(inp,cond, pad, force_mask=False)
  for name,t,all_mask in [('C1_partial_clean_context_t0',0,False),('C2_all_masked_t0',0,True),('C3_all_masked_t24',24,True)]:
   active=torch.ones_like(mask) & ~pad if all_mask else mask
   if all_mask: zc2=model.forward(model.mask_latent.repeat(B,L,1),cond,pad,force_mask=False)
   else: zc2=zc
   tt=torch.full((B*L,),t,device=DEVICE,dtype=torch.long)
   xt=model.DiffMLPs.train_diffusion.q_sample(zref.reshape(B*L,D),tt,noise=noise.reshape(B*L,D)).reshape(B,L,D)
   pred=model.DiffMLPs.net(xt.reshape(B*L,D),tt,c=zc2.reshape(B*L,-1)).reshape(B,L,D)
   # Same endpoint reconstruction rule: use predicted x0 only on selected positions and exact clean context elsewhere.
   hybrid=torch.where(active[...,None],pred,zref)
   hybrid=torch.where((~pad)[...,None],hybrid,torch.zeros_like(hybrid))
   outputs[name]=ae.decode(hybrid.permute(0,2,1))*ts+tm
   err=(pred-zref).square().mean(-1)
   diagnostics[name]={'timestep':t,'mask_fraction_valid':float(active.sum().item()/max((~pad).sum().item(),1)),
    'masked_latent_mse':float((err*active).sum().item()/max(active.sum().item(),1)),
    'unmasked_clean_context_fraction':float(((~active)&(~pad)).sum().item()/max((~pad).sum().item(),1)),
    'independent_noise_per_token':True}
 # Decode saved native generation endpoints for identical IDs; no new generation.
 gens=EXP/'diagnostics'/'mar_cfg_ablation'/'generations'
 for name,fn in [('C5_native_MAR1_CFG1','M3_final.npz'),('C6_native_MAR18_CFG1','M2_final.npz')]:
  zz=np.load(gens/fn,allow_pickle=False); lookup={int(v):i for i,v in enumerate(zz['panel_indices'])}; take=[lookup[i] for i in idx]
  outputs[name]=torch.as_tensor(zz['physical_motions'][take],device=DEVICE)
 # Score physical outcomes with each motion's own B6 inference (never transfer reference masks to free generations).
 from experiments.from_scratch.scripts.run_mar_cfg_ablation import per_motion_physics
 from original_raw_B6_source.inference import load_model as load_b6_model
 # Use same evaluator machinery as prior MAR audit; only CPU B6 needs no active training GPU allocation.
 ui_spec=importlib.util.spec_from_file_location('ui_mar_free_context','/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
 ui=importlib.util.module_from_spec(ui_spec); sys.modules[ui_spec.name]=ui; ui_spec.loader.exec_module(ui)
 b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval(); b6.requires_grad_(False); cfg=ui.Config(name='mar_free_context',arm='unrestricted')
 rows=[]
 for name,mot in outputs.items():
  arr=mot.detach().cpu().numpy() if torch.is_tensor(mot) else mot
  scored=per_motion_physics(arr,[dict(r,frames=int(lengths[i])) for i,r in enumerate(items)],b6,ui,cfg)
  for r in scored: r['condition']=name
  rows.extend(scored); print('scored',name,flush=True)
 summary={}
 metrics=['phase8d.contact_motion_speed_cm_s','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm','root_speed_mps','joint_acceleration_mps2','all_grounded_horizontal_speed_mps','b6.grounded_probability_mean','b6.sticking_probability_mean','b6.sliding_probability_mean','near_plane_penetration_gt5mm_fraction']
 for name in outputs:
  rr=[r for r in rows if r['condition']==name]; summary[name]={}
  for k in metrics:
   vals=[]
   for r in rr:
    x=r
    for q in k.split('.'): x=x[q]
    vals.append(float(x))
   summary[name][k]={'mean':float(np.mean(vals)),'std':float(np.std(vals,ddof=1))}
 # paired differences against C0 and reference-valid decoded motion errors.
 paired={}
 def nested(row,key):
  x=row
  for q in key.split('.'): x=x[q]
  return float(x)
 for left,right in [('C1_partial_clean_context_t0','C2_all_masked_t0'),('C2_all_masked_t0','C3_all_masked_t24'),('C0_recorded_latent_AE_reconstruction','C5_native_MAR1_CFG1'),('C0_recorded_latent_AE_reconstruction','C6_native_MAR18_CFG1'),('C6_native_MAR18_CFG1','C5_native_MAR1_CFG1')]:
  aa=[r for r in rows if r['condition']==left]; bb=[r for r in rows if r['condition']==right]; paired[f'{right}_minus_{left}']={}
  for k in metrics:
   ds=[]; clusters=[]
   for a,b in zip(aa,bb): ds.append(nested(b,k)-nested(a,k)); clusters.append(a['motion_id'].split('_')[-1].lstrip('M'))
   groups=sorted(set(clusters)); by={c:[v for c2,v in zip(clusters,ds) if c2==c] for c in groups}; rng=np.random.default_rng(991+len(left)+len(right)+len(k)); boot=[]
   for _ in range(4000):
    cc=rng.choice(groups,len(groups),replace=True); boot.append(np.mean([v for c in cc for v in by[c]]))
   paired[f'{right}_minus_{left}'][k]={'mean_delta':float(np.mean(ds)),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),'n_motions':len(ds),'n_source_clusters':len(groups)}
 # machine-readable output arrays and result
 np.savez_compressed(OUT/'context_probe_motions.npz',**{k:v.detach().cpu().numpy().astype(np.float32) for k,v in outputs.items()})
 report={'checkpoint_total_it':int(ck['total_it']),'weights':'EMA','device':torch.cuda.get_device_name(DEVICE),'n_motions':B,
  'conditions':diagnostics,'physical_summary':summary,'paired_delta_vs_C0':paired,
  'implementation_notes':{'C1':'50% selected MAR mask; within it 10% random latent, 79.2% mask token, 10.8% still-clean reference token; unselected context tokens remain clean.','C2':'all valid temporal tokens replaced by mask latent at Transformer input; direct-x0 evaluated at t=0 with independent q-sample noise per token.','C3':'same as C2 at training diffusion t=24; all parameters frozen.','physical_loss_rule':'C1 hybrid decode uses predicted x0 at selected positions and clean ground-truth latent at visible positions, exactly matching endpoint objective construction.'},
  'per_motion_physics':rows}
 (OUT/'context_probe_results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
 order=list(outputs.keys()); labs=['AE recon','partial context t0','all mask t0','all mask t24','MAR1 final','MAR18 final']
 for key,label in [('phase8d.contact_motion_speed_cm_s','contact speed'),('contact_low_frequency_drift_cm_s','low-freq drift'),('contact_high_frequency_jitter_cm','jitter')]:
  ax.plot(labs,[summary[n][key]['mean'] for n in order],marker='o',label=label)
 ax.set_ylabel('cm or cm/s'); ax.set_title('Frozen model: context/noise probes and native CFG=1 outputs'); ax.grid(alpha=.25); ax.legend(); fig.savefig(OUT/'context_probe_physics.png',dpi=180); plt.close(fig)
 print(json.dumps({'device':report['device'],'n':B,'summary':summary},indent=2),flush=True)

if __name__=='__main__': main()
