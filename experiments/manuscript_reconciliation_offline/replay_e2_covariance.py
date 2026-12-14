#!/usr/bin/env python3
"""Decode saved conditional DDPM completion latents and evaluate fixed-path risk."""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
PG=Path('/home/sogang/jaehoon/MARDM/physical_gradient_workspace')
sys.path.insert(0,str(PG)); sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.endpoint_reconstruction import recover_from_ric_torch,support_point_positions_torch,infer_coherent_b6_supervision
from physmard_reconciliation_kernels import covariance_risk

LAT=PG/'experiments/from_scratch/diagnostics/physical_gradient_coordination/denoising_completion_samples.npz'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
AE=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
B6=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
OUT=Path(__file__).resolve().parent/'results'; OUT.mkdir(parents=True,exist_ok=True)
FPS=20

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def load_ui():
 p='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
 historical_root='/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f'
 if historical_root not in sys.path: sys.path.insert(0,historical_root)
 sp=importlib.util.spec_from_file_location('ui_e2_replay',p); m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m);return m

def decode(ae,z,tm,ts,device):
 with torch.no_grad():
  zz=torch.as_tensor(z,device=device,dtype=torch.float32)
  feat=ae.decode(zz.permute(0,2,1))*ts+tm
 return feat

def motion_velocities(features,length,geom,episodes,device):
 with torch.no_grad():
  f=features[:,:length]
  joints=recover_from_ric_torch(f)
  root=joints[0,:,0][:,[0,2]]
  # Support point positions are [side, frame, landmark, xyz].
  vals=[]; masks=[]
  for side,ai,ti,key in ((0,7,10,'episodes_left'),(1,8,11,'episodes_right')):
   pts=support_point_positions_torch(joints[:,:,ai],joints[:,:,ti],geom[side:side+1]).squeeze(0)
   for lm,a,b in episodes[key]:
    if b-a<2: continue
    # Include only transitions wholly inside a fixed coherent sticking episode.
    m=np.zeros(length-1,np.float64);m[a:b-1]=1.
    if not m.any(): continue
    world=pts[a:b,lm][:,[0,2]]
    rel=world-root[a:b]
    vr=torch.diff(root[a:b],dim=0).cpu().numpy()*FPS
    vu=torch.diff(rel,dim=0).cpu().numpy()*FPS
    vw=torch.diff(world,dim=0).cpu().numpy()*FPS
    vals.append((a,b,vr,vu,vw,m))
  if not vals: raise ValueError('empty fixed B6 support-transition mask')
  return vals

def pack_vel(vals,length):
 root=np.zeros((length-1,2),np.float32); rel=root.copy(); world=root.copy(); mask=np.zeros(length-1,np.float32)
 for a,b,r,u,v,m in vals:
  root[a:b-1]=r; rel[a:b-1]=u; world[a:b-1]=v; mask[a:b-1]=m[a:b-1]
 return root,rel,world,mask

def main(device='cuda:0'):
 dev=torch.device(device)
 if dev.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; refusing silent CPU fallback')
 torch.set_num_threads(4)
 data=np.load(LAT,allow_pickle=False); ref=np.load(REF,allow_pickle=False)
 ckpt=torch.load(AE,map_location='cpu',weights_only=False)
 ae=AE_models['AE_Model'](input_width=67).to(dev); ae.load_state_dict(ckpt['ae'],strict=True);ae.eval().requires_grad_(False)
 tm=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy'),device=dev,dtype=torch.float32)
 ts=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy'),device=dev,dtype=torch.float32)
 ui=load_ui()
 sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
 from original_raw_B6_source.inference import load_model as load_b6_model
 b6=load_b6_model('cpu',checkpoint=str(B6)).eval().requires_grad_(False)
 ids=['001637','M009433']; ts_list=[24,40]; ids_ref=ref['motion_ids'].tolist();
 # Arrays are padded to the maximum transition count; masks define valid fixed-path edges.
 maxedge=195; nr=4; ns=8
 roots=np.zeros((nr,ns,maxedge,2),np.float32); rels=roots.copy(); worlds=roots.copy()
 points=np.zeros((nr,maxedge,2),np.float32); refs=np.zeros_like(points); masks=np.zeros((nr,maxedge),np.float32)
 meanlat=np.zeros_like(points); meandec=np.zeros_like(points)
 rows=[]; case_ids=[]; case_t=[]; lengths=[]; component_perms=[]; sham_perms=[]
 rowi=0
 for i,mid in enumerate(ids):
  j=ids_ref.index(mid); length=int(ref['lengths'][j]); raw=ref['normalized_motions'][j:j+1]*np.load(PG/'utils/eval_mean_std/t2m/eval_std.npy')[None,None]+np.load(PG/'utils/eval_mean_std/t2m/eval_mean.npy')[None,None]
  valid_joints=recover_from_ric_torch(torch.as_tensor(raw,device=dev,dtype=torch.float32))[0,:length].detach().cpu().numpy()
  sup=infer_coherent_b6_supervision(b6,ui,valid_joints,ui.Config(name='estimator_uncertainty',arm='unrestricted'),seed=66400+i)
  geom=sup['geom'].to(dev).float()
  ref_feat=torch.as_tensor(raw,device=dev,dtype=torch.float32)
  rv=pack_vel(motion_velocities(ref_feat,length,geom,sup,dev),length); refv=rv[2]
  for t in ts_list:
   key=f'{mid}_t{t}'; zsample=data[key+'_ddpm_x0_samples'].astype(np.float32)
   point_lat=data[key+'_point_x0'].astype(np.float32); zmean=zsample.mean(0,keepdims=True)
   decoded=decode(ae,torch.as_tensor(zsample,device=dev),tm,ts,dev)
   point=decode(ae,torch.as_tensor(point_lat[None],device=dev),tm,ts,dev)
   ml=decode(ae,torch.as_tensor(zmean,device=dev),tm,ts,dev)
   decmean=decoded.mean(0,keepdim=True)
   vlist=[pack_vel(motion_velocities(decoded[s:s+1],length,geom,sup,dev),length) for s in range(ns)]
   rstack=np.stack([v[0] for v in vlist]); ustack=np.stack([v[1] for v in vlist]); wstack=np.stack([v[2] for v in vlist]); mask=vlist[0][3]
   pv=pack_vel(motion_velocities(point,length,geom,sup,dev),length); mlv=pack_vel(motion_velocities(ml,length,geom,sup,dev),length); dmv=pack_vel(motion_velocities(decmean,length,geom,sup,dev),length)
   e=length-1; roots[rowi,:,:e]=rstack;rels[rowi,:,:e]=ustack;worlds[rowi,:,:e]=wstack;points[rowi,:e]=pv[2];refs[rowi,:e]=refv;masks[rowi,:e]=mask;meanlat[rowi,:e]=mlv[2];meandec[rowi,:e]=dmv[2]
   risk=covariance_risk(rstack,ustack,mask,point=pv[2],world=wstack)
   # Coherent whole-sequence relative sample permutation: marginals preserved, geometry is not physically valid.
   rng=np.random.default_rng(70000+rowi); perm=rng.permutation(ns); permrisk=covariance_risk(rstack,ustack[perm],mask,point=pv[2])
   # Whole-sample sham reordering leaves risk exactly invariant.
   shamperm=rng.permutation(ns); shamrisk=covariance_risk(rstack[shamperm],ustack[shamperm],mask,point=pv[2])
   component_perms.append(perm); sham_perms.append(shamperm)
   def risk_one(v): return float(np.sum(mask*np.sum(v*v,axis=-1))/mask.sum())
   rows.append({'motion_id':mid,'timestep':t,'length_frames':length,'valid_sticking_transitions':int(mask.sum()),
       **risk,'relative_component_permuted_risk':permrisk['mean_sample_risk'],'whole_sample_sham_risk':shamrisk['mean_sample_risk'],
       'decoded_mean_latent_world_velocity_risk':risk_one(mlv[2]),'decoded_mean_features_world_velocity_risk':risk_one(dmv[2]),
       'point_world_velocity_risk':risk_one(pv[2]),'reference_world_velocity_risk':risk_one(refv[2]),
       'latent_sample_storage_dtype':'float16 source; cast float32 for decode','geometry_seed':66400+i})
   case_ids.append(mid);case_t.append(t);lengths.append(length);rowi+=1
   print(json.dumps({'id':mid,'t':t,'ntrans':int(mask.sum()),'risk':risk['mean_sample_risk'],'mean':risk['risk_of_mean_world_velocity'],'var':risk['residual_variance'],'cross':risk['twice_cross_covariance']}),flush=True)
 np.savez_compressed(OUT/'E2_velocities.npz',root=roots,relative=rels,world=worlds,point=points,reference=refs,
    mean_latent_decoded=meanlat,mean_decoded_features=meandec,transition_mask=masks,motion_ids=np.asarray(case_ids),timesteps=np.asarray(case_t),lengths=np.asarray(lengths),
    relative_component_sample_permutation=np.asarray(component_perms,dtype=np.int64),whole_sample_sham_permutation=np.asarray(sham_perms,dtype=np.int64))
 (OUT/'E2_per_case.csv').write_text('')
 import csv
 with (OUT/'E2_per_case.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
 manifest={'status':'complete_saved_completion_replay','device':torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'CPU',
  'source_npz':str(LAT),'source_npz_sha256':sha(LAT),'AE_checkpoint':str(AE),'AE_checkpoint_sha256':sha(AE),
  'B6_checkpoint':str(B6),'B6_checkpoint_sha256':sha(B6),'fixed_path_seed_base':66400,
  'direct_z0_Arm_C_checkpoint':'/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar','direct_z0_Arm_C_checkpoint_sha256':'f7588cb6ebe1879820527fd429b23c68e4f2435d52d421cd63435f5755eba706',
  'motion_ids':ids,'timesteps':ts_list,'samples_per_state':8,'fps':FPS,'transition_mask':'B6 coherent contact episodes from exact prior inference seed; same geometry/path for all completions',
  'units':'world horizontal velocity m/s; risk m^2/s^2; valid transitions only','latent_storage':'original DDPM completions stored float16, cast to float32 for decoder',
  'historical_transition_count_comparison':{'historical_summary_counts':[300,300,99,99],'reconstructed_counts':[int(r['valid_sticking_transitions']) for r in rows],'exact_mask_reproduction':False,'note':'Original per-episode B6 path and geometry were not serialized with the historical latent archive. Deterministic re-inference with the recorded seed yielded different transition counts; do not pool this replay with the historical summary.'},
  'test_set_accessed':False,'optimizer_steps':0,'rows':rows}
 (OUT/'E2_replay_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');main(p.parse_args().device)
