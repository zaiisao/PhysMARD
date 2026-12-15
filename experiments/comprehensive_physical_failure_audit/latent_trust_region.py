#!/usr/bin/env python3
"""Output-space trust-region line search along an encoded fixed-intent teacher."""
import argparse,csv,json,sys,hashlib
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments/comprehensive_physical_failure_audit'))
from models.AE import AE_models
from utils.motion_process import recover_from_ric
from latent_support_projection import world_to_ric,get_joint_features,bone_lengths
from smooth_support_projection import smooth_field
DATA=Path('/disk4/jaehoon/HumanML3D');AE=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
def speed(j,states,g,n):
 p,ids=get_joint_features(j,states,g,n);vals=[]
 for s in range(2):
  stick,sup=ids[s];valid=stick[1:]&stick[:-1]&(sup[1:]==sup[:-1]);ss=sup[1:];ii=np.flatnonzero(valid)
  if len(ii):vals.extend(np.linalg.norm((p[s,ii+1,ss[ii]][:,[0,2]]-p[s,ii,ss[ii]][:,[0,2]])*20,axis=-1))
 return float(np.mean(vals)) if vals else np.nan
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--per-plan',type=int,default=2);ap.add_argument('--bone-tol',type=float,default=.01);ap.add_argument('--other-tol',type=float,default=.005);ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/oracle_support_ik/latent_trust_region');a=ap.parse_args()
 d=torch.device(a.device)
 if d.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 if d.type=='cuda':torch.cuda.set_device(d)
 torch.set_num_threads(2);z=np.load('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/generated/posterior_conditioned/P0_ema_step5000_generated.npz');mn=torch.tensor(np.load(DATA/'Mean.npy').astype('f'),device=d);sd=torch.tensor(np.load(DATA/'Std.npy').astype('f'),device=d)
 saved=torch.load(AE,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67).to(d);ae.load_state_dict(saved['ae'],strict=True);ae.eval().requires_grad_(False)
 rng=np.random.default_rng(20261217);chosen=[]
 for pl in sorted(set(z['plan'].tolist())):
  q=np.flatnonzero(z['plan']==pl);chosen.extend(rng.choice(q,min(a.per_plan,len(q)),replace=False).tolist())
 alphas=np.linspace(0,1,9);rows=[];best=[];arrays=[]
 for ix in chosen:
  n=int(z['lengths'][ix]);x=torch.tensor(z['generated_physical'][ix:ix+1],device=d,dtype=torch.float32);xn=(x-mn[None,None])/sd[None,None];xn[:,n:]=0
  with torch.no_grad():
   z0=ae.encode(xn);base_dec=ae.decode(z0).float()
   if base_dec.shape[-1]!=67 and base_dec.shape[1]==67:base_dec=base_dec.transpose(1,2)
   base_phys=base_dec*sd[None,None]+mn[None,None];base_full=recover_from_ric(base_phys,22)[0].cpu().numpy();base=base_full[:n].copy();basefull=base_full.copy()
  st=z['contact_states'][ix];g=z['geometry'][ix].reshape(2,6);teacher,_,_=smooth_field(basefull,st,g,n,20.);teacher_n=world_to_ric(torch.tensor(teacher,device=d,dtype=torch.float32),base_phys[0].detach());teacher_x=(teacher_n-mn[None,None])/sd[None,None];teacher_x[:,n:]=0
  with torch.no_grad():z1=ae.encode(teacher_x)
  if z0.shape!=z1.shape:raise RuntimeError(f'latent temporal mismatch {z0.shape} vs {z1.shape}')
  non=np.array([j for j in range(22) if j not in (4,5,7,8,10,11)]);basebones=bone_lengths(base)
  local=[]
  for alpha in alphas:
   with torch.no_grad():
    zz=z0+float(alpha)*(z1-z0);dec=ae.decode(zz).float()
    if dec.shape[-1]!=67 and dec.shape[1]==67:dec=dec.transpose(1,2)
    pred=recover_from_ric(dec*sd[None,None]+mn[None,None],22)[0,:n].cpu().numpy()
   root=float(np.sqrt(np.mean((pred[:,0]-base[:,0])**2)));other=float(np.sqrt(np.mean((pred[:,non]-base[:,non])**2)));bone=float(np.max(np.abs(bone_lengths(pred)-basebones)));sp=speed(pred,st,g,n);sp0=speed(base,st,g,n)
   feasible=root<=a.other_tol and other<=a.other_tol and bone<=a.bone_tol
   row={'archive_index':int(ix),'motion_id':str(z['motion_ids'][ix]),'seed':int(z['seed'][ix]),'plan':str(z['plan'][ix]),'alpha':float(alpha),'support_speed_before_mps':sp0,'support_speed_after_mps':sp,'support_speed_reduction_fraction':1-sp/(sp0+1e-12),'root_rmse_m':root,'noncontact_rmse_m':other,'max_bone_change_m':bone,'feasible':feasible}
   rows.append(row);local.append((row,pred))
  feasible=[q for q in local if q[0]['feasible'] and q[0]['support_speed_reduction_fraction']>0]
  if feasible:
   r,pred=max(feasible,key=lambda q:q[0]['alpha']);best.append(r);arrays.append((r,pred))
  else:
   r,pred=local[0];best.append(dict(r,feasible=False));arrays.append((r,pred))
 out=(ROOT/a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 with (out/'per_alpha.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 with (out/'selected_per_motion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(best[0]));w.writeheader();w.writerows(best)
 padded=[]
 for r,j in arrays:padded.append(np.pad(j.astype('f'),((0,196-len(j)),(0,0),(0,0)),mode='edge'))
 np.savez_compressed(out/'selected_world_joints.npz',world_joints=np.stack(padded),archive_indices=np.array([r['archive_index'] for r in best]),selected_alpha=np.array([r['alpha'] for r in best]),contact_states=z['contact_states'][[r['archive_index'] for r in best]],geometry=z['geometry'][[r['archive_index'] for r in best]],lengths=z['lengths'][[r['archive_index'] for r in best]],plan=z['plan'][[r['archive_index'] for r in best]],motion_ids=z['motion_ids'][[r['archive_index'] for r in best]],seed=z['seed'][[r['archive_index'] for r in best]])
 corrected=out/'selected_world_joints.npz'
 manifest={'source_archive':'/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/generated/posterior_conditioned/P0_ema_step5000_generated.npz','ae_checkpoint':str(AE),'ae_sha256':hashlib.sha256(AE.read_bytes()).hexdigest(),'line_search':'9 equally spaced alpha values from baseline latent to encoded smooth support teacher','constraints':{'root_and_noncontact_rmse_max_m':a.other_tol,'max_per_link_bone_length_delta_m':a.bone_tol},'teacher':'smooth fixed-intent QP rho=20; g,s fixed','n_samples':len(chosen),'corrected_world_joints_path':str(corrected.resolve()),'corrected_world_joints_sha256':hashlib.sha256(corrected.read_bytes()).hexdigest(),'corrected_world_joints_bytes':corrected.stat().st_size,'limitations':'discrete trust-region screen; no denoiser update or sampler test. A feasible output-space interpolation is only a prerequisite for downstream transfer.'}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'samples':len(best),'feasible_count':sum(r['feasible'] for r in best),'mean_alpha':float(np.mean([r['alpha'] for r in best])),'mean_support_reduction':float(np.mean([r['support_speed_reduction_fraction'] for r in best])),'max_bone_change':float(max(r['max_bone_change_m'] for r in best)),'max_noncontact_rmse':float(max(r['noncontact_rmse_m'] for r in best)),'mean_support_speed':float(np.mean([r['support_speed_after_mps'] for r in best]))},indent=2))
if __name__=='__main__':main()
