#!/usr/bin/env python3
"""Small frozen-AE latent fit to the fixed-intent support-IK teacher."""
import argparse,csv,json,sys,hashlib
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments/comprehensive_physical_failure_audit'))
from models.AE import AE_models
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric,recover_root_rot_pos,qrot
from oracle_support_ik import solve_knee,episodes
from smooth_support_projection import smooth_field
DATA=Path('/disk4/jaehoon/HumanML3D'); AE_CKPT=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')

def proj(j,states,g,n):
 base=j.copy();out=j.copy();before=[]
 ankle_ids=(7,8);toe_ids=(10,11);hip_ids=(1,2);knee_ids=(4,5)
 for side in range(2):
  for lo,hi,support in episodes(states[side],n):
   a0,_=foot_points(base,g,side); target=a0[lo,support].copy()
   for t in range(lo+1,hi):
    desired=np.array([target[0]-a0[t,support,0],0.,target[2]-a0[t,support,2]])
    scale=1.; found=None
    for _ in range(12):
     delta=desired*scale; na=base[t,ankle_ids[side]]+delta
     k=solve_knee(base[t,hip_ids[side]],na,base[t,knee_ids[side]],base[t,ankle_ids[side]])
     if k is not None: found=(delta,k);break
     scale*=.5
    if found:
     delta,k=found;out[t,ankle_ids[side]]=base[t,ankle_ids[side]]+delta;out[t,toe_ids[side]]=base[t,toe_ids[side]]+delta;out[t,knee_ids[side]]=k
 return out
def foot_points(j,g,side):
 ank=torch.as_tensor(j[:,[7,8]],dtype=torch.float64).permute(1,0,2);toe=torch.as_tensor(j[:,[10,11]],dtype=torch.float64).permute(1,0,2)
 geom=torch.as_tensor(g,dtype=torch.float64).reshape(2,6)
 return support_point_positions(ank,toe,geom).numpy()[side],None
def get_joint_features(joints,states,g,n):
 P=[];ids=[]
 for side in range(2):
  p,_=foot_points(joints,g,side); P.append(p)
  stick=np.isin(states[side,:n],[1,3,5]); sup=np.where(states[side,:n]>=5,2,1);ids.append((stick,sup))
 return np.stack(P),ids
def bone_lengths(j):
 edges=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11)]
 return np.stack([np.linalg.norm(j[...,u,:]-j[...,v,:],axis=-1) for u,v in edges],axis=-1)
def bone_lengths_torch(j):
 edges=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11)]
 return torch.stack([torch.linalg.vector_norm(j[...,u,:]-j[...,v,:],dim=-1) for u,v in edges],dim=-1)
def world_to_ric(target,base_physical):
    # Preserve the base root channels/heading and encode corrected world joints
    # into the corresponding root-local HumanML3D RIC channels.
    q,r=recover_root_rot_pos(base_physical[None])
    v=target[None,:,1:].clone();v[...,0]-=r[...,None,0];v[...,2]-=r[...,None,2]
    qexp=q[:,:,None,:].expand(v.shape[:-1]+(4,));local=qrot(qexp,v)
    out=base_physical[None].clone();out[...,4:]=local.reshape(1,target.shape[0],63)
    return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--steps',type=int,default=100);ap.add_argument('--per-plan',type=int,default=2);ap.add_argument('--bone-weight',type=float,default=2.);ap.add_argument('--preserve-weight',type=float,default=5.);ap.add_argument('--lr',type=float,default=.003);ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/oracle_support_ik/latent_projection');a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
 if dev.type=='cuda':torch.cuda.set_device(dev)
 torch.set_num_threads(2);dat=np.load(DATA/'Mean.npy').astype('f'),np.load(DATA/'Std.npy').astype('f');mn=torch.tensor(dat[0],device=dev);sd=torch.tensor(dat[1],device=dev)
 ae_saved=torch.load(AE_CKPT,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(ae_saved['ae'],strict=True);ae.eval().requires_grad_(False)
 source='/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/generated/posterior_conditioned/P0_ema_step5000_generated.npz';z=np.load(source,allow_pickle=True);chosen=[];rng=np.random.default_rng(20261217)
 for plan in sorted(set(z['plan'].tolist())):
  q=np.flatnonzero(z['plan']==plan);chosen.extend(rng.choice(q,min(a.per_plan,len(q)),replace=False).tolist())
 out=(ROOT/a.output).resolve();out.mkdir(parents=True,exist_ok=True);rows=[];outs=[]
 for ix in chosen:
  n=int(z['lengths'][ix]);physical=torch.tensor(z['generated_physical'][ix:ix+1],device=dev,dtype=torch.float32); norm=(physical-mn[None,None])/sd[None,None]; norm[:,n:]=0
  with torch.no_grad():
   z0=ae.encode(norm); base_norm=ae.decode(z0).float()
   if base_norm.shape[-1]!=67 and base_norm.shape[1]==67:base_norm=base_norm.transpose(1,2)
   base_phys=base_norm*sd[None,None]+mn[None,None];base_j_full=recover_from_ric(base_phys,22)[0].detach().cpu().numpy().astype(float);base_j=base_j_full[:n].copy();base_physical_np=base_phys[0].detach().cpu()
  states=z['contact_states'][ix];g=z['geometry'][ix].reshape(2,6);teacher_full,teacher_field,reach_alpha=smooth_field(base_j_full,states,g,n,rho=20.);teacher=teacher_full[:n]
  # Encode the direct teacher once, then measure what the frozen AE itself retains.
  teacher_full=base_j_full.copy();teacher_full[:n]=teacher
  teacher_ric=world_to_ric(torch.as_tensor(teacher_full,device=dev,dtype=torch.float32),base_physical_np.to(dev))
  teacher_norm=(teacher_ric-mn[None,None])/sd[None,None]
  teacher_norm[:,n:]=0
  with torch.no_grad():
   teacher_z=ae.encode(teacher_norm);teacher_dec=ae.decode(teacher_z).float()
   if teacher_z.shape != z0.shape: raise RuntimeError(f'latent alignment mismatch base={tuple(z0.shape)} teacher={tuple(teacher_z.shape)}')
   if teacher_dec.shape[-1]!=67 and teacher_dec.shape[1]==67:teacher_dec=teacher_dec.transpose(1,2)
   teacher_proj_j=recover_from_ric(teacher_dec*sd[None,None]+mn[None,None],22)[0,:n].cpu().numpy()
  # Compare optimization from the uncorrected code and from the directly
  # encoded teacher. This separates optimizer reachability from encoder loss.
  x0=z0.detach()
  basej=torch.as_tensor(base_j,device=dev,dtype=torch.float32); tgt=torch.as_tensor(teacher,device=dev,dtype=torch.float32)
  leg=torch.zeros(22,dtype=torch.bool,device=dev);leg[[4,5,7,8,10,11]]=True; non=torch.where(~leg)[0]
  non_np=non.detach().cpu().numpy()
  target_bones=torch.as_tensor(bone_lengths(base_j),device=dev,dtype=torch.float32)
  pb,ids=get_joint_features(base_j,states,g,n);pt,_=get_joint_features(teacher,states,g,n)
  ppj,_=get_joint_features(teacher_proj_j,states,g,n);vteacherproj=[]
  for side in range(2):
   stick,sup=ids[side];valid=stick[1:]&stick[:-1]&(sup[1:]==sup[:-1]);ss=sup[1:]
   if valid.any():
    ii=np.flatnonzero(valid);vv=(ppj[side,ii+1,ss[ii]]-ppj[side,ii,ss[ii]])[:,[0,2]]*20;vteacherproj.extend(np.linalg.norm(vv,axis=-1))
  for init_mode,zinit in [('from_base',x0),('from_encoded_teacher',teacher_z.detach())]:
   var=torch.nn.Parameter(zinit.clone());opt=torch.optim.Adam([var],lr=a.lr)
   for _ in range(a.steps):
    opt.zero_grad(set_to_none=True);dec=ae.decode(var).float()
    if dec.shape[-1]!=67 and dec.shape[1]==67:dec=dec.transpose(1,2)
    ph=dec*sd[None,None]+mn[None,None];jj=recover_from_ric(ph,22)[:,:n]
    loss_leg=((jj[:,:,leg]-tgt[None,:,leg])**2).mean();loss_pres=((jj[:,:,non]-basej[None,:,non])**2).mean()
    bl=bone_lengths_torch(jj)
    if bl.shape[1:] != target_bones.shape: raise RuntimeError(f'bone sequence alignment mismatch decoded={tuple(bl.shape)} target={tuple(target_bones.shape)} frames={n} latent={tuple(var.shape)}')
    loss_bone=((bl-target_bones[None])**2).mean();loss_z=((var-zinit)**2).mean()
    loss=loss_leg+a.preserve_weight*loss_pres+a.bone_weight*loss_bone+.01*loss_z;loss.backward();opt.step()
   with torch.no_grad():
    dec=ae.decode(var).float()
    if dec.shape[-1]!=67 and dec.shape[1]==67:dec=dec.transpose(1,2)
    pred_j=recover_from_ric(dec*sd[None,None]+mn[None,None],22)[0,:n].cpu().numpy()
   pp,_=get_joint_features(pred_j,states,g,n);vbase=[];vteach=[];vpred=[]
   for side in range(2):
    stick,sup=ids[side];valid=stick[1:]&stick[:-1]&(sup[1:]==sup[:-1]);ss=sup[1:]
    if valid.any():
     ii=np.flatnonzero(valid);vb=(pb[side,ii+1,ss[ii]]-pb[side,ii,ss[ii]])[:,[0,2]]*20;vt=(pt[side,ii+1,ss[ii]]-pt[side,ii,ss[ii]])[:,[0,2]]*20;vp=(pp[side,ii+1,ss[ii]]-pp[side,ii,ss[ii]])[:,[0,2]]*20
     vbase.extend(np.linalg.norm(vb,axis=-1));vteach.extend(np.linalg.norm(vt,axis=-1));vpred.extend(np.linalg.norm(vp,axis=-1))
   root=float(np.sqrt(np.mean((pred_j[:,0]-base_j[:,0])**2)));unrel=float(np.sqrt(np.mean((pred_j[:,non_np]-base_j[:,non_np])**2)))
   row={'archive_index':int(ix),'motion_id':str(z['motion_ids'][ix]),'seed':int(z['seed'][ix]),'plan':str(z['plan'][ix]),'category':str(z['categories'][ix]),'init_mode':init_mode,'length':n,'steps':a.steps,'final_objective':float(loss.detach()),
        'fixed_support_speed_ae_base':float(np.mean(vbase)) if vbase else np.nan,'fixed_support_speed_coordinate_teacher':float(np.mean(vteach)) if vteach else np.nan,'fixed_support_speed_ae_encoded_teacher':float(np.mean(vteacherproj)) if vteacherproj else np.nan,'fixed_support_speed_latent_fit':float(np.mean(vpred)) if vpred else np.nan,
        'teacher_reduction_fraction':float(1-np.mean(vteach)/(np.mean(vbase)+1e-12)) if vbase else np.nan,'encoded_teacher_reduction_fraction':float(1-np.mean(vteacherproj)/(np.mean(vbase)+1e-12)) if vbase else np.nan,'latent_fit_reduction_fraction':float(1-np.mean(vpred)/(np.mean(vbase)+1e-12)) if vbase else np.nan,
        'root_rmse_change_m':root,'noncontact_rmse_change_m':unrel,'teacher_noncontact_max_change_m':float(np.max(np.abs(teacher[:,non_np]-base_j[:,non_np]))),
        'ae_encoded_teacher_root_rmse_m':float(np.sqrt(np.mean((teacher_proj_j[:,0]-base_j[:,0])**2))),'ae_encoded_teacher_noncontact_rmse_m':float(np.sqrt(np.mean((teacher_proj_j[:,non_np]-base_j[:,non_np])**2))),'ae_encoded_teacher_max_bone_change_m':float(np.max(np.abs(bone_lengths(teacher_proj_j)-bone_lengths(base_j)))),
        'max_bone_length_change_vs_ae_base_m':float(np.max(np.abs(bone_lengths(pred_j)-bone_lengths(base_j)))),'latent_rms_displacement_from_init':float(torch.sqrt(((var-zinit)**2).mean()).detach())}
   rows.append(row);outs.append(np.pad(pred_j.astype('f'),((0,196-n),(0,0),(0,0)),mode='edge'))
 with (out/'per_motion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 output_indices=np.array([r['archive_index'] for r in rows]);np.savez_compressed(out/'latent_corrected_joints.npz',world_joints=np.stack(outs),archive_indices=output_indices,init_mode=np.array([r['init_mode'] for r in rows]),contact_states=z['contact_states'][output_indices],geometry=z['geometry'][output_indices],lengths=z['lengths'][output_indices],plan=z['plan'][output_indices],motion_ids=z['motion_ids'][output_indices],seed=z['seed'][output_indices])
 manifest={'source_archive':source,'ae_checkpoint':str(AE_CKPT),'ae_sha256':hashlib.sha256(AE_CKPT.read_bytes()).hexdigest(),'selected':len(chosen),'input_and_teacher_padded_frames':196,'valid_frames_preserved_in_mask':True,'steps_per_variant':a.steps,'learning_rate':a.lr,'preserve_weight':a.preserve_weight,'bone_weight':a.bone_weight,'variants':['from_base','from_encoded_teacher'],'teacher':'rho=20 minimum-change smooth fixed-intent support-point projection with exact two-link reachability','objective':'frozen AE latent fit to smooth support-IK teacher; leg feature MSE + configurable non-leg preservation + bone-length preservation + .01 latent trust to each starting z','contact_state_geometry':'saved generated archive g,s are held fixed; only persistent sticking transitions with same support index are evaluated','limitation':'short per-sample latent optimization, no denoiser update or sampling; candidate weights are diagnostic Pareto settings, not optimized.'}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'samples':len(rows),'variants':{mode:{'mean_base_speed':float(np.nanmean([r['fixed_support_speed_ae_base'] for r in rows if r['init_mode']==mode])),'mean_teacher_speed':float(np.nanmean([r['fixed_support_speed_coordinate_teacher'] for r in rows if r['init_mode']==mode])),'mean_encoded_teacher_speed':float(np.nanmean([r['fixed_support_speed_ae_encoded_teacher'] for r in rows if r['init_mode']==mode])),'mean_latent_speed':float(np.nanmean([r['fixed_support_speed_latent_fit'] for r in rows if r['init_mode']==mode])),'mean_reduction':float(np.nanmean([r['latent_fit_reduction_fraction'] for r in rows if r['init_mode']==mode])),'max_root_rmse_change':max(r['root_rmse_change_m'] for r in rows if r['init_mode']==mode),'max_noncontact_rmse_change':max(r['noncontact_rmse_change_m'] for r in rows if r['init_mode']==mode),'max_bone_change':max(r['max_bone_length_change_vs_ae_base_m'] for r in rows if r['init_mode']==mode)} for mode in ('from_base','from_encoded_teacher')}},indent=2))
if __name__=='__main__':main()
