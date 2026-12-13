#!/usr/bin/env python3
"""Paired single-motion native MAR sampler correction-survival screen.

At one selected transition the sampler's current latent tensor is complete: all
valid tokens have a clean latent value, including the tokens that were refreshed
at this transition. We decode only after that update. The coordinate target is
then AE-encoded and injected as a valid complete latent state; future sampler
remasking and stochastic draws proceed unchanged.
"""
import argparse,csv,json,hashlib,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact.inference import load_model as load_b6_model
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch
from utils.train_utils import lengths_to_mask,cosine_schedule
from experiments.arm_e_correction_transfer import run_coordinate_transfer as coord

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def metrics(features,length):
 j=recover_from_ric_torch(torch.as_tensor(features[:length],dtype=torch.float32));feet=j[:,[7,8,10,11]];fv=torch.diff(feet,dim=0)*20.;root=j[:,0];bones=[(0,1),(0,2),(1,4),(4,7),(7,10),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),(9,12),(12,15),(9,14),(14,17),(17,19),(19,21),(9,13),(13,16),(16,18),(18,20)]
 bl=torch.stack([torch.linalg.vector_norm(j[:,i]-j[:,k],dim=-1) for i,k in bones],dim=-1)
 return {'root_travel_m':float(torch.linalg.vector_norm(torch.diff(root[:,(0,2)],dim=0),dim=-1).sum()),'mean_foot_speed_m_s':float(torch.linalg.vector_norm(fv,dim=-1).mean()),'joint_penetration_fraction':float((feet[...,1]<-.005).float().mean()),'mean_penetration_depth_m':float(torch.relu(-feet[...,1]).mean()),'bone_length_mean_m':float(bl.mean()),'bone_length_temporal_sd_m':float(bl.std()),'joints':j}
def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=712046);p.add_argument('--reference',type=Path,default=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz'));p.add_argument('--coordinate-arrays',type=Path,default=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/coordinate_transfer/coordinate_transfer_arrays.npz'));p.add_argument('--checkpoint',type=Path,default=Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar'));p.add_argument('--ae',type=Path,default=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'));p.add_argument('--b6',type=Path,default=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt'));p.add_argument('--out',type=Path,required=True);p.add_argument('--mar-steps',type=int,default=18);p.add_argument('--cfg',type=float,default=1.0);p.add_argument('--coordinate-index',type=int,default=None,help='Index in coordinate_transfer_arrays.npz; must be held out and contact-bearing');a=p.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required; refusing CPU fallback')
 dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 # Select a held-out motion with a valid sequence length and a coherent stick transition.
 carr=np.load(a.coordinate_arrays,allow_pickle=False)
 def contact_bearing(i):
  n=int(carr['lengths'][i]);states=carr['contact_states'][i,:,:n];levels=carr['support_heights'][i,:,:n];sm={1:1,3:1,5:2}
  for side in range(2):
   for t in range(n-1):
    if sm.get(int(states[side,t]),-1)>=0 and sm.get(int(states[side,t]),-1)==sm.get(int(states[side,t+1]),-2) and abs(float(levels[side,t])-float(levels[side,t+1]))<1e-5:return True
  return False
 valid=[i for i,x in enumerate(carr['split']) if x=='heldout' and int(carr['lengths'][i])%4==0 and contact_bearing(i)]
 ci=next(iter(valid)) if a.coordinate_index is None else int(a.coordinate_index)
 if ci not in valid:raise ValueError(f'coordinate index {ci} is not a held-out, contact-bearing sequence; eligible={valid}')
 panel_idx=int(carr['panel_indices'][ci]);ref=np.load(a.reference,allow_pickle=False);length=int(ref['lengths'][panel_idx]);token_len=length//4;caption=str(ref['captions'][panel_idx]);motion_id=str(carr['motion_ids'][ci]);
 trainroot=Path('/disk4/jaehoon/HumanML3D');mean=torch.as_tensor(np.load(trainroot/'Mean.npy').astype('float32'),device=dev);std=torch.as_tensor(np.load(trainroot/'Std.npy').astype('float32'),device=dev)
 aeck=torch.load(a.ae,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(aeck['ae'],strict=True);ae.to(dev).eval().requires_grad_(False)
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',use_kl=False,contact_conditioning=False).to(dev);missing,unexpected=model.load_state_dict(ck['ema_mardm'],strict=False);model.eval().requires_grad_(False)
 b6=load_b6_model(dev,checkpoint=a.b6).eval().requires_grad_(False);coord.DEVICE=dev
 m_lens=torch.tensor([token_len],device=dev);l=token_len;b=1;device=dev
 # Identical RNG start for each baseline/intervention trajectory.
 def run(inject_stage=None):
  torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
  with torch.no_grad():cond=model.encode_text([caption])
  padding_mask=~lengths_to_mask(m_lens,l);contact=model.contact_tokens(None,None,padding_mask)
  latents=torch.where(padding_mask.unsqueeze(-1),torch.zeros(1,l,512,device=dev),model.mask_latent.repeat(1,l,1))
  schedule=torch.where(padding_mask,1e5,torch.rand_like(padding_mask,dtype=torch.float))
  event=None
  for i,(timestep,_) in enumerate(zip(torch.linspace(0,1,a.mar_steps,device=dev),reversed(range(a.mar_steps)))):
   rand_mask_prob=cosine_schedule(timestep);num_masked=torch.round(rand_mask_prob*m_lens).clamp(min=1);sorted_indices=schedule.argsort(dim=1);ranks=sorted_indices.argsort(dim=1);is_mask=(ranks<num_masked.unsqueeze(-1))
   latents=torch.where(is_mask.unsqueeze(-1),model.mask_latent.repeat(1,l,1),latents)
   if a.cfg==1.0:
    # forward_with_CFG currently assumes doubled conditional/unconditional masks
    # even when cfg==1; reproduce the intended conditional-only sampling path.
    pred_logits=model.forward(latents,cond,padding_mask,force_mask=False,mask=None,contact=contact)
    sampled=model.DiffMLPs.sample(pred_logits[is_mask],temperature=1.0,cfg=1.0)
    logits=latents.clone();logits[is_mask]=sampled
   else:
    logits=model.forward_with_CFG(latents,cond_vector=cond,padding_mask=padding_mask,cfg=a.cfg,mask=is_mask,force_mask=False,hard_pseudo_reorder=False,contact=contact)
   latents=torch.where(is_mask.unsqueeze(-1),logits,latents);schedule=schedule.masked_fill(~is_mask,1e5)
   if i==inject_stage:
    # At this point latents has one valid clean token at every valid position.
    with torch.no_grad():phys=ae.decode(latents.permute(0,2,1))[0,:length]*std+mean;j0=recover_from_ric_torch(phys)
    # Freeze the sampled B6 geometry and coherent state/height path for this intervention.
    sup=coord.fixed_path(j0.detach().cpu().numpy(),b6,a.seed+5000+i)
    transitions=int(coord.contact_transition_mask(sup,length,dev)[1].sum().item())
    if transitions==0:
     event={'stage_index':i,'mar_steps':a.mar_steps,'before_fixed_speed_m_s':float('nan'),'direct_target_speed_m_s':float('nan'),'target_met':False,'coordinate_shift_l2_m':0.0,'after_AE_projection_speed_m_s':float('nan'),'fixed_path_transitions':0,'fixed_path_nll_before':0.0,'fixed_path_nll_after':0.0,'immediate_root_shift_rmse_m':0.0,'immediate_other_joint_shift_rmse_m':0.0,'intervention_applied':False}
    else:
     before=float(coord.contact_speed(j0,sup,length));
     corrected,s0,s1,shift,ok=coord.direct_correction(j0.detach().cpu().numpy(),sup,length,.25,max_shift=.5)
     targetfeat=coord.ric_to_hml67(phys.detach().cpu().numpy(),corrected)
     normalized=(torch.as_tensor(targetfeat,device=dev)-mean)/std
     pad=(4-length%4)%4
     if pad:normalized=torch.cat([normalized,normalized[-1:].expand(pad,-1)],dim=0)
     with torch.no_grad():zcor=ae.encode(normalized[None]).permute(0,2,1)
     zcor=zcor[:,:l]
     with torch.no_grad():postphys=ae.decode(zcor.permute(0,2,1))[0,:length]*std+mean;j1=recover_from_ric_torch(postphys)
     after=float(coord.contact_speed(j1,sup,length));
     event={'stage_index':i,'mar_steps':a.mar_steps,'before_fixed_speed_m_s':before,'direct_target_speed_m_s':s1,'target_met':bool(ok),'coordinate_shift_l2_m':float(shift),'after_AE_projection_speed_m_s':after,'fixed_path_transitions':int(coord.contact_transition_mask(sup,length,dev)[1].sum().item()),'fixed_path_nll_before':float(__import__('experiments.root_detached_physical_supervision.objective',fromlist=['sticking_velocity_nll']).sticking_velocity_nll(j0,sup,length)[0]),'fixed_path_nll_after':float(__import__('experiments.root_detached_physical_supervision.objective',fromlist=['sticking_velocity_nll']).sticking_velocity_nll(j1,sup,length)[0]),'immediate_root_shift_rmse_m':float((j1[:,0]-j0[:,0]).square().sum(-1).mean().sqrt()),'immediate_other_joint_shift_rmse_m':float((j1[:,[0,1,2,3,6,9,12,13,14,15,16,17,18,19,20,21]]-j0[:,[0,1,2,3,6,9,12,13,14,15,16,17,18,19,20,21]]).square().mean().sqrt())}
     latents=zcor
     event['intervention_applied']=True
  latents=torch.where(padding_mask.unsqueeze(-1),torch.zeros_like(latents),latents)
  with torch.no_grad():features=(ae.decode(latents.permute(0,2,1))[0,:length]*std+mean).cpu().numpy()
  return features,event,(sup if inject_stage is not None else None)
 # Baseline and independent one-stage interventions use precisely the same seed.
 baseline,_,_=run(None);outrows=[];motion_arrays={'baseline':baseline.astype('float32')};
 for stage_name,stage in [('early',2),('middle',8),('late',15)]:
  guided,event,sup=run(stage);m0=metrics(baseline,length);m1=metrics(guided,length);j0=m0.pop('joints');j1=m1.pop('joints');from experiments.root_detached_physical_supervision.objective import sticking_velocity_nll
  event.update({'terminal_fixed_path_speed_baseline_m_s':float(coord.contact_speed(j0,sup,length)),'terminal_fixed_path_speed_guided_m_s':float(coord.contact_speed(j1,sup,length)),'terminal_fixed_path_nll_baseline_nats':float(sticking_velocity_nll(j0,sup,length)[0]),'terminal_fixed_path_nll_guided_nats':float(sticking_velocity_nll(j1,sup,length)[0]),'stage':stage_name,'coordinate_array_index':ci,'motion_id':motion_id,'panel_index':panel_idx,'caption':caption,'length_frames':length,'seed':a.seed,'cfg':a.cfg,'baseline_terminal':m0,'guided_terminal':m1,'terminal_root_deviation_vs_baseline_m':float((j1[:,0]-j0[:,0]).square().sum(-1).mean().sqrt()),'terminal_foot_deviation_vs_baseline_m':float((j1[:,[7,8,10,11]]-j0[:,[7,8,10,11]]).square().mean().sqrt())});outrows.append(event);motion_arrays[f'{stage_name}_guided']=guided.astype('float32');print(json.dumps({k:v for k,v in event.items() if k not in ['baseline_terminal','guided_terminal']}),flush=True)
 a.out.mkdir(parents=True,exist_ok=True)
 with (a.out/'sampler_survival.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(outrows[0]));w.writeheader();w.writerows(outrows)
 np.savez_compressed(a.out/'sampler_survival_motions.npz',length=np.asarray(length,dtype='int32'),motion_id=np.asarray(motion_id),caption=np.asarray(caption),**motion_arrays)
 (a.out/'manifest.json').write_text(json.dumps({'method':'paired native MARDM MAR replay; direct 25% coordinate proxy at one complete-sequence transition; B6 geometry/path frozen at intervention; corrected complete latent sequence AE-encoded before continuing','checkpoint':str(a.checkpoint),'checkpoint_sha256':sha(a.checkpoint),'weight_key':'ema_mardm','ae_sha256':sha(a.ae),'b6_sha256':sha(a.b6),'seed':a.seed,'mar_steps':a.mar_steps,'cfg':a.cfg,'temperature':1.0,'device':str(dev),'motion_id':motion_id,'coordinate_array_index':ci,'panel_index':panel_idx,'caption':caption,'length_frames':length,'forward_normalization':'HumanML3D training Mean.npy/Std.npy','limitations':'one generated motion and one seed; contact path inferred from pre-correction clean estimate; target is an explicit Arm-E-style proxy, not historical Arm E; no model weights changed'},indent=2)+'\n')
if __name__=='__main__':main()
