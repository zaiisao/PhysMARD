#!/usr/bin/env python3
"""One reversible P0 parameter update toward a feasible encoded support teacher.

Calibration and held-out examples come from disjoint motion IDs in the existing
P0 EMA generation archive. No checkpoint or persistent optimizer state is saved.
"""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data._utils.collate import default_collate

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments/contact_conditioning_recovery'))
sys.path.insert(0,str(ROOT/'experiments/comprehensive_physical_failure_audit'))
from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import physmard_manuscript
from utils.motion_process import recover_from_ric
from utils.datasets import Text2MotionDataset
from train_contact_arms import capture_rng, is_conditioning_head, is_trainable_contact, make_state, restore_rng, seed_all
from smooth_support_projection import smooth_field
from latent_support_projection import world_to_ric, bone_lengths
from latent_trust_region import speed

P0=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt')
INIT=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
P3=Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
P3_CONFIG=ROOT/'configs/physmard_p3_scheme2_adaptation.json'
DATA=Path('/disk4/jaehoon/HumanML3D')
ARCHIVE=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/generated/posterior_conditioned/P0_ema_step5000_generated.npz')
TRUST=ROOT/'experiments/comprehensive_physical_failure_audit/results/oracle_support_ik/latent_trust_region'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def unpack_prediction(details, latent):
 b,l,d=latent.shape; idx=details['sequence_mask'].reshape(-1).nonzero(as_tuple=True)[0]
 pred=details['predicted_tokens']
 if pred is None:raise RuntimeError('expected direct-xstart prediction tokens')
 # The first replica is aligned with selected flattened positions.
 seq=details['clean_sequence'].reshape(b*l,d).clone().index_copy(0,idx,pred[:idx.numel()])
 return seq.reshape(b,l,d)

def eval_fixed(model,ae,items,teachers,target_world,geoms,states,captions,lengths,mn,sd,dev,seed):
 model.train(); torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 x=items.to(dev);lens=lengths.to(dev).long();tokens=lens//4
 # AE.encode accepts time-major [B,F,67] and applies its own channel transpose.
 with torch.no_grad():z=ae.encode(x)
 details=MARDM.forward_loss(model,z,captions,tokens,return_details=True,geometry=geoms,contact_states=states,
                            conditioning_demanding_probability=1.0)
 predseq=unpack_prediction(details,z.permute(0,2,1))
 teacher=torch.cat(teachers,0).permute(0,2,1)
 valid=torch.arange(predseq.shape[1],device=dev)[None,:] < tokens[:,None]
 terr=((predseq-teacher).square().mean(-1)*valid).sum(-1)/valid.sum(-1).clamp_min(1)
 recon=((predseq-z.permute(0,2,1)).square().mean(-1)*valid).sum(-1)/valid.sum(-1).clamp_min(1)
 with torch.no_grad():
  motion=ae.decode(predseq.permute(0,2,1)).float()
  if motion.shape[-1]!=67 and motion.shape[1]==67:motion=motion.transpose(1,2)
  phys=motion*sd[None,None]+mn[None,None]; world=recover_from_ric(phys,22)
  speeds=[]
  target_errors=[]
  for i in range(len(items)):
   n=int(lengths[i]); speeds.append(speed(world[i,:n].cpu().numpy(),states[i].cpu().numpy(),geoms[i].cpu().numpy().reshape(2,6),n))
   target_errors.append(float(torch.mean((world[i,:n]-target_world[i,:n])**2).sqrt()))
 return dict(loss=float(details['loss'].detach()),teacher_latent_mse=float(terr.mean()),clean_latent_mse=float(recon.mean()),
             fixed_intent_support_speed_mps=float(np.nanmean(speeds)),per_motion_teacher_mse=terr.detach().cpu().tolist(),
             per_motion_world_teacher_rmse=target_errors,world_teacher_rmse=float(np.mean(target_errors)),
             per_motion_support_speed=speeds)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--out',default='experiments/comprehensive_physical_failure_audit/results/reversible_oracle_distillation');ap.add_argument('--seed',type=int,default=2026121701);ap.add_argument('--max-calibration',type=int,default=4);ap.add_argument('--max-heldout',type=int,default=4);ap.add_argument('--gradient-budget',type=float,default=.05);ap.add_argument('--teacher-space',choices=('latent','output'),default='latent');a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required for reversible model update')
 torch.cuda.set_device(dev);torch.set_num_threads(2);seed_all(a.seed,dev)
 out=(ROOT/a.out).resolve();out.mkdir(parents=True,exist_ok=True)
 ck=torch.load(P0,map_location='cpu',weights_only=False);base=torch.load(INIT,map_location='cpu',weights_only=False)
 model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,
    contact_attention_mode='aligned_local',physics_weighting='uniform',physics_mask='full',physics_ddim_steps=0,c_pidm=1.,use_penetration=False)
 state=make_state(base,'ema_raw_conditioner'); mm=model.load_state_dict(state,strict=False)
 unexpected=[k for k in mm.missing_keys if not k.startswith('clip_model.') and 'ordered_state_projection.' not in k]
 if unexpected or mm.unexpected_keys:raise RuntimeError(f'initializer mismatch {unexpected} {mm.unexpected_keys}')
 model.load_state_dict(ck['raw_contact'],strict=False)
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True);ae.eval().requires_grad_(False)
 mn=torch.as_tensor(np.load(DATA/'Mean.npy').astype('f'),device=dev);sd=torch.as_tensor(np.load(DATA/'Std.npy').astype('f'),device=dev)
 # Select trust-region teacher examples and disjoint source motion IDs.
 z=np.load(ARCHIVE,allow_pickle=True); selected=list(csv.DictReader((TRUST/'selected_per_motion.csv').open()))
 # Prefer the natural/stick/slide/air rows already represented in the validated trust screen.
 uniq=[]
 for row in selected:
  if row['motion_id'] not in uniq:uniq.append(row['motion_id'])
 if len(uniq)<4:raise RuntimeError(f'need >=4 source motions, found {uniq}')
 cal_ids=uniq[:min(a.max_calibration,len(uniq)-1)];hold_ids=uniq[len(cal_ids):len(cal_ids)+a.max_heldout]
 # Include one row per source ID, using the exact saved archive indices / conditions.
 cal_rows=[next(r for r in selected if r['motion_id']==mid) for mid in cal_ids]
 hold_rows=[next(r for r in selected if r['motion_id']==mid) for mid in hold_ids]
 if not hold_rows:raise RuntimeError('no disjoint held-out source motions')
 def build(rows):
  ims=[];joints=[];target_worlds=[];geoms=[];states=[];caps=[];lens=[];teachers=[];zs=[];meta=[]
  for r in rows:
   ix=int(r['archive_index']);n=int(z['lengths'][ix]); xphys=torch.as_tensor(z['generated_physical'][ix:ix+1],device=dev,dtype=torch.float32)
   xnorm=(xphys-mn[None,None])/sd[None,None];xnorm[:,n:]=0
   # Use the exact archive geometry and contact path, never resample or reclassify.
   g=torch.as_tensor(z['geometry'][ix:ix+1],device=dev,dtype=torch.float32);s=torch.as_tensor(z['contact_states'][ix:ix+1],device=dev,dtype=torch.long)
   with torch.no_grad():
    z0=ae.encode(xnorm)
    base_dec=ae.decode(z0).float()
    if base_dec.shape[-1]!=67 and base_dec.shape[1]==67:base_dec=base_dec.transpose(1,2)
    base_phys=base_dec*sd[None,None]+mn[None,None]; j=recover_from_ric(base_phys,22)[0].cpu().numpy();j[n:]=j[n-1]
    tmeta={}
   # Recompute selected trust-region teacher in the same 196-frame latent context.
   teacher_j,_,_=smooth_field(j,s[0].cpu().numpy(),z['geometry'][ix].reshape(2,6),n,20.)
   teacher_j[n:]=j[n:]
   teacher_ric=world_to_ric(torch.as_tensor(teacher_j,device=dev,dtype=torch.float32),base_phys[0])
   tn=(teacher_ric-mn[None,None])/sd[None,None];tn[:,n:]=0
   with torch.no_grad():zfull=ae.encode(tn)
   # Reuse the saved feasible alpha selected for this exact output, then check preservation anew.
   alpha=float(r['alpha']); ztarget=z0+alpha*(zfull-z0)
   with torch.no_grad():
    dec=ae.decode(ztarget).float()
    if dec.shape[-1]!=67 and dec.shape[1]==67:dec=dec.transpose(1,2)
    predj=recover_from_ric(dec*sd[None,None]+mn[None,None],22)[0,:n].cpu().numpy()
   target_world=np.pad(predj.astype('f'),((0,196-n),(0,0),(0,0)),mode='edge')
   non=np.array([q for q in range(22) if q not in (4,5,7,8,10,11)])
   tmeta.update(alpha=alpha,teacher_support_speed=speed(predj,s[0].cpu().numpy(),z['geometry'][ix].reshape(2,6),n),
       teacher_noncontact_rmse=float(np.sqrt(np.mean((predj[:,non]-j[:n,non])**2))),
       teacher_root_rmse=float(np.sqrt(np.mean((predj[:,0]-j[:n,0])**2))),
       teacher_max_bone_change=float(np.max(np.abs(bone_lengths(predj)-bone_lengths(j[:n])))))
   ims.append(xnorm[0].detach());joints.append(j);target_worlds.append(target_world);geoms.append(g[0]);states.append(s[0]);caps.append(str(z['captions'][ix]));lens.append(n);teachers.append(ztarget.detach());zs.append(z0.detach());meta.append(dict(archive_index=ix,motion_id=str(z['motion_ids'][ix]),seed=int(z['seed'][ix]),plan=str(z['plan'][ix]),**tmeta))
  return torch.stack(ims),torch.cat(zs,0),teachers,torch.as_tensor(np.stack(target_worlds),device=dev),torch.stack(geoms),torch.stack(states),caps,torch.tensor(lens,device=dev),meta
 cal=build(cal_rows);hold=build(hold_rows)
 # Differentiable native objective plus output-feasible latent teacher on calibration only.
 model.to(dev).train(); groups=[]
 for n,p in model.named_parameters():
  p.requires_grad_(is_trainable_contact(n) or is_conditioning_head(n))
  if p.requires_grad:groups.append((n,p))
 names=[n for n,p in groups]
 if names!=ck['optimizer_param_names']:raise RuntimeError(f'optimizer parameter mismatch: {len(names)} vs {len(ck["optimizer_param_names"])}')
 opt=AdamW([dict(params=[p for n,p in groups if is_trainable_contact(n)],lr=1e-4),dict(params=[p for n,p in groups if is_conditioning_head(n)],lr=1e-5)],lr=1e-4,betas=(.9,.99),weight_decay=1e-5);opt.load_state_dict(ck['optimizer'])
 params=[p for _,p in groups];x,zcal,teachers,targetworld,geoms,states,caps,lens,calmeta=cal
 # Native MARDM.forward_loss accepts [B, latent_channels, token_length] and
 # performs the B,L,D transpose internally.
 latent=zcal
 pre_rng=capture_rng(dev)
 result=MARDM.forward_loss(model,latent,caps,lens//4,return_details=True,geometry=geoms,contact_states=states,conditioning_demanding_probability=1.0)
 idx=result['sequence_mask'].reshape(-1).nonzero(as_tuple=True)[0]
 pred=result['predicted_tokens'];target=torch.cat(teachers,0).permute(0,2,1).reshape(-1,512)[idx].repeat(model.diffmlps_batch_mul,1)
 if a.teacher_space=='latent': aux=(pred-target).square().mean(); aux_terms={'latent_teacher_mse':float(aux.detach())}
 else:
  predseq=unpack_prediction(result,latent.permute(0,2,1))
  decoded=ae.decode(predseq.permute(0,2,1)).float()
  if decoded.shape[-1]!=67 and decoded.shape[1]==67:decoded=decoded.transpose(1,2)
  predworld=recover_from_ric(decoded*sd[None,None]+mn[None,None],22)
  valid_frame=torch.arange(predworld.shape[1],device=dev)[None,:] < lens[:,None]
  leg=torch.tensor([4,5,7,8,10,11],device=dev)
  other=torch.tensor([j for j in range(22) if j not in (4,5,7,8,10,11)],device=dev)
  foot_err=(predworld[:,:,leg]-targetworld[:,:,leg]).square().mean((-1,-2))
  other_err=(predworld[:,:,other]-targetworld[:,:,other]).square().mean((-1,-2))
  aux_foot=(foot_err*valid_frame).sum()/valid_frame.sum().clamp_min(1)
  aux_other=(other_err*valid_frame).sum()/valid_frame.sum().clamp_min(1)
  aux=aux_foot+aux_other
  aux_terms={'output_foot_mse_m2':float(aux_foot.detach()),'output_root_noncontact_mse_m2':float(aux_other.detach())}
 native=result['loss'];ng=torch.autograd.grad(native,params,retain_graph=True,allow_unused=True);ag=torch.autograd.grad(aux,params,retain_graph=False,allow_unused=True)
 def flat(gs):return torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1) for p,g in zip(params,gs)])
 gn,gp=flat(ng),flat(ag);alpha=a.gradient_budget*gn.norm().item()/max(gp.norm().item(),1e-12)
 # Preserve the actual P0 AdamW state. Compare from byte-identical moments and weights.
 p0=[p.detach().clone() for p in params]; o0=copy.deepcopy(opt.state_dict()); rng0=capture_rng(dev)
 def step(gs):
  opt.load_state_dict(copy.deepcopy(o0))
  with torch.no_grad():
   for p,v in zip(params,p0):p.copy_(v)
  opt.zero_grad(set_to_none=True)
  for p,g in zip(params,gs):p.grad=None if g is None else g.detach().clone()
  opt.step();return [p.detach().clone() for p in params]
 native_params=step(ng); combgs=[(torch.zeros_like(p) if x is None else x)+alpha*(torch.zeros_like(p) if y is None else y) for p,x,y in zip(params,ng,ag)]; combined_params=step(combgs)
 dphys=torch.cat([(b-n).reshape(-1) for b,n in zip(combined_params,native_params)])
 # Score held-out fixed-draw predictions before and after the paired update.
 # Reuse same random mask/noise/timestep by resetting RNG to the captured state.
 def install(vals):
  with torch.no_grad():
   for p,v in zip(params,vals):p.copy_(v)
 def held_eval(vals,seed):
  install(vals); xh,zh,th,twh,gh,sh,ch,lh,hm=hold
  # Save and restore RNG around each exact paired forward.
  restore_rng(seed,dev)
  return eval_fixed(model,ae,xh,th,twh,gh,sh,ch,lh,mn,sd,dev,a.seed+901)
 hold_before=held_eval(p0,pre_rng)
 hold_native=held_eval(native_params,pre_rng)
 hold_combined=held_eval(combined_params,pre_rng)
 # Small matched native MAR generation screen for two disjoint held-out motions.
 def generation(vals, seed):
  install(vals); model.eval(); xh,zh,th,twh,gh,sh,ch,lh,hm=hold
  torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  with torch.no_grad():
   sample=model.generate(ch,lh//4,timesteps=18,cond_scale=4.5,temperature=1.,geometry=gh,contact_states=sh)
   decoded=ae.decode(sample).float()
   if decoded.shape[-1]!=67 and decoded.shape[1]==67:decoded=decoded.transpose(1,2)
   world=recover_from_ric(decoded*sd[None,None]+mn[None,None],22)
  sp=[speed(world[i,:int(lh[i])].cpu().numpy(),sh[i].cpu().numpy(),gh[i].cpu().numpy().reshape(2,6),int(lh[i])) for i in range(len(lh))]
  return sample.detach().cpu().numpy(),sp
 gen_seed=2026121791;g0,s0=generation(native_params,gen_seed);g1,s1=generation(combined_params,gen_seed)
 # Restore parameters, optimizer moments and RNG exactly.
 with torch.no_grad():
  for p,v in zip(params,p0):p.copy_(v)
 opt.load_state_dict(copy.deepcopy(o0));restore_rng(rng0,dev)
 restored=all(torch.equal(p,v) for p,v in zip(params,p0))
 if not restored:raise RuntimeError('parameter restoration failed')
 per=[]
 for i,m in enumerate(hold[8]):per.append(dict(**m,teacher_mse_before=hold_before['per_motion_teacher_mse'][i],teacher_mse_native=hold_native['per_motion_teacher_mse'][i],teacher_mse_candidate=hold_combined['per_motion_teacher_mse'][i],support_speed_before=hold_before['per_motion_support_speed'][i],support_speed_native=hold_native['per_motion_support_speed'][i],support_speed_candidate=hold_combined['per_motion_support_speed'][i],generated_support_speed_native=s0[i],generated_support_speed_candidate=s1[i]))
 with (out/'heldout_per_motion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
 np.savez_compressed(out/'paired_generation_latents.npz',native=g0,candidate=g1,motion_ids=np.array([m['motion_id'] for m in hold[8]]),seeds=np.full(len(s0),gen_seed))
 summary=dict(status='complete',teacher_space=a.teacher_space,aux_components=aux_terms,device=torch.cuda.get_device_name(dev),p0_checkpoint=str(P0),p0_step=int(ck['step']),p0_sha256=sha(P0),ae_sha256=sha(AE_PATH),initializer_sha256=sha(INIT),posterior_sha256=sha(P3),source_archive=str(ARCHIVE),source_archive_sha256=sha(ARCHIVE),calibration=calmeta,heldout=hold[8],losses=dict(native=float(native.detach()),teacher_aux=float(aux.detach())),gradient=dict(native_norm=float(gn.norm()),aux_norm=float(gp.norm()),unweighted_ratio=float(gp.norm()/gn.norm()),coefficient=float(alpha),weighted_ratio=float((alpha*gp).norm()/gn.norm())),updates=dict(native_delta_norm=float(torch.cat([(x-y).reshape(-1) for x,y in zip(native_params,p0)]).norm()),combined_delta_norm=float(torch.cat([(x-y).reshape(-1) for x,y in zip(combined_params,p0)]).norm()),incremental_candidate_norm=float(dphys.norm()),incremental_to_native_ratio=float(dphys.norm()/torch.cat([(x-y).reshape(-1) for x,y in zip(native_params,p0)]).norm().clamp_min(1e-12)),incremental_cosine_native_grad=float(torch.nn.functional.cosine_similarity(dphys,gn,dim=0))),heldout_metrics=dict(before=hold_before,native_update=hold_native,candidate_update=hold_combined),generation=dict(mar=18,cfg=4.5,seeds=[gen_seed],native_support_speed=s0,candidate_support_speed=s1),restoration_verified=restored,optimizer_state_restored=True,interpretation='Single reversible update on generated-motion calibration examples, evaluated on disjoint motion IDs and two matched MAR=18 outputs. The model uses raw P0 trainable parameters over the saved EMA backbone; generated calibration inputs originate from P0 EMA outputs. No persistent training/checkpoint write. Truncated to one parameter update; no claim of generalization beyond this small screen.')
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
