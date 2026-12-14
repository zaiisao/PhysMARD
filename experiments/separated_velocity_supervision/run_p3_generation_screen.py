#!/usr/bin/env python3
"""P3: paired native sampling after one reversible update for A/B/E/F."""
from __future__ import annotations
import argparse,csv,json,random,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact.inference import load_model as load_b6_model,sample_support_height_posterior
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch,sticking_velocity_nll,coherent_sticking_episodes
from experiments.separated_velocity_supervision.velocity_components import FEET,FPS
from experiments.separated_velocity_supervision.run_p1_decoder_corrections import (
 BASE_CKPT,AE_CKPT,DATA_ROOT,PANEL,NOISE_BASE,source_cluster,split_clusters,deterministic_query,
 objective_vectors,sha256)
from experiments.separated_velocity_supervision.run_p2_reversible_updates import (
    LR,WEIGHT_DECAY,BETAS,EPS,rng_state,restore_rng,grad_norm,cpu_grads,capture_base,restore_model,run_adam_step,
 seed_noise)
from utils.evaluators import build_evaluators
from utils.glove import POS_enumerator
from utils.train_utils import cosine_schedule,lengths_to_mask

MOTION_METRICS=['root_travel_m','root_speed_mean_m_s','mean_joint_speed_m_s','mean_joint_acceleration_m_s2',
 'near_ground_foot_speed_m_s','near_ground_foot_fraction','near_ground_lag4_displacement_m',
 'swing_foot_speed_m_s','swing_foot_fraction','ground_penetration_depth_m','foot_high_frequency_acceleration_rms_m_s2',
 'pose_amplitude_m','bone_length_temporal_variation_m','b6_contact_frame_coverage','b6_sticking_episodes',
 'b6_sticking_transitions','b6_sticking_speed_m_s','b6_sticking_nll_nats']


def generation_metrics(joints,length,b6sup,reference_joints):
 j=joints[:length];ref=reference_joints[:length];feet=j[:,list(FEET)];T=len(j)
 vel=torch.diff(j,dim=0)*FPS;acc=torch.diff(j,n=2,dim=0)*FPS*FPS
 rootstep=torch.diff(j[:,0][:,(0,2)],dim=0).norm(dim=-1)
 roottravel=float(rootstep.sum());rootspeed=float(rootstep.mean()*FPS)
 all_speed=vel.norm(dim=-1);mean_joint_speed=float(all_speed.mean())
 mean_acc=float(acc.norm(dim=-1).mean()) if len(acc) else float('nan')
 fvel=torch.diff(feet,dim=0).norm(dim=-1)*FPS
 near=feet[:, :, 1]<0.08
 neartr=near[:-1];swingtr=~neartr
 near_speed=float((fvel*neartr).sum()/neartr.sum().clamp_min(1))
 swing_speed=float((fvel*swingtr).sum()/swingtr.sum().clamp_min(1))
 pen=float(torch.relu(-feet[:,:,1]).mean())
 jitter=float(torch.diff(feet,n=2,dim=0).mul(FPS*FPS).square().sum(-1).mean().sqrt()) if len(feet)>2 else float('nan')
 if T>=5:
  disp=(feet[4:,:,:][:,:,(0,2)]-feet[:-4,:,:][:,:,(0,2)]).norm(dim=-1)
  n5=near[:-4]&near[1:-3]&near[2:-2]&near[3:-1]&near[4:]
  drift=float((disp*n5).sum()/n5.sum().clamp_min(1))
 else:drift=float('nan')
 pose=(j[:,1:]-j[:,0:1]).norm(dim=-1);poseamp=float(pose.mean())
 edges=((0,1),(0,2),(1,4),(4,7),(7,10),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),(9,12),(12,15),(9,14),(14,17),(17,19),(19,21),(9,13),(13,16),(16,18),(18,20))
 a=torch.tensor([x[0] for x in edges],device=j.device);b=torch.tensor([x[1] for x in edges],device=j.device)
 bone=(j[:,a]-j[:,b]).norm(dim=-1);bonevar=float(bone.std(dim=0).mean())
 nll,cov=sticking_velocity_nll(j,b6sup,length)
 states=b6sup['contact_states'];
 if torch.is_tensor(states):states=states.detach().cpu().numpy()
 stick_frames=int(np.isin(np.asarray(states)[:,:length],[1,3,5]).sum());cover=stick_frames/(2*length)
 episodes=transitions=0;speed_sums=0.
 for side,ankle,toe in ((0,7,10),(1,8,11)):
  for support,start,end in coherent_sticking_episodes(states[side],b6sup['support_heights'][side],length):
   n=end-start-1
   if n<=0:continue
   transitions+=n;episodes+=1
   # Use the sampled posterior support point's geometry for the B6 displacement speed.
   # This function has already included the calibrated ankle-to-toe interpolation.
   from experiments.root_detached_physical_supervision.objective import support_point_positions
   geom=torch.as_tensor(b6sup['geometry'],device=j.device,dtype=j.dtype).reshape(2,6)
   pp=support_point_positions(j[None,:length,ankle],j[None,:length,toe],geom[side:side+1]).squeeze(0)
   speed_sums+=float(torch.diff(pp[start:end,support][:,(0,2)],dim=0).norm(dim=-1).sum()*FPS)
 b6speed=speed_sums/max(transitions,1)
 return {'root_travel_m':roottravel,'root_speed_mean_m_s':rootspeed,'mean_joint_speed_m_s':mean_joint_speed,
 'mean_joint_acceleration_m_s2':mean_acc,'near_ground_foot_speed_m_s':near_speed,
 'near_ground_foot_fraction':float(near.float().mean()),'near_ground_lag4_displacement_m':drift,
 'swing_foot_speed_m_s':swing_speed,'swing_foot_fraction':float((~near).float().mean()),
 'ground_penetration_depth_m':pen,'foot_high_frequency_acceleration_rms_m_s2':jitter,
 'pose_amplitude_m':poseamp,'bone_length_temporal_variation_m':bonevar,
 'b6_contact_frame_coverage':cover,'b6_sticking_episodes':episodes,'b6_sticking_transitions':transitions,
 'b6_sticking_speed_m_s':b6speed,'b6_sticking_nll_nats':float(nll.detach())}

@torch.no_grad()
def generate_native_selected(model,captions,m_lens,mar,cfg,temperature=1.):
 """Native MARDM MAR/DDPM loop with the cfg=1 mask selector shape bug bypassed."""
 device=next(model.parameters()).device;b=len(m_lens);l=int(m_lens.max());d=model.ae_dim
 cond=model.encode_text(captions);padding=~lengths_to_mask(m_lens,l)
 lat=torch.where(padding.unsqueeze(-1),torch.zeros(b,l,d,device=device),model.mask_latent.repeat(b,l,1))
 schedule=torch.where(padding,1e5,torch.rand_like(padding,dtype=torch.float))
 for timestep in torch.linspace(0,1,mar,device=device):
  probability=cosine_schedule(timestep);nmasked=torch.round(probability*m_lens).clamp(min=1)
  order=schedule.argsort(dim=1);rank=order.argsort(dim=1);mask=rank<nmasked.unsqueeze(-1)
  lat=torch.where(mask.unsqueeze(-1),model.mask_latent.repeat(b,l,1),lat)
  conditional=model.forward(lat,cond,padding,force_mask=False)
  if cfg!=1.:
   unconditional=model.forward(lat,cond,padding,force_mask=True)
   selected=torch.cat([conditional,unconditional],dim=0)[torch.cat([mask,mask],dim=0)]
   update=model.DiffMLPs.sample(selected,temperature,cfg);update,_=update.chunk(2,dim=0)
  else:
   selected=conditional[mask]
   update=model.DiffMLPs.sample(selected,temperature,cfg)
  lat[mask]=update
  schedule=schedule.masked_fill(~mask,1e5)
 lat=torch.where(padding.unsqueeze(-1),torch.zeros_like(lat),lat)
 return lat.permute(0,2,1)


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--batch-size',type=int,default=32)
 ap.add_argument('--output',type=Path,default=ROOT/'experiments/separated_velocity_supervision/results/p3')
 ap.add_argument('--seeds',nargs='+',type=int,default=[712046,712047]);ap.add_argument('--limit-heldout',type=int,default=0)
 ap.add_argument('--b6',type=Path,default=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt'))
 ap.add_argument('--evaluator-root',type=Path,default=Path('/disk1/jaehoon/MARDM/checkpoints'))
 args=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required; refusing CPU fallback')
 device=torch.device(args.device);torch.cuda.set_device(device);torch.set_num_threads(2)
 panel=np.load(PANEL,allow_pickle=False);motions=panel['normalized_motions'].astype(np.float32);lengths=panel['lengths'].astype(np.int32);captions=panel['captions'].astype(str);keys=panel['loader_keys'].astype(str);splits=split_clusters(keys)
 cal_ids=np.asarray([i for i,s in enumerate(splits) if s=='calibration'],int);held_ids=np.asarray([i for i,s in enumerate(splits) if s=='heldout'],int)
 if args.limit_heldout:held_ids=held_ids[:args.limit_heldout]
 mean=torch.as_tensor(np.load(DATA_ROOT/'Mean.npy').astype(np.float32),device=device);std=torch.as_tensor(np.load(DATA_ROOT/'Std.npy').astype(np.float32),device=device)
 aeck=torch.load(AE_CKPT,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(aeck['ae'],strict=True);ae.to(device).eval().requires_grad_(False);del aeck
 cp=torch.load(BASE_CKPT,map_location='cpu',weights_only=False);model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',use_kl=False,contact_conditioning=False).to(device);model.load_state_dict(cp['ema_mardm'],strict=False);del cp
 b6=load_b6_model(device,checkpoint=args.b6).eval().requires_grad_(False)
 model.eval();model.clip_model.eval();model.requires_grad_(True);model.clip_model.requires_grad_(False)
 x=torch.as_tensor(motions,device=device);lens=torch.as_tensor(lengths,device=device,dtype=torch.long)
 with torch.no_grad():
  zref=ae.encode(x).permute(0,2,1).contiguous().float();valid=torch.arange(zref.shape[1],device=device)[None]<(lens//4)[:,None];zref=torch.where(valid[...,None],zref,torch.zeros_like(zref));txt=model.encode_text(list(captions));physical=x*std+mean
  physical=torch.where(torch.arange(196,device=device)[None,:,None]<lens[:,None,None],physical,torch.zeros_like(physical));ref_joints=recover_from_ric_torch(physical)
 noise,_,valid=seed_noise(zref,lengths,device)
 supervision=[]
 for i,n in enumerate(lengths):
  with torch.random.fork_rng(devices=[device.index]):
   torch.manual_seed(8137+i*7919);supervision.append(sample_support_height_posterior(ref_joints[i,:int(n)].detach().cpu().numpy(),b6))
 # Recompute the exact single calibration step used in P2; only calibration rows enter its gradients.
 cal_query=deterministic_query((lengths//4)[cal_ids],zref.shape[1],'partial_50',device);ids=torch.as_tensor(cal_ids,device=device);zb=zref[ids];vb=valid[ids];inp=zb.clone();inp[cal_query]=model.mask_latent.reshape(1,512)
 rng_for_intervention=rng_state();model.train();model.clip_model.eval();torch.manual_seed(271214);torch.cuda.manual_seed_all(271214)
 cond=model.forward(inp,txt[ids],~vb,force_mask=False);sid,pos=torch.nonzero(cal_query,as_tuple=True);target=zb[sid,pos];eps=noise[0,ids[sid],pos];t=torch.zeros(len(pos),device=device,dtype=torch.long);xt=model.DiffMLPs.train_diffusion.q_sample(target,t,noise=eps);pred=model.DiffMLPs.net(xt,t,cond[sid,pos]);native=(pred-eps).square().mean();x0=model.DiffMLPs.train_diffusion._predict_xstart_from_eps(xt,t,pred)
 zhat=zb.clone().reshape(-1,512);zhat.index_copy_(0,sid*zref.shape[1]+pos,x0);zhat=zhat.view_as(zb);decoded=ae.decode(zhat.permute(0,2,1))*std+mean;joints=recover_from_ric_torch(decoded);ploss,_=objective_vectors(joints,ref_joints[ids],lens[ids])
 params,base,buffers=capture_base(model);g0=cpu_grads(torch.autograd.grad(native,[p for _,p in params],retain_graph=True,allow_unused=True));gphys={}
 names=list(ploss)
 for ii,name in enumerate(names):gphys[name]=cpu_grads(torch.autograd.grad(ploss[name].mean(),[p for _,p in params],retain_graph=ii<len(names)-1,allow_unused=True))
 restore_rng(rng_for_intervention);model.eval();model.clip_model.eval();lam=.1*grad_norm(g0)/max(grad_norm(gphys['B_world_foot']),1e-30)
 d0,ri0=run_adam_step(model,params,base,buffers,g0,device);deltas={'A_native_adamw':d0};restore_checks={'A_native_adamw':ri0}
 for name in ('B_world_foot','E_root_plus_relative_foot','F_hybrid_foot'):
  combo=[None if a is None and b is None else (a if b is None else lam*b if a is None else a+lam*b) for a,b in zip(g0,gphys[name])]
  d1,ri=run_adam_step(model,params,base,buffers,combo,device);deltas[name+'_actual_combined_adamw']=d1;restore_checks[name]=ri
 # Preload the official held-out evaluator for CLIP alignment and R-precision.
 ev=build_evaluators(67,'t2m',512,512,300,len(POS_enumerator),512,512,1024,str(args.evaluator_root),device)
 clip_model=ev[3].to(device).eval();evalmean=torch.as_tensor(np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32),device=device);evalstd=torch.as_tensor(np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32),device=device)
 variants=['A_native_adamw','B_world_foot_actual_combined_adamw','E_root_plus_relative_foot_actual_combined_adamw','F_hybrid_foot_actual_combined_adamw']
 conditions=[(mar,cfg) for mar in (1,18) for cfg in (1.,4.5)]
 held_caps=captions[held_ids].tolist();held_lengths=lengths[held_ids];hlens=torch.as_tensor(held_lengths//4,device=device,dtype=torch.long)
 summary_rows=[]; arrays=np.zeros((len(variants),len(args.seeds),len(conditions),len(held_ids),196,22,3),dtype=np.float32);motion_embs={}
 for ai,variant in enumerate(variants):
  delta=deltas['A_native_adamw'] if ai==0 else deltas[variant.replace('_actual_combined_adamw','')+'_actual_combined_adamw']
  restore_model(model,params,base,buffers)
  with torch.no_grad():
   for n,p in params:p.add_(delta[n].to(device=device,dtype=p.dtype))
  model.eval();model.clip_model.eval()
  for si,seed in enumerate(args.seeds):
   for ci,(mar,cfg) in enumerate(conditions):
    all_features=[];all_joints=[]
    for st in range(0,len(held_ids),args.batch_size):
     en=min(st+args.batch_size,len(held_ids));nlat=hlens[st:en]
     generation_seed=int(seed+st*100003)
     torch.manual_seed(generation_seed);torch.cuda.manual_seed_all(generation_seed);np.random.seed(generation_seed);random.seed(generation_seed)
     lat=generate_native_selected(model,held_caps[st:en],nlat,mar,cfg,temperature=1.)
     f=ae.decode(lat)*1.0
     # AE decoder returns training-normalized features; recover physical joints,
     # then convert to official evaluator normalization and pad to the panel width.
     fphys=f*std+mean;jj=recover_from_ric_torch(fphys)
     feval=(fphys-evalmean)/evalstd
     if feval.shape[1]<196:feval=torch.nn.functional.pad(feval,(0,0,0,196-feval.shape[1]))
     fmask=torch.arange(196,device=device)[None,:,None]<torch.as_tensor(held_lengths[st:en],device=device)[:,None,None]
     feval=torch.where(fmask,feval,torch.zeros_like(feval))
     jpad=torch.zeros((en-st,196,22,3),device=device,dtype=jj.dtype);jpad[:,:min(196,jj.shape[1])]=jj[:,:min(196,jj.shape[1])]
     all_features.append(feval);all_joints.append(jpad)
    features=torch.cat(all_features,0);joint=torch.cat(all_joints,0)
    # Pad arrays to the 196-frame panel for exact aligned offline loading.
    outj=np.zeros((len(held_ids),196,22,3),dtype=np.float32)
    for bi,n in enumerate(held_lengths):outj[bi,:min(int(n),joint.shape[1])]=joint[bi,:min(int(n),joint.shape[1])].detach().cpu().numpy()
    arrays[ai,si,ci]=outj
    # Convert generated physical features to official evaluation normalization for MotionCLIP.
    evmotion=features
    eval_lens=torch.as_tensor(np.minimum(held_lengths,features.shape[1]),device=device,dtype=torch.long)
    with torch.no_grad():
     et=clip_model.encode_text(held_caps);em=clip_model.encode_motion(evmotion,eval_lens);et=et/et.norm(dim=1,keepdim=True);em=em/em.norm(dim=1,keepdim=True);sim=em@et.T
    top=sim.topk(k=min(3,len(held_ids)),dim=1).indices
    r1=float((top[:,0]==torch.arange(len(held_ids),device=device)).float().mean());r3=float((top==torch.arange(len(held_ids),device=device)[:,None]).any(1).float().mean());clipdiag=sim.diag().detach().cpu().numpy()
    for bi,gi in enumerate(held_ids):
     n=min(int(held_lengths[bi]),joint.shape[1]);b6_seed=int(seed+ci*2000003+int(gi)*1009)
     with torch.random.fork_rng(devices=[device.index]):
      torch.manual_seed(b6_seed);sup=sample_support_height_posterior(joint[bi,:n].detach().cpu().numpy(),b6)
     mets=generation_metrics(joint[bi],n,sup,ref_joints[gi])
     summary_rows.append({'motion_index':int(gi),'loader_key':str(keys[gi]),'source_cluster':source_cluster(keys[gi]),'split':'heldout',
        'variant':variant,'seed':int(seed),'generation_rng_seed':int(seed+((bi//args.batch_size)*100003)),'b6_path_seed':b6_seed,
        'mar':mar,'cfg':cfg,'temperature':1.,'clip_alignment':float(clipdiag[bi]),
        'r_precision_top1_batch':r1,'r_precision_top3_batch':r3,**mets})
    print(json.dumps({'event':'generation_condition_complete','variant':variant,'seed':seed,'mar':mar,'cfg':cfg,'motions':len(held_ids)}),flush=True)
  restore_model(model,params,base,buffers)
 args.output.mkdir(parents=True,exist_ok=True)
 with (args.output/'per_motion_generation.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summary_rows[0]),lineterminator='\n');w.writeheader();w.writerows(summary_rows)
 np.savez_compressed(args.output/'generated_world_joints.npz',joints_m=arrays,motion_indices=held_ids,source_keys=keys[held_ids],lengths=held_lengths,seeds=np.asarray(args.seeds),conditions=np.asarray(conditions),variants=np.asarray(variants))
 m={'device':torch.cuda.get_device_name(device),'checkpoint_sha256':sha256(BASE_CKPT),'ae_sha256':sha256(AE_CKPT),'b6_sha256':sha256(args.b6),'panel_sha256':sha256(PANEL),
    'evaluator_checkpoint_root':str(args.evaluator_root),'panel_count':len(held_ids),'heldout_source_clusters':sorted({source_cluster(keys[i]) for i in held_ids}),
    'training_update':'one reversible actual AdamW step; calibration motions only; native eps + equal-component B/E/F objective; no persistent training',
    'update_lambda':lam,'optimizer':{'lr':LR,'weight_decay':WEIGHT_DECAY,'betas':BETAS,'eps':EPS,'moments':'fresh identical zero moments'},
    'generation':{'mar':[1,18],'cfg':[1.,4.5],'temperature':1.,'seeds':args.seeds,'matched_randomness':'per-batch seed = base seed + batch_start*100003, identical across arms and conditions'},
    'metrics':'B6 contact paths re-inferred independently for each generated output; B6 sticking NLL/speed and coverage are separate from B6-independent geometry/temporal metrics; CLIP alignment and within-panel R-precision use frozen official evaluator',
    'sampler_note':'Local parity implementation of the repository MARDM.generate loop. Repository forward_with_CFG duplicates the mask selector for cfg=1 and raises a tensor-size error; this path uses the same MAR cosine schedule, masks, native DiffMLPs.sample, CFG mixing and temperature 1, selecting conditional outputs directly at cfg=1.',
    'restoration_checks':restore_checks,'csv_rows':len(summary_rows),'array_shape':list(arrays.shape),'limitations':'Small 30-source-cluster screen; FID and diversity benchmark claims are not supported. Generated motions are not framewise compared to paired recorded trajectories.'}
 (args.output/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
 print(json.dumps({'complete':True,'rows':len(summary_rows),'array_shape':list(arrays.shape),'output':str(args.output)},indent=2),flush=True)
if __name__=='__main__':main()
