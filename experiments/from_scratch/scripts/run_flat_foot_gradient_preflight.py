#!/usr/bin/env python3
"""Shared-graph B/C/F gradient preflight for flat-foot mask expansion; no updates/training."""
import copy,importlib.util,json,random,sys,hashlib
from pathlib import Path
import numpy as np,torch
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace');sys.path.insert(0,str(ROOT));sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from original_raw_B6_source.inference import load_model as load_b6_model
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.endpoint_reconstruction import EndpointPhysicalObjective,infer_coherent_b6_supervision,recover_from_ric_torch
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import infer_coherent_paths_and_points,coherent_episodes_for_states
from utils.datasets import Text2MotionDataset
from experiments.from_scratch.scripts.run_phase9_preflight import true_source_id
DATA=Path('/disk4/jaehoon/HumanML3D');AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar');CKPT=Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar');B6_PATH='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt';UI_PATH='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py';OUT=ROOT/'experiments/from_scratch/diagnostics/flat_foot_sliding';SIGMA_VEL=7.743428307878377e-7;TOL=.020

def get_ui():
 sp=importlib.util.spec_from_file_location('ui_flat_grad',UI_PATH);ui=importlib.util.module_from_spec(sp);sys.modules[sp.name]=ui;sp.loader.exec_module(ui);return ui

def append_added(sup,joints,b6,ui,cfg,seed,mode):
 st,lv,geom,pts=infer_coherent_paths_and_points(b6,ui,joints,cfg,seed=seed)
 levels=np.asarray(ui.candidate_levels(ui.foot_potentials(b6,joints,samples=1,seed=seed)['mean_points'],cfg)[0])
 for side,key in [(0,'episodes_left'),(1,'episodes_right')]:
  same=lv[side,1:]==lv[side,:-1];T=len(joints);s0=np.zeros(T-1,bool)
  base=sup[key]
  for lm,a,e in base:
   if e-a>1:s0[a:e-1]=True
  floor=levels[lv[side]];full=np.all(np.abs(pts[:,side,:,1]-floor[:,None])<=TOL,axis=-1)
  extra=full[1:]&full[:-1]&same&~s0
  if mode=='S1_state':extra=(st[side,1:]==2)&(st[side,:-1]==2)&same&~s0
  elif mode=='S2':
   # Replace S0 episodes with all coherent grounded transitions, preserving
   # the existing PAD versus TOE_TIP active-point convention.
   pass
  # Runs of extra PAD transitions become independent PAD episodes; they are disjoint from S0 by construction.
  d=np.diff(np.r_[False,extra,False].astype(np.int8))
  for a,b in zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)):
   if b>a:sup[key].append((1,int(a),int(b+1)))
 return sup

def cosine(a,b):return float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-30))
def vnorm(xs):return torch.sqrt(sum((x.float().square().sum() for x in xs),torch.zeros(())))
def dot(xs,ys):return sum((x.float().mul(y.float()).sum() for x,y in zip(xs,ys)),torch.zeros(()))
def main():
 torch.set_num_threads(4);dev=torch.device('cuda:0');torch.cuda.set_device(0)
 # Recreate Phase9's exact 1024-source fit selection and deterministic first-16 sampled examples.
 mean,std=np.load(DATA/'Mean.npy'),np.load(DATA/'Std.npy');mean_t=torch.from_numpy(mean).float();std_t=torch.from_numpy(std).float()
 random.seed(3407);np.random.seed(3407);torch.manual_seed(3407)
 ds=Text2MotionDataset(mean,std,str(DATA/'train.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
 ids=sorted({true_source_id(n) for n in ds.name_list});perm=np.random.default_rng(3407).permutation(len(ids));fit={ids[i] for i in perm[:1024]};fit_idx=[i for i,n in enumerate(ds.name_list) if true_source_id(n) in fit][:1024]
 batch=[ds[i] for i in fit_idx[:16]];captions=[x[0] for x in batch];motion=torch.from_numpy(np.stack([x[1] for x in batch])).float().to(dev);lengths=torch.tensor([int(x[2]) for x in batch],device=dev);m_lens=lengths//4
 ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval().to(dev);ae.requires_grad_(False)
 with torch.no_grad(): latents=ae.encode(motion)
 spec=importlib.util.spec_from_file_location('ui_flat_grad2',UI_PATH);ui=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ui;spec.loader.exec_module(ui);b6=load_b6_model('cuda:0',checkpoint=B6_PATH).eval();b6.requires_grad_(False);cfg=ui.Config(name='flat_grad',arm='unrestricted')
 # Fixed coherent clean-reference supervision; first 8 sequences are endpoint samples.
 sups0=[];joints=[]
 for i in range(16):
  L=int(lengths[i]);j=recover_from_ric_torch(motion[i:i+1,:L]*std_t.to(dev)+mean_t.to(dev)).squeeze(0).detach().cpu().numpy();joints.append(j)
  sup=infer_coherent_b6_supervision(b6,ui,j,cfg,seed=10000+i);sups0.append(sup)
 sups={name:copy.deepcopy(sups0) for name in ('S0','S1','S1_state','S2')}
 for i in range(16):
  for name in ('S1','S1_state'):sups[name][i]=append_added(sups[name][i],joints[i],b6,ui,cfg,10000+i,name)
  st,lv,geom,pts=infer_coherent_paths_and_points(b6,ui,joints[i],cfg,seed=10000+i)
  sups['S2'][i]=copy.deepcopy(sups0[i])
  for side,key in [(0,'episodes_left'),(1,'episodes_right')]:
   episodes=coherent_episodes_for_states(st[side],lv[side],{1,2,3,4},{5,6})
   sups['S2'][i][key]=episodes
 # Stratified 8 endpoint / 8 intermediate timesteps, reused exactly across all arms.
 T=int(MARDM_models['MARDM-DDPM-Z0'](ae_dim=512,cond_mode='text').DiffMLPs.train_diffusion.num_timesteps) if False else 1000
 ck=torch.load(CKPT,map_location='cpu',weights_only=False);assert int(ck['total_it'])==101000
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(dev).eval();model.load_state_dict(ck['mardm'],strict=False)
 opt_state=ck['opt_mardm'];del ck
 T=model.DiffMLPs.train_diffusion.num_timesteps
 t_seq=torch.empty(16,dtype=torch.long,device=dev);t_seq[:8]=0;torch.manual_seed(61044);torch.cuda.manual_seed_all(61044);t_seq[8:]=torch.randint(1,T,(8,),device=dev)
 t_probs=torch.full((T,),.5/(T-1),device=dev);t_probs[0]=.5
 gvlb=None;res={};base_params=[p for p in model.parameters() if p.requires_grad]
 for name in ('B','S0','S1','S1_state','S2'):
  mode='B' if name=='B' else 'C';obj=EndpointPhysicalObjective(model,ae=ae,train_mean=mean_t.to(dev),train_std=std_t.to(dev),mode=mode,sigma_vel_sq=SIGMA_VEL,endpoint_subset_size=8,norm_scale=10240.,vel_duration_mode='pooled').to(dev)
  # Objective's stochastic mask/noise/text dropout streams match across every arm.
  torch.manual_seed(7991);torch.cuda.manual_seed_all(7991)
  sup_batch=None if name=='B' else sups[name]
  loss,info=obj(latents,captions,m_lens,supervision=sup_batch,t_seq=t_seq,timestep_probs=t_probs)
  grads=torch.autograd.grad(loss,base_params,allow_unused=True)
  grads=[torch.zeros_like(p) if g is None else g.detach() for p,g in zip(base_params,grads)]
  if name=='B':gvlb=grads;total_norm=vnorm(grads)
  gnorm=vnorm(grads)
  if name!='B':
   pg=[g-b for g,b in zip(grads,gvlb)];pn=vnorm(pg);dotvb=dot(pg,gvlb);cos=dotvb/(pn*total_norm).clamp_min(1e-30)
   res[name]={'total_grad_norm':float(gnorm),'physical_grad_norm':float(pn),'vlb_grad_norm':float(total_norm),'total_grad_cosine_with_vlb':float(dot(grads,gvlb)/(gnorm*total_norm).clamp_min(1e-30)),
    'physical_grad_cosine_with_vlb':float(cos),'physical_to_vlb_norm_ratio':float(pn/total_norm.clamp_min(1e-30)),'physical_nats':float(info['phys_nats']),'vlb_nats':float(info['vlb_nats']),
    'supervised_episode_counts':{side:len(sups[name][i][side]) for side in ('episodes_left','episodes_right') for i in []}}
   res[name]['supervised_episode_count_total']=int(sum(len(sups[name][i][side]) for i in range(8) for side in ('episodes_left','episodes_right')))
  else:res[name]={'total_grad_norm':float(gnorm),'vlb_grad_norm':float(gnorm),'vlb_nats':float(info['vlb_nats']),'physical_nats':0.0}
  del grads,loss,obj;torch.cuda.empty_cache()
 # Compare physical-gradient deltas, VLB alignment, optimizer update norms using checkpoint's stored AdamW state.
 for name in ('S0','S1','S1_state','S2'):
  pass
 h=hashlib.sha256();h.update(motion[:,::4,::8].detach().cpu().numpy().tobytes());h.update('\0'.join(captions).encode());h.update(lengths.cpu().numpy().tobytes())
 output={'checkpoint':str(CKPT),'total_it':101000,'model_weights':'raw Arm C model; frozen AE/B6','device':torch.cuda.get_device_name(0),'batch_size':16,'endpoint_sequences':8,'timestep_sampling':'8 endpoint + 8 uniform non-endpoint, stratified MC probabilities matched across arms','sigma_vel_sq':SIGMA_VEL,'geometry_tolerance_mm':20,'mask_definition':'S0 coherent B6 stick; S1 adds all-three-point geometry at both transition endpoints with same level and PAD velocity; S1_state adds coherent FLAT_SLIDE; S2 adds all same-level contact transitions at active PAD/TIP','input_sha256':h.hexdigest(),'masks':{k:res[k] for k in ('S0','S1','S1_state','S2')},'B':res['B'],'optimizer_update_magnitudes':'Not calculated in this shared-graph gradient preflight; no optimizer steps or checkpoint writes were performed.','interpretation_limit':'Gradients characterize a matched reconstruction endpoint batch only; they do not establish generation benefit.'}
 (OUT/'gradient_preflight.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n');print('saved shared graph gradients',flush=True)
if __name__=='__main__':main()
