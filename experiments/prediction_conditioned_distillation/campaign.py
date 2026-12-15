#!/usr/bin/env python3
"""Sustained native / teacher / prediction-conditioned physical distillation.

Train-split examples only build targets. Validation IDs are disjoint. Arm C
uses the existing smooth fixed-intent support projection on coherent teacher
x0 estimates and retains infeasible examples as explicit no-ops.
"""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data._utils.collate import default_collate

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery'),str(ROOT/'experiments/comprehensive_physical_failure_audit')]
from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from utils.datasets import Text2MotionDataset
from train_contact_arms import make_state,is_conditioning_head,is_trainable_contact
from physmard_prediction_conditioned_transfer import project
from latent_trust_region import speed
from utils.motion_process import recover_from_ric

P0=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt')
INIT=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
P3=Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
DATA=Path('/disk4/jaehoon/HumanML3D')

def capture_rng(device): return dict(py=random.getstate(),np=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device))
def restore_rng(s,device): random.setstate(s['py']);np.random.set_state(s['np']);torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state(s['cuda'],device)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
def scalar(x):return float(x.detach().float().cpu()) if torch.is_tensor(x) else float(x)
def unpack_prediction(details,latent_bld):
 b,l,d=latent_bld.shape;idx=details['sequence_mask'].reshape(-1).nonzero(as_tuple=True)[0];n=idx.numel()
 return latent_bld.reshape(b*l,d).clone().index_copy(0,idx,details['predicted_tokens'][:n]).reshape(b,l,d)
def replicas(details):
 n=int(details['num_selected']);q=int(details['predicted_tokens'].shape[0])
 if q%n:raise RuntimeError(f'prediction replica mismatch {q}/{n}')
 return q//n
def model_state(p0,init):
 m=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,
     contact_attention_mode='aligned_local',physics_weighting='uniform',physics_mask='full',physics_ddim_steps=0,c_pidm=1.,use_penetration=False)
 miss=m.load_state_dict(make_state(init,'ema_raw_conditioner'),strict=False)
 bad=[k for k in miss.missing_keys if not k.startswith('clip_model.') and 'ordered_state_projection.' not in k]
 if bad or miss.unexpected_keys:raise RuntimeError(f'base initializer mismatch {bad} {miss.unexpected_keys}')
 inc=m.load_state_dict(p0['ema_contact'],strict=False)
 if inc.unexpected_keys:raise RuntimeError(f'P0 contact state mismatch {inc.unexpected_keys[:4]}')
 return m
def make_details(model,z,caps,tokens,g,s):
 # MARDM.forward_loss accepts AE layout [B, latent_channels, tokens].
 try:
  return MARDM.forward_loss(model,z,caps,tokens,return_details=True,geometry=g,contact_states=s,
      conditioning_demanding_probability=.25)
 except ValueError as exc:
  # A valid nonempty sequence always has at least one selected token. If an
  # upstream stochastic mask draw yields none, consume a fresh matched draw.
  if 'No valid masked tokens selected' not in str(exc):raise
  if torch.any(tokens<=0):raise RuntimeError(f'zero-token training/example context: {tokens.detach().cpu().tolist()}') from exc
  global MASK_RETRIES
  MASK_RETRIES+=1
  return MARDM.forward_loss(model,z,caps,tokens,return_details=True,geometry=g,contact_states=s,
      conditioning_demanding_probability=.25)
@torch.no_grad()
def corrected_target(details,z,mask,states,geometry,ae,lengths,mean,std):
 base=unpack_prediction(details,z).detach();coherent=torch.where(mask.unsqueeze(-1),base,z)
 corrected=[];infos=[]
 for i in range(z.shape[0]):
  q,info=project(ae,coherent[i:i+1],mask[i],states[i].detach().cpu().numpy(),geometry[i].detach().cpu().numpy(),int(lengths[i]),mean,std)
  corrected.append(q[0].detach());infos.append(info)
 target=torch.stack(corrected);delta=(target-base)[mask]
 n=int(details['num_selected'])
 if delta.shape[0]!=n:raise RuntimeError('oracle correction/token ordering mismatch')
 return details['predicted_tokens'].detach()+delta.repeat(replicas(details),1),infos,base,target
def make_teacher_student(teacher,student,z,caps,tokens,g,s,device):
 rng=capture_rng(device);teacher.train();student.train()
 with torch.no_grad():td=make_details(teacher,z,caps,tokens,g,s)
 end=capture_rng(device);restore_rng(rng,device);sd=make_details(student,z,caps,tokens,g,s)
 restore_rng(capture_rng(device),device)
 if not torch.equal(td['sequence_mask'],sd['sequence_mask']):raise RuntimeError('teacher/student stochastic context mismatch')
 return td,sd,rng,end
def make_records(items,caps,lens,ids,teacher,ae,p3,mean,std,device,seed):
 torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);np.random.seed(seed)
 x=items.to(device=device,dtype=torch.float32);lens=lens.to(device).long();tokens=lens//4
 with torch.no_grad():z=ae.encode(x);cond=teacher.encode_text(caps);g,s=p3.sample(x,lens,cond,mean,std)
 rng=capture_rng(device);teacher.train()
 with torch.no_grad():d=make_details(teacher,z,caps,tokens,g,s)
 z_bld=z.permute(0,2,1);base=unpack_prediction(d,z_bld).detach();mask=d['sequence_mask'];coherent=torch.where(mask.unsqueeze(-1),base,z_bld)
 cor=[];infos=[]
 with torch.no_grad():
  for i in range(len(x)):
   q,info=project(ae,coherent[i:i+1],mask[i],s[i].detach().cpu().numpy(),g[i].cpu().numpy(),int(lens[i]),mean,std);cor.append(q[0]);infos.append(info)
 return dict(items=x.detach().cpu(),captions=list(caps),lengths=lens.detach().cpu(),ids=list(ids),z=z.detach().cpu(),geometry=g.detach().cpu(),states=s.detach().cpu(),mask=mask.detach().cpu(),base=base.detach().cpu(),target=torch.stack(cor).detach().cpu(),rng=rng,infos=infos)
def grad_norm(gs,ps):return math.sqrt(sum(float((torch.zeros_like(p) if g is None else g).detach().float().square().sum().cpu()) for p,g in zip(ps,gs)))
def evaluate(model,records,ae,mean,std,device,label):
 saved=capture_rng(device);oldmode=model.training;model.train()
 z=records['z'].to(device);g=records['geometry'].to(device);s=records['states'].to(device);lens=records['lengths'].to(device);mask=records['mask'].to(device)
 restore_rng(records['rng'],device)
 z_bld=z.permute(0,2,1);d=make_details(model,z,records['captions'],lens//4,g,s);pred=unpack_prediction(d,z_bld).detach()
 rows=[]
 with torch.no_grad():
  for i in range(len(records['ids'])):
   mm=mask[i];base=records['base'][i].to(device);target=records['target'][i].to(device);delta=(target-base)[mm];actual=(pred[i]-base)[mm]
   den=float(delta.square().sum());rec=float(1-(delta-actual).square().sum()/den) if den>1e-12 else float('nan')
   full=torch.where(mm[:,None],pred[i],z_bld[i]);dec=ae.decode(full[None].permute(0,2,1)).float()
   if dec.shape[-1]!=67 and dec.shape[1]==67:dec=dec.transpose(1,2)
   world=recover_from_ric(dec*std[None,None]+mean[None,None],22)[0].cpu().numpy()
   bdec=ae.decode(base[None].permute(0,2,1)).float()
   if bdec.shape[-1]!=67 and bdec.shape[1]==67:bdec=bdec.transpose(1,2)
   bw=recover_from_ric(bdec*std[None,None]+mean[None,None],22)[0].cpu().numpy();n=int(lens[i]);gg=records['geometry'][i].numpy().reshape(2,6);ss=records['states'][i].numpy()
   info=records['infos'][i];non=[j for j in range(22) if j not in (4,5,7,8,10,11)]
   rows.append(dict(id=records['ids'][i],arm=label,length=n,feasible=int(info.get('alpha',0)>0),oracle_alpha=info.get('alpha',0),oracle_speed_gain_mps=info.get('speed_gain',0),target_latent_norm=float(delta.norm()),prediction_recovery=rec,
      baseline_support_speed_mps=info.get('speed_before',float('nan')),candidate_support_speed_mps=speed(world[:n],ss,gg,n),root_response_rmse_m=float(np.sqrt(np.mean((world[:n,0]-bw[:n,0])**2))),noncontact_response_rmse_m=float(np.sqrt(np.mean((world[:n,non]-bw[:n,non])**2))),native_loss=scalar(d['loss'])))
 model.train(oldmode);restore_rng(saved,device);return rows
def save_checkpoint(out,step,arm,model,ema,opt,names,meta,history,order,cursor,ordergen,device):
 state=model.state_dict();raw={n:state[n].detach().cpu().half().clone() for n in names}
 payload=dict(step=step,arm=arm,raw=raw,ema={n:ema[n].detach().cpu().half().clone() for n in names},optimizer=opt.state_dict(),trainable_names=names,metadata=meta,history=history,order=order,cursor=cursor,order_rng=ordergen.get_state(),rng=capture_rng(device))
 p=out/f'checkpoint_{step:06d}.pt';tmp=p.with_suffix('.pt.tmp');torch.save(payload,tmp);tmp.replace(p)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['A','B','C'],required=True);ap.add_argument('--device',required=True);ap.add_argument('--output',required=True);ap.add_argument('--updates',type=int,default=1000);ap.add_argument('--batch-size',type=int,default=2);ap.add_argument('--seed',type=int,default=2026121601);ap.add_argument('--distill-weight',type=float,default=.05);ap.add_argument('--calibrate-only',action='store_true');ap.add_argument('--resume',default=None);ap.add_argument('--val-motions',type=int,default=8);a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError(f'CUDA required, requested {dev}, available={torch.cuda.is_available()}')
 torch.cuda.set_device(dev);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True;random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);mn_np=np.load(DATA/'Mean.npy').astype('f');sd_np=np.load(DATA/'Std.npy').astype('f');mn=torch.tensor(mn_np,device=dev);sd=torch.tensor(sd_np,device=dev)
 trainset=Text2MotionDataset(mn_np,sd_np,str(DATA/'train.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
 valset=Text2MotionDataset(mn_np,sd_np,str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
 p0=torch.load(P0,map_location='cpu',weights_only=False);init=torch.load(INIT,map_location='cpu',weights_only=False);model=model_state(p0,init).to(dev);del init
 teacher=copy.deepcopy(model).to(dev).eval().requires_grad_(False)
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True);ae.eval().requires_grad_(False)
 p3=P3PosteriorConditioner(P3,ROOT/'configs/physmard_p3_scheme2_adaptation.json',dev)
 chosen=[]
 for n,p in model.named_parameters():
  yes=is_trainable_contact(n) or is_conditioning_head(n) or n.startswith('DiffMLPs.net.')
  p.requires_grad_(yes)
  if yes:chosen.append((n,p))
 names=[n for n,p in chosen];params=[p for n,p in chosen]
 global initial_trainable
 initial_trainable={n:p.detach().cpu().float().clone() for n,p in chosen}
 opt=AdamW([{'params':params,'lr':1e-5}],lr=1e-5,betas=(.9,.99),weight_decay=1e-5);ema={n:p.detach().clone() for n,p in chosen}
 ordergen=torch.Generator(device='cpu').manual_seed(a.seed+19);order=torch.randperm(len(trainset),generator=ordergen).tolist();cursor=0;start=0;history=[]
 if a.resume:
  saved=torch.load(a.resume,map_location='cpu',weights_only=False);start=saved['step'];history=saved['history'];order=saved['order'];cursor=saved['cursor'];ordergen.set_state(saved['order_rng']);sdct=model.state_dict()
  for n,v in saved['raw'].items():sdct[n]=v.to(dev,dtype=sdct[n].dtype)
  model.load_state_dict(sdct);opt.load_state_dict(saved['optimizer']);
  for n,v in saved['ema'].items():ema[n].copy_(v.to(dev,dtype=ema[n].dtype))
  restore_rng(saved['rng'],dev)
 meta=dict(arm=a.arm,objective={'A':'native direct-xstart only','B':'native + frozen uncorrected-teacher x0 distillation','C':'native + prediction-conditioned smooth fixed-intent support-oracle target distillation'}[a.arm],initializer=str(P0),p0_sha256=sha(P0),initialization='P0 EMA contact deltas over S2-B EMA backbone; fresh matched AdamW because expanded-subset moments unavailable',ae=str(AE_PATH),ae_sha256=sha(AE_PATH),posterior=str(P3),p3_sha256=p3.checkpoint_sha256,train_split_sha256=sha(DATA/'train.txt'),validation_split_sha256=sha(DATA/'val.txt'),test_accessed=False,seed=a.seed,device=torch.cuda.get_device_name(dev),batch_size=a.batch_size,updates=a.updates,trainable_count=sum(p.numel() for p in params),trainable_groups=['DiffMLPs.net.*','trainable contact pathway','conditioning head'],optimizer='AdamW lr=1e-5, beta=(.9,.99), wd=1e-5 fresh matched',ema_decay=.99,distill_weight=a.distill_weight,teacher='frozen initial P0 EMA model; RNG replay matches mask/timestep/noise/dropout',correction='existing smooth_field rho=20 support-point projection; fixed P3 g,s; correction restricted to masked tokens; accepted alpha criteria retained; no-op examples retained')
 (out/'configuration.json').write_text(json.dumps(meta,indent=2)+'\n')
 rng_train=capture_rng(dev);py_train=random.getstate();np_train=np.random.get_state();cpu_train=torch.get_rng_state()
 vi=np.random.default_rng(a.seed+77).permutation(len(valset))[:a.val_motions].tolist();vb=default_collate([valset[i] for i in vi]);vc,vm,vl=vb;vid=[str(valset.name_list[i]) for i in vi]
 valrec=make_records(vm,vc,vl,vid,teacher,ae,p3,mn,sd,dev,a.seed+771)
 np.savez_compressed(out/'validation_contexts.npz',ids=np.array(vid),captions=np.array(vc),lengths=vl.numpy(),geometry=valrec['geometry'].numpy(),states=valrec['states'].numpy(),mask=valrec['mask'].numpy(),base=valrec['base'].numpy(),target=valrec['target'].numpy(),latent=valrec['z'].numpy())
 restore_rng(rng_train,dev);random.setstate(py_train);np.random.set_state(np_train);torch.set_rng_state(cpu_train)
 if a.calibrate_only:
  if a.arm!='C':raise ValueError('calibration is for C')
  ids=order[:a.batch_size];batch=default_collate([trainset[i] for i in ids]);caps,motion,lens=batch;motion=torch.tensor(motion,device=dev,dtype=torch.float32);lens=torch.tensor(lens,device=dev,dtype=torch.long)
  with torch.no_grad():z=ae.encode(motion);cond=model.encode_text(caps);g,s=p3.sample(motion,lens,cond,mn,sd)
  td,stu,_,_=make_teacher_student(teacher,model,z,caps,lens//4,g,s,dev);at,infos,_,_=corrected_target(td,z.permute(0,2,1),td['sequence_mask'],s,g,ae,lens,mn,sd);aux=(stu['predicted_tokens']-at).square().mean();native=stu['loss']
  ng=torch.autograd.grad(native,params,retain_graph=True,allow_unused=True);ag=torch.autograd.grad(aux,params,retain_graph=True,allow_unused=True);nnorm=grad_norm(ng,params);anorm=grad_norm(ag,params);weight=min(1.,.05*nnorm/max(anorm,1e-12))
  res=dict(native_loss=scalar(native),corrected_distill_mse=scalar(aux),native_grad_norm=nnorm,aux_grad_norm=anorm,aux_to_native_ratio=anorm/max(nnorm,1e-12),distill_weight=weight,weighted_ratio=weight*anorm/max(nnorm,1e-12),feasible=sum(int(i.get('alpha',0)>0) for i in infos),no_op=sum(int(i.get('alpha',0)<=0) for i in infos),ids=[str(trainset.name_list[i]) for i in ids],teacher_student_initial_max_abs=float((td['predicted_tokens']-stu['predicted_tokens']).abs().max().detach()))
  (out/'calibration.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2));return
 start_time=time.time();model.train();teacher.train();teacher.clip_model.eval();model.clip_model.eval();milestones=[100,300,1000]
 if start==0:save_checkpoint(out,0,a.arm,model,ema,opt,names,meta,history,order,cursor,ordergen,dev)
 for step in range(start+1,a.updates+1):
  if cursor+a.batch_size>len(order):order=torch.randperm(len(trainset),generator=ordergen).tolist();cursor=0
  ids=order[cursor:cursor+a.batch_size];cursor+=len(ids);batch=default_collate([trainset[i] for i in ids]);caps,motion,lens=batch;motion=torch.tensor(motion,device=dev,dtype=torch.float32);lens=torch.tensor(lens,device=dev,dtype=torch.long);tok=lens//4
  with torch.no_grad():z=ae.encode(motion);cond=model.encode_text(caps);g,s=p3.sample(motion,lens,cond,mn,sd)
  if a.arm in ('B','C'):
   td,stu,_,_=make_teacher_student(teacher,model,z,caps,tok,g,s,dev)
   if a.arm=='C':target,infos,_,_=corrected_target(td,z.permute(0,2,1),td['sequence_mask'],s,g,ae,lens,mn,sd);feasible=sum(int(q.get('alpha',0)>0) for q in infos);noops=len(infos)-feasible
   else:target=td['predicted_tokens'].detach();feasible=0;noops=0
   native=stu['loss'];aux=(stu['predicted_tokens']-target).square().mean();loss=native+a.distill_weight*aux
  else:
   stu=make_details(model,z,caps,tok,g,s);native=stu['loss'];aux=native.detach()*0;loss=native;feasible=noops=0
  opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(params,float('inf'))
  if not torch.isfinite(loss) or not torch.isfinite(grad):raise FloatingPointError(f'nonfinite at update {step}')
  lr=1e-5*min(1.,step/50.)
  for pg in opt.param_groups:pg['lr']=lr
  opt.step()
  with torch.no_grad():
   for n,p in chosen:ema[n].mul_(.99).add_(p,alpha=.01)
  row=dict(step=step,native_loss=scalar(native),distill_loss=scalar(aux),weighted_distill_loss=scalar(aux)*a.distill_weight,grad_norm=scalar(grad),lr=lr,feasible_target_count=feasible,no_op_target_count=noops,empty_mask_retry_count=MASK_RETRIES,source_ids=[str(trainset.name_list[i]) for i in ids],batch_sha256=hashlib.sha256('|'.join(caps).encode()+motion.detach().cpu().numpy().tobytes()).hexdigest(),elapsed_seconds=time.time()-start_time);history.append(row)
  if step%10==0:print(json.dumps(row),flush=True)
  if step in milestones or step==a.updates:
   save_checkpoint(out,step,a.arm,model,ema,opt,names,meta,history,order,cursor,ordergen,dev)
   # A fixed train-split source panel and the disjoint validation panel track target recovery.
   si=np.random.default_rng(a.seed+500).permutation(len(trainset))[:a.batch_size].tolist();sb=default_collate([trainset[i] for i in si]);sc,sm,sl=sb
   src=make_records(sm,sc,sl,[str(trainset.name_list[i]) for i in si],teacher,ae,p3,mn,sd,dev,a.seed+900+step)
   metrics=[]
   for label in ('raw','ema'):
    if label=='ema':
     backup={n:p.detach().clone() for n,p in chosen}
     with torch.no_grad():
      for n,p in chosen:p.copy_(ema[n])
    model.eval();vr=evaluate(model,valrec,ae,mn,sd,dev,f'{a.arm}_{label}_val');sr=evaluate(model,src,ae,mn,sd,dev,f'{a.arm}_{label}_train_source');metrics+=vr+sr
    if label=='ema':
     with torch.no_grad():
      for n,p in chosen:p.copy_(backup[n])
     del backup
   model.train();teacher.train();teacher.clip_model.eval();model.clip_model.eval()
   f=out/'recovery_per_motion.csv';exists=f.exists()
   with f.open('a',newline='') as q:
    w=csv.DictWriter(q,fieldnames=['step']+list(metrics[0]));
    if not exists:w.writeheader()
    for r in metrics:w.writerow(dict(step=step,**r))
   disp=math.sqrt(sum(float((p.detach().float().cpu()-initial_trainable[n]).square().sum()) for n,p in chosen))
   sumrow=dict(step=step,arm=a.arm,elapsed_seconds=time.time()-start_time,mean_native_loss=float(np.mean([x['native_loss'] for x in history[-100:]])),mean_distill_loss=float(np.mean([x['distill_loss'] for x in history[-100:]])),cumulative_parameter_displacement_l2=disp,
      val_raw_recovery=float(np.nanmean([r['prediction_recovery'] for r in metrics if r['arm'].endswith('_raw_val')])),train_source_raw_recovery=float(np.nanmean([r['prediction_recovery'] for r in metrics if r['arm'].endswith('_raw_train_source')])),
      val_feasible=sum(r['feasible'] for r in metrics if r['arm'].endswith('_raw_val')),val_noop=sum(1-r['feasible'] for r in metrics if r['arm'].endswith('_raw_val')))
   with (out/'milestones.jsonl').open('a') as q:q.write(json.dumps(sumrow)+'\n')
   print('MILESTONE '+json.dumps(sumrow),flush=True)
 (out/'completion.json').write_text(json.dumps(dict(status='complete',arm=a.arm,step=a.updates,elapsed_seconds=time.time()-start_time),indent=2)+'\n')

initial_trainable={}
MASK_RETRIES=0
if __name__=='__main__':main()
