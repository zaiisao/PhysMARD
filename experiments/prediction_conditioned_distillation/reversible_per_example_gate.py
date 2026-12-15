#!/usr/bin/env python3
"""Reversible train-only per-example conflict gate at C +300.

Calibrates per-example native/correction gradients on 8 train sources, then
compares actual AdamW steps from identical C +300 weights/moments for native,
unfiltered auxiliary, and positive-cosine-gated auxiliary gradients. All arms
are evaluated on the same 8 disjoint validation sources. No checkpoint writes.
"""
import argparse,csv,copy,json,random,sys,hashlib
from pathlib import Path
import numpy as np,torch
from torch.optim import AdamW
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery'),str(ROOT/'experiments/comprehensive_physical_failure_audit')]
from campaign import P0,INIT,AE_PATH,DATA,model_state,make_details,corrected_target,unpack_prediction,restore_rng,capture_rng,sha
from train_contact_arms import is_trainable_contact,is_conditioning_head
from models.AE import AE_models
from utils.motion_process import recover_from_ric
sys.path.insert(0,str(ROOT/'experiments/comprehensive_physical_failure_audit'))
from latent_trust_region import speed
W=.291686683340165
NON=np.array([j for j in range(22) if j not in (4,5,7,8,10,11)])
def save_csv(p,rs):
 fields=list(dict.fromkeys(k for r in rs for k in r))
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rs)
def zero_acc(params):return [torch.zeros_like(p,dtype=torch.float32) for p in params]
def grad_norm(gs):return float(torch.stack([g.float().square().sum() for g in gs]).sum().sqrt().cpu())
def cosine(a,b):
 dot=float(torch.stack([(x*y).sum() for x,y in zip(a,b)]).sum().cpu());return dot/max(grad_norm(a)*grad_norm(b),1e-30)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--root',default='/disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216');ap.add_argument('--output',required=True);a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.cuda.set_device(dev);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
 root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 contexts=torch.load(root/'fixed_contexts.pt',map_location='cpu',weights_only=False)
 ck=torch.load(root/'checkpoint_C_000300.pt',map_location='cpu',weights_only=False)
 p0=torch.load(P0,map_location='cpu',weights_only=False);init=torch.load(INIT,map_location='cpu',weights_only=False)
 model=model_state(p0,init).to(dev);teacher=model_state(p0,init).to(dev);del init
 def set_c300():
  sd=model.state_dict()
  for n,v in ck['raw'].items():sd[n]=v.to(device=dev,dtype=sd[n].dtype)
  model.load_state_dict(sd,strict=True)
 set_c300();model.train();model.clip_model.eval();teacher.train();teacher.clip_model.eval()
 for p in teacher.parameters():p.requires_grad_(False)
 trainable=[]
 for n,p in model.named_parameters():
  use=is_trainable_contact(n) or is_conditioning_head(n) or n.startswith('DiffMLPs.net.')
  p.requires_grad_(use)
  if use:trainable.append((n,p))
 params=[p for _,p in trainable]
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True);ae.eval().requires_grad_(False)
 mean=torch.tensor(np.load(DATA/'Mean.npy').astype('float32'),device=dev);std=torch.tensor(np.load(DATA/'Std.npy').astype('float32'),device=dev)
 # Unique source examples retain their saved crop/caption and P3 geometry/contact draw.
 sources={'train':[],'validation':[]}
 for split in ('train','validation'):
  seen=set()
  for rec in contexts[split]:
   for i,key in enumerate(rec['ids']):
    canon=str(key);canon=canon[2:] if len(canon)>2 and canon[1]=='_' and canon[0].isupper() else canon
    if canon in seen:continue
    seen.add(canon);sources[split].append(dict(split=split,id=str(key),items=rec['items'][i:i+1].clone(),caption=rec['captions'][i],length=rec['lengths'][i:i+1].clone(),geometry=rec['geometry'][i:i+1].clone(),states=rec['states'][i:i+1].clone()))
 if len(sources['train'])!=8 or len(sources['validation'])!=8:raise RuntimeError('expected 8 train and 8 held-out sources')
 def make_context(rec,si):
  x=rec['items'].to(dev);lens=rec['length'].to(dev).long();g=rec['geometry'].to(dev);s=rec['states'].to(dev);z=ae.encode(x);tokens=lens//4
  seed=2026121900+si*101;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=capture_rng(dev)
  with torch.no_grad():
   td=make_details(teacher,z,[rec['caption']],tokens,g,s)
   target,infos,base,target_full=corrected_target(td,z.permute(0,2,1),td['sequence_mask'],s,g,ae,lens,mean,std)
   mask=td['sequence_mask'].detach().clone();teacher_base=td['predicted_tokens'].detach().clone()
  restore_rng(rng,dev)
  sdeta=make_details(model,z,[rec['caption']],tokens,g,s)
  if not torch.equal(mask,sdeta['sequence_mask']):raise RuntimeError('teacher/student mask mismatch')
  return dict(id=rec['id'],x=x,z=z,z_bld=z.permute(0,2,1),lengths=lens,tokens=tokens,geometry=g,states=s,caption=rec['caption'],mask=mask,rng=rng,target=target.detach(),teacher_base=teacher_base,info=infos[0],seed=seed)
 # Per-example component gradients. Aux aggregation preserves the original
 # token-count weighting, and the gate denominator remains all train sources.
 n=len(sources['train']);native_sum=zero_acc(params);aux_all_sum=zero_acc(params);aux_gate_sum=zero_acc(params);train_contexts=[];gradient_rows=[]
 for i,rec in enumerate(sources['train']):
  c=make_context(rec,i);restore_rng(c['rng'],dev);d=make_details(model,c['z'],[c['caption']],c['tokens'],c['geometry'],c['states'])
  target=c['target'].to(dev);native=d['loss'];aux=(d['predicted_tokens']-target).square().mean()
  ng=torch.autograd.grad(native,params,retain_graph=True,allow_unused=True);ag=torch.autograd.grad(aux,params,allow_unused=True)
  gn=[torch.zeros_like(p,dtype=torch.float32) if g is None else g.detach().float() for p,g in zip(params,ng)]
  ga=[torch.zeros_like(p,dtype=torch.float32) if g is None else g.detach().float() for p,g in zip(params,ag)]
  coss=cosine(gn,ga);weight=float(c['mask'].sum())
  for j in range(len(params)):
   native_sum[j]+=gn[j]/n;aux_all_sum[j]+=ga[j]*weight; 
  gradient_rows.append(dict(split='train',motion_id=rec['id'],selected_tokens=int(c['mask'].sum()),native_loss=float(native.detach()),aux_loss=float(aux.detach()),native_grad_norm=grad_norm(gn),aux_grad_norm=grad_norm(ga),weighted_aux_to_native_ratio=W*grad_norm(ga)/max(grad_norm(gn),1e-30),cosine=coss,gate=int(coss>0),teacher_speed_gain_mps=float(c['info'].get('speed_gain',0))))
  if coss>0:
   for j in range(len(params)):aux_gate_sum[j]+=ga[j]*weight
  train_contexts.append(c);del d,native,aux,ng,ag,gn,ga
 total_tokens=sum(int(c['mask'].sum()) for c in train_contexts)
 aux_all_sum=[g/total_tokens for g in aux_all_sum];aux_gate_sum=[g/total_tokens for g in aux_gate_sum]
 # Validation contexts are generated once and reused exactly for every update.
 val_contexts=[]
 for j,rec in enumerate(sources['validation']):val_contexts.append(make_context(rec,8+j))
 def world_from_detail(c,d):
  pred=unpack_prediction(d,c['z_bld']).detach();full=torch.where(c['mask'].to(dev).unsqueeze(-1),pred,c['z_bld'])
  with torch.no_grad():
   dec=ae.decode(full.permute(0,2,1)).float()
   if dec.shape[-1]!=67 and dec.shape[1]==67:dec=dec.transpose(1,2)
   phys=dec*std[None,None]+mean[None,None]
   return recover_from_ric(phys,22)[0].cpu().numpy(),pred
 def evaluate_context(c,label):
  restore_rng(c['rng'],dev);d=make_details(model,c['z'],[c['caption']],c['tokens'],c['geometry'],c['states'])
  if not torch.equal(d['sequence_mask'],c['mask']):raise RuntimeError('heldout mask replay mismatch')
  pred=d['predicted_tokens'].detach();target=c['target'].to(dev);base=c['teacher_base'].to(dev)
  recov=1-float((target-pred).square().sum())/max(float((target-base).square().sum()),1e-12)
  targetmse=float((target-pred).square().mean());native=float(d['loss'].detach())
  w,_=world_from_detail(c,d);n=int(c['lengths'].item());s0=c['states'][0].detach().cpu().numpy();g0=c['geometry'][0].detach().cpu().numpy().reshape(2,6)
  sp=speed(w[:n],s0,g0,n)
  return dict(split='validation',motion_id=c['id'],arm=label,native_loss=native,target_mse=targetmse,target_recovery=recov,fixed_path_support_speed_mps=sp,world_joints=w)
 # Capture baseline outputs for held-out motion-preservation comparisons.
 for p in params:p.grad=None
 base_validation=[evaluate_context(c,'pre') for c in val_contexts]
 initial={n:p.detach().clone() for n,p in trainable}
 variants={'native':native_sum,'unfiltered':[a+b*W for a,b in zip(native_sum,aux_all_sum)],'positive_cosine_gate':[a+b*W for a,b in zip(native_sum,aux_gate_sum)]}
 update_summaries=[];val_rows=[]
 def apply_variant(name,grads):
  set_c300()
  opt=AdamW([{'params':params,'lr':1e-5}],lr=1e-5,betas=(.9,.99),weight_decay=1e-5)
  opt.load_state_dict(copy.deepcopy(ck['optimizer']))
  opt.zero_grad(set_to_none=True)
  for p,g in zip(params,grads):p.grad=g.to(device=p.device,dtype=p.dtype)
  pre=[p.detach().clone() for p in params];opt.step();delta=[p.detach().float()-q.float() for p,q in zip(params,pre)]
  update_norm=grad_norm(delta)
  updates=dict(zip(name_list,[d.detach().clone() for d in delta]))
  evals=[evaluate_context(c,name) for c in val_contexts]
  for before,after in zip(base_validation,evals):
   w0=before['world_joints'];w1=after.pop('world_joints');n=len(w0)
   after['delta_target_recovery']=after['target_recovery']-before['target_recovery']
   after['delta_native_loss']=after['native_loss']-before['native_loss']
   after['delta_target_mse']=after['target_mse']-before['target_mse']
   after['delta_support_speed_mps']=after['fixed_path_support_speed_mps']-before['fixed_path_support_speed_mps']
   after['root_response_rmse_m']=float(np.sqrt(np.mean((w1[:n,0]-w0[:n,0])**2)))
   after['noncontact_response_rmse_m']=float(np.sqrt(np.mean((w1[:n,NON]-w0[:n,NON])**2)))
   val_rows.append(after)
  update_summaries.append(dict(arm=name,update_l2=update_norm,heldout_delta_target_recovery=float(np.mean([r['delta_target_recovery'] for r in val_rows if r['arm']==name])),heldout_delta_support_speed_mps=float(np.mean([r['delta_support_speed_mps'] for r in val_rows if r['arm']==name])),heldout_delta_native_loss=float(np.mean([r['delta_native_loss'] for r in val_rows if r['arm']==name])),heldout_root_response_rmse_m=float(np.mean([r['root_response_rmse_m'] for r in val_rows if r['arm']==name])),heldout_noncontact_response_rmse_m=float(np.mean([r['noncontact_response_rmse_m'] for r in val_rows if r['arm']==name]))))
  del opt,pre,delta
  return updates
 name_list=[n for n,p in trainable]
 deltas={k:apply_variant(k,v) for k,v in variants.items()}
 # Relative parameter-space update directions for the auxiliary variants.
 for name in ('unfiltered','positive_cosine_gate'):
  dd=[deltas[name][n]-deltas['native'][n] for n in name_list]
  update_summaries[[r['arm'] for r in update_summaries].index(name)]['incremental_aux_update_l2']=grad_norm(dd)
  update_summaries[[r['arm'] for r in update_summaries].index(name)]['incremental_vs_native_update_cosine']=cosine(dd,[deltas['native'][n] for n in name_list])
 # Restore the exact C checkpoint weights in memory and verify no disk state changed.
 set_c300();maxerr=max(float((p.detach()-ck['raw'][n].to(device=dev,dtype=p.dtype)).abs().max().cpu()) for n,p in trainable)
 save_csv(out/'per_motion_gradients.csv',gradient_rows);save_csv(out/'per_motion_validation.csv',val_rows);save_csv(out/'update_summary.csv',update_summaries)
 manifest=dict(status='complete',device=str(dev),gpu=torch.cuda.get_device_name(dev),torch=torch.__version__,checkpoint=str(root/'checkpoint_C_000300.pt'),checkpoint_sha256=sha(root/'checkpoint_C_000300.pt'),context_archive=str(root/'fixed_contexts.pt'),context_sha256=sha(root/'fixed_contexts.pt'),train_only_gate='include correction gradients only from train examples with positive native/aux cosine; use full train example and token-count denominators, no validation-based gate',variants=['native-only AdamW','native plus unfiltered correction AdamW','native plus positive-cosine-gated correction AdamW'],optimizer='same inherited C +300 AdamW moments and LR for every reversible branch',persistent_updates=False,max_parameter_restoration_error=maxerr,test_partition_accessed=False)
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps({'status':'complete','output':str(out),'train_gate_positive':sum(r['gate'] for r in gradient_rows),'train_count':len(gradient_rows),'update_summary':update_summaries,'max_parameter_restoration_error':maxerr},indent=2))
if __name__=='__main__':main()
