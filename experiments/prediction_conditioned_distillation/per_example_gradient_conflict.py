#!/usr/bin/env python3
"""Measure per-motion native/correction gradient conflict at C +300.

Rebuilds one fixed-geometry prediction-conditioned context per saved train or
validation motion. It computes gradients only, with no optimizer step. This
checks whether batch-level conflict hides examples for which a training-time
conflict gate could preserve a compatible correction signal.
"""
import argparse,csv,json,random,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery'),str(ROOT/'experiments/comprehensive_physical_failure_audit')]
from campaign import P0,INIT,AE_PATH,DATA,model_state,make_details,corrected_target,sha,replicas
from train_contact_arms import is_trainable_contact,is_conditioning_head
from models.AE import AE_models
W=.291686683340165

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--root',default='/disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216');ap.add_argument('--output',required=True);a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.cuda.set_device(dev);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
 root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 contexts=torch.load(root/'fixed_contexts.pt',map_location='cpu',weights_only=False)
 p0=torch.load(P0,map_location='cpu',weights_only=False);init=torch.load(INIT,map_location='cpu',weights_only=False)
 student=model_state(p0,init).to(dev);teacher=model_state(p0,init).to(dev);del init
 ck=torch.load(root/'checkpoint_C_000300.pt',map_location='cpu',weights_only=False);sd=student.state_dict()
 for n,v in ck['raw'].items():sd[n]=v.to(device=dev,dtype=sd[n].dtype)
 student.load_state_dict(sd,strict=True);student.train();student.clip_model.eval()
 for p in teacher.parameters():p.requires_grad_(False)
 teacher.train();teacher.clip_model.eval()
 params=[]
 for n,p in student.named_parameters():
  use=is_trainable_contact(n) or is_conditioning_head(n) or n.startswith('DiffMLPs.net.')
  p.requires_grad_(use)
  if use:params.append(p)
 from models.AE import AE_models
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True);ae.eval().requires_grad_(False)
 mn=torch.tensor(np.load(DATA/'Mean.npy').astype('float32'),device=dev);std=torch.tensor(np.load(DATA/'Std.npy').astype('float32'),device=dev)
 sources=[]
 for split in ('train','validation'):
  seen=set()
  for rec in contexts[split]:
   for i,key in enumerate(rec['ids']):
    canon=str(key);canon=canon[2:] if len(canon)>2 and canon[1]=='_' and canon[0].isupper() else canon
    if canon in seen:continue
    seen.add(canon);sources.append(dict(split=split,id=str(key),items=rec['items'][i:i+1],caption=rec['captions'][i],length=rec['lengths'][i:i+1],geometry=rec['geometry'][i:i+1],states=rec['states'][i:i+1]))
 rows=[]
 for si,rec in enumerate(sources):
  x=rec['items'].to(dev);lens=rec['length'].to(dev).long();g=rec['geometry'].to(dev);s=rec['states'].to(dev);z=ae.encode(x);tokens=lens//4
  seed=2026121900+si*101;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  rng_cpu=torch.get_rng_state();rng_cuda=torch.cuda.get_rng_state(dev)
  with torch.no_grad():
   td=make_details(teacher,z,[rec['caption']],tokens,g,s)
   teacher_target,infos,_,_=corrected_target(td,z.permute(0,2,1),td['sequence_mask'],s,g,ae,lens,mn,std)
   tm=td['sequence_mask'].detach().clone();del td
  torch.set_rng_state(rng_cpu);torch.cuda.set_rng_state(rng_cuda,dev)
  sdeta=make_details(student,z,[rec['caption']],tokens,g,s)
  if not torch.equal(tm,sdeta['sequence_mask']):raise RuntimeError(f'mask mismatch for {rec["id"]}')
  target=teacher_target.to(dev)
  if target.shape!=sdeta['predicted_tokens'].shape:raise RuntimeError(f'target mismatch {rec["id"]}: {target.shape} vs {sdeta["predicted_tokens"].shape}')
  native=sdeta['loss'];aux=(sdeta['predicted_tokens']-target).square().mean()
  ng=torch.autograd.grad(native,params,retain_graph=True,allow_unused=True);ag=torch.autograd.grad(aux,params,allow_unused=True)
  nn=sum(float(x.detach().float().square().sum().cpu()) for x in ng if x is not None)**.5
  an=sum(float(x.detach().float().square().sum().cpu()) for x in ag if x is not None)**.5
  dot=sum(float((x.detach().float()*y.detach().float()).sum().cpu()) for x,y in zip(ng,ag) if x is not None and y is not None)
  cos=dot/max(nn*an,1e-30)
  info=infos[0]
  rows.append(dict(split=rec['split'],motion_id=rec['id'],seed=seed,selected_tokens=int(tm.sum()),native_loss=float(native.detach().cpu()),aux_loss=float(aux.detach().cpu()),native_gradient_norm=nn,aux_gradient_norm=an,weighted_aux_to_native_gradient_ratio=W*an/max(nn,1e-30),gradient_cosine=cos,conflict_gate_active=int(cos>0),teacher_oracle_alpha=float(info.get('alpha',0)),teacher_fixed_path_speed_gain_mps=float(info.get('speed_gain',0))))
  print(json.dumps(rows[-1]),flush=True)
 with (out/'per_motion_gradients.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary={}
 for split in ('train','validation'):
  q=[r for r in rows if r['split']==split];c=np.array([r['gradient_cosine'] for r in q]);summary[split]=dict(motions=len(q),mean_cosine=float(c.mean()),median_cosine=float(np.median(c)),positive_fraction=float(np.mean(c>0)),strong_conflict_fraction=float(np.mean(c<-.5)),mean_weighted_aux_native_ratio=float(np.mean([r['weighted_aux_to_native_gradient_ratio'] for r in q])),mean_oracle_speed_gain_mps=float(np.mean([r['teacher_fixed_path_speed_gain_mps'] for r in q])))
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 manifest=dict(status='complete',device=str(dev),gpu=torch.cuda.get_device_name(dev),torch=torch.__version__,checkpoint=str(root/'checkpoint_C_000300.pt'),checkpoint_sha256=sha(root/'checkpoint_C_000300.pt'),source_contexts=str(root/'fixed_contexts.pt'),source_contexts_sha256=sha(root/'fixed_contexts.pt'),method='one stochastic context per source, fixed crop/caption/P3 geometry/contact path; frozen P0 teacher computes correction; C +300 student native and correction gradients measured separately per motion',optimizer_steps=0,parameters_modified=False,test_partition_accessed=False,gate='positive per-motion native/auxiliary cosine is a diagnostic condition only; validation examples are not used to train')
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps({'status':'complete','output':str(out),'summary':summary},indent=2))
if __name__=='__main__':main()
