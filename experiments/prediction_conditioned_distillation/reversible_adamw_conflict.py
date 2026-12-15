#!/usr/bin/env python3
"""One-step reversible AdamW conflict probe on saved fixed contexts.

For each saved A/C +300 state, compare the next native-only AdamW update with
native+prediction-conditioned-target update using the identical checkpoint,
optimizer moments, RNG, and one of the two fixed calibration contexts. No state
is persisted back to any checkpoint.
"""
import argparse, csv, copy, json, math, sys
from pathlib import Path
import torch
from torch.optim import AdamW
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery'),str(ROOT/'experiments/comprehensive_physical_failure_audit')]
from campaign import P0,INIT,AE_PATH,DATA,model_state,make_details,evaluate,restore_rng,replicas
from train_contact_arms import is_trainable_contact,is_conditioning_head
from models.AE import AE_models

WEIGHT=.291686683340165
DEFAULT_ROOT=Path('/disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216')
def norm(gs):return math.sqrt(sum(float((g.float().square().sum()).cpu()) for g in gs if g is not None))
def csvout(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def eval_groups(model,groups,ae,mn,sd,dev,label):
 return [row for i,rec in enumerate(groups) for row in evaluate(model,rec,ae,mn,sd,dev,f'{label}_{i}')]
def set_checkpoint(model,trainable,ck,device):
 sd=model.state_dict()
 for n,v in ck['raw'].items():sd[n]=v.to(device=device,dtype=sd[n].dtype)
 model.load_state_dict(sd,strict=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--root',default=str(DEFAULT_ROOT));ap.add_argument('--output',required=True);a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.cuda.set_device(dev);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
 root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 ctx=torch.load(root/'fixed_contexts.pt',map_location='cpu',weights_only=False)
 p0=torch.load(P0,map_location='cpu',weights_only=False);init=torch.load(INIT,map_location='cpu',weights_only=False)
 model=model_state(p0,init).to(dev);del init
 trainable=[]
 for n,p in model.named_parameters():
  yes=is_trainable_contact(n) or is_conditioning_head(n) or n.startswith('DiffMLPs.net.')
  p.requires_grad_(yes)
  if yes:trainable.append((n,p))
 params=[p for _,p in trainable]
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True);ae.eval().requires_grad_(False)
 mn=torch.tensor(__import__('numpy').load(DATA/'Mean.npy').astype('float32'),device=dev)
 sd=torch.tensor(__import__('numpy').load(DATA/'Std.npy').astype('float32'),device=dev)
 rows=[];meta=[]
 for arm in ('A','C'):
  ck=torch.load(root/f'checkpoint_{arm}_000300.pt',map_location='cpu',weights_only=False)
  for gi in (0,1):
   rec=ctx['train'][gi]
   set_checkpoint(model,trainable,ck,dev)
   # Identical forward and component-gradient baseline at the saved state.
   model.train();restore_rng(rec['rng'],dev)
   z=rec['z'].to(dev);g=rec['geometry'].to(dev);s=rec['states'].to(dev);lens=rec['lengths'].to(dev);mask=rec['mask'].to(dev)
   detail=make_details(model,z,rec['captions'],lens//4,g,s)
   if not torch.equal(detail['sequence_mask'],mask):raise RuntimeError('mask mismatch')
   target=rec['target'].to(dev)[mask].repeat(replicas(detail),1)
   aux=(detail['predicted_tokens']-target).square().mean();native=detail['loss']
   ng=torch.autograd.grad(native,params,retain_graph=True,allow_unused=True)
   ag=torch.autograd.grad(aux,params,retain_graph=False,allow_unused=True)
   gns=[torch.zeros_like(p) if x is None else x.detach() for p,x in zip(params,ng)]
   gas=[torch.zeros_like(p) if x is None else x.detach() for p,x in zip(params,ag)]
   nrm=norm(ng);armn=norm(ag);dot=sum(float((x.float()*y.float()).sum().cpu()) for x,y in zip(gns,gas));cos=dot/max(nrm*armn,1e-30)
   base_losses=dict(native=float(native.detach()),target=float(aux.detach()))
   del detail,aux,native,ng,ag,gns,gas
   pre_train=evaluate(model,rec,ae,mn,sd,dev,f'{arm}_pre_train')
   pre_val=eval_groups(model,ctx['validation'],ae,mn,sd,dev,f'{arm}_pre_val')
   candidates={}
   deltas={}
   for objective in ('native','combined'):
    set_checkpoint(model,trainable,ck,dev)
    opt=AdamW([{'params':params,'lr':1e-5}],lr=1e-5,betas=(.9,.99),weight_decay=1e-5)
    opt.load_state_dict(copy.deepcopy(ck['optimizer']))
    model.train();opt.zero_grad(set_to_none=True);restore_rng(rec['rng'],dev)
    d=make_details(model,z,rec['captions'],lens//4,g,s)
    tt=rec['target'].to(dev)[mask].repeat(replicas(d),1);aa=(d['predicted_tokens']-tt).square().mean();nn=d['loss']
    loss=nn if objective=='native' else nn+WEIGHT*aa
    loss.backward();before=[p.detach().clone() for p in params];opt.step()
    delta=[p.detach()-q for p,q in zip(params,before)];deltas[objective]=delta
    candidates[objective]=(evaluate(model,rec,ae,mn,sd,dev,f'{arm}_{objective}_train'),eval_groups(model,ctx['validation'],ae,mn,sd,dev,f'{arm}_{objective}_val'))
    del opt,d,tt,aa,nn,loss,before,delta
   dn=deltas['native'];dc=deltas['combined'];phys=[x-y for x,y in zip(dc,dn)]
   update_native=norm(dn);update_combined=norm(dc);phys_norm=norm(phys)
   upd_dot=sum(float((x.float()*y.float()).sum().cpu()) for x,y in zip(dn,dc));upd_cos=upd_dot/max(update_native*update_combined,1e-30)
   phys_dot=sum(float((x.float()*y.float()).sum().cpu()) for x,y in zip(phys,dn));phys_cos=phys_dot/max(phys_norm*update_native,1e-30)
   for split,pre,idx in [('train',pre_train,0),('validation',pre_val,1)]:
    postn,postc=candidates['native'][idx],candidates['combined'][idx]
    for j,(p0r,nr,cr) in enumerate(zip(pre,postn,postc)):
     rows.append(dict(checkpoint_arm=arm,checkpoint_step=300,context_group=gi,split=split,source_id=p0r['id'],pre_native_loss=base_losses['native'],pre_target_mse=base_losses['target'],gradient_cosine=cos,weighted_aux_native_gradient_ratio=WEIGHT*armn/max(nrm,1e-30),native_update_norm=update_native,combined_update_norm=update_combined,incremental_physical_update_norm=phys_norm,combined_vs_native_update_cosine=upd_cos,incremental_update_vs_native_cosine=phys_cos,pre_target_recovery=p0r['prediction_recovery'],native_update_target_recovery=nr['prediction_recovery'],combined_update_target_recovery=cr['prediction_recovery'],delta_recovery_combined_minus_native=cr['prediction_recovery']-nr['prediction_recovery'],pre_support_speed=p0r['candidate_support_speed_mps'],native_update_support_speed=nr['candidate_support_speed_mps'],combined_update_support_speed=cr['candidate_support_speed_mps'],delta_support_speed_combined_minus_native=cr['candidate_support_speed_mps']-nr['candidate_support_speed_mps'],native_update_root_response_m=nr['root_response_rmse_m'],combined_update_root_response_m=cr['root_response_rmse_m'],native_update_noncontact_response_m=nr['noncontact_response_rmse_m'],combined_update_noncontact_response_m=cr['noncontact_response_rmse_m']))
   meta.append(dict(checkpoint_arm=arm,step=300,context_group=gi,native_update_norm=update_native,combined_update_norm=update_combined,incremental_physical_update_norm=phys_norm,combined_vs_native_update_cosine=upd_cos,incremental_update_vs_native_cosine=phys_cos,gradient_cosine=cos,weighted_aux_native_gradient_ratio=WEIGHT*armn/max(nrm,1e-30)))
 del ck
 csvout(out/'per_motion.csv',rows);csvout(out/'update_summary.csv',meta)
 import hashlib
 def sha(p):
  h=hashlib.sha256()
  with open(p,'rb') as f:
   for b in iter(lambda:f.read(1<<22),b''):h.update(b)
  return h.hexdigest()
 manifest=dict(status='complete',device=str(dev),gpu=torch.cuda.get_device_name(dev),torch=torch.__version__,checkpoint_paths={k:str(root/f'checkpoint_{k}_000300.pt') for k in ('A','C')},checkpoint_sha256={k:sha(root/f'checkpoint_{k}_000300.pt') for k in ('A','C')},contexts=str(root/'fixed_contexts.pt'),context_sha256=sha(root/'fixed_contexts.pt'),optimizer_moments='loaded from each matched +300 checkpoint; same moments cloned for native and combined counterfactual updates',comparison='one reversible AdamW step from identical A or C +300 state, native-only versus native+same fixed target; groups 0 and 1, evaluate each train source and disjoint validation source',coefficient=WEIGHT,updates_persisted=False,scope='optimizer-preconditioning diagnostic only; no generation or persistent training')
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(dict(output=str(out),manifest=manifest,update_summary=meta),indent=2))
if __name__=='__main__':main()
