#!/usr/bin/env python3
"""Auxiliary-only fixed-context access control; diagnostic, never a candidate."""
import argparse,csv,json,sys,time
from pathlib import Path
import torch
from torch.optim import AdamW

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery'),str(ROOT/'experiments/comprehensive_physical_failure_audit')]
from campaign import P0,INIT,AE_PATH,model_state,make_details,evaluate,restore_rng,sha,scalar,replicas
from train_contact_arms import is_trainable_contact,is_conditioning_head
from models.AE import AE_models

def csv_write(path,rows):
 with Path(path).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--root',default='/disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216');ap.add_argument('--updates',type=int,default=100);ap.add_argument('--out',default=None);a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required; no fallback')
 torch.cuda.set_device(dev);torch.set_num_threads(4);root=Path(a.root);out=Path(a.out) if a.out else root/'aux_only_access'
 if out.exists() and any(out.iterdir()):raise FileExistsError(f'output must be new or empty: {out}')
 out.mkdir(parents=True,exist_ok=True)
 ctxp=root/'fixed_contexts.pt';ctx=torch.load(ctxp,map_location='cpu',weights_only=False);train=ctx['train'];val=ctx['validation']
 p0=torch.load(P0,map_location='cpu',weights_only=False);init=torch.load(INIT,map_location='cpu',weights_only=False);model=model_state(p0,init).to(dev);del init
 trainable=[]
 for n,p in model.named_parameters():
  yes=is_trainable_contact(n) or is_conditioning_head(n) or n.startswith('DiffMLPs.net.')
  p.requires_grad_(yes)
  if yes:trainable.append((n,p))
 names=[n for n,p in trainable];params=[p for n,p in trainable];initial={n:p.detach().clone() for n,p in trainable};ema={n:p.detach().clone() for n,p in trainable}
 mn_np=__import__('numpy').load(ROOT/'Mean.npy').astype('f') if (ROOT/'Mean.npy').exists() else None
 if mn_np is None:
  from campaign import DATA
  mn_np=__import__('numpy').load(DATA/'Mean.npy').astype('f');sd_np=__import__('numpy').load(DATA/'Std.npy').astype('f')
 else:
  from campaign import DATA
  sd_np=__import__('numpy').load(DATA/'Std.npy').astype('f')
 mn=torch.tensor(mn_np,device=dev);sd=torch.tensor(sd_np,device=dev)
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True);ae.eval().requires_grad_(False)
 opt=AdamW([{'params':params,'lr':1e-5}],lr=1e-5,betas=(.9,.99),weight_decay=1e-5)
 train_rows=[];eval_rows=[];milestones=[];start=time.time()
 def ev(step,variant):
  if variant=='ema':
   saved={n:p.detach().clone() for n,p in trainable}
   with torch.no_grad():
    for n,p in trainable:p.copy_(ema[n])
  for split,groups in (('fixed_seen_sources',train),('disjoint_validation',val)):
   for rec in groups:
    got=evaluate(model,rec,ae,mn,sd,dev,f'aux_only_{variant}_{split}')
    for r in got:r.update(step=step,arm='aux_only',weight_variant=variant,split=split)
    eval_rows.extend(got)
  if variant=='ema':
   with torch.no_grad():
    for n,p in trainable:p.copy_(saved[n])
 def log_milestone(step):
  model.eval();ev(step,'raw');ev(step,'ema');model.train()
  q=[r for r in eval_rows if r['step']==step]
  sm={}
  for var in ('raw','ema'):
   for split in ('fixed_seen_sources','disjoint_validation'):
    vals=[float(r['prediction_recovery']) for r in q if r['weight_variant']==var and r['split']==split and float(r['target_latent_norm'])>1e-8]
    sm[f'{var}_{split}_recovery_mean']=sum(vals)/len(vals) if vals else float('nan')
  disp=float(sum((p.detach()-initial[n]).float().square().sum() for n,p in trainable).sqrt().cpu())
  milestones.append(dict(step=step,parameter_displacement_l2=disp,elapsed_seconds=time.time()-start,**sm))
  if step>0:torch.save(dict(step=step,raw={n:p.detach().cpu().half() for n,p in trainable},ema={n:v.detach().cpu().half() for n,v in ema.items()},trainable_names=names,context_sha256=sha(ctxp)),out/f'weights_{step:04d}.pt')
 log_milestone(0)
 for step in range(1,a.updates+1):
  rec=train[(step-1)%len(train)];restore_rng(rec['rng'],dev)
  z=rec['z'].to(dev);g=rec['geometry'].to(dev);s=rec['states'].to(dev);lens=rec['lengths'].to(dev);mask=rec['mask'].to(dev)
  detail=make_details(model,z,rec['captions'],lens//4,g,s)
  if not torch.equal(detail['sequence_mask'],mask):raise RuntimeError('fixed context mask mismatch')
  target=rec['target'].to(dev)[mask].repeat(replicas(detail),1)
  aux=(detail['predicted_tokens']-target).square().mean();opt.zero_grad(set_to_none=True);aux.backward()
  gn=torch.nn.utils.clip_grad_norm_(params,float('inf'))
  if not torch.isfinite(aux) or not torch.isfinite(gn):raise FloatingPointError(f'nonfinite aux-only update {step}')
  lr=1e-5*min(1.,step/50.)
  for pg in opt.param_groups:pg['lr']=lr
  opt.step()
  with torch.no_grad():
   for n,p in trainable:ema[n].mul_(.99).add_(p,alpha=.01)
  train_rows.append(dict(step=step,context_group=(step-1)%len(train),source_ids='|'.join(rec['ids']),aux_loss=scalar(aux),native_loss=scalar(detail['loss']),grad_norm=scalar(gn),lr=lr))
  if step in (10,50,100) and step<=a.updates:log_milestone(step)
 csv_write(out/'training.csv',train_rows);csv_write(out/'per_motion_recovery.csv',eval_rows);csv_write(out/'milestones.csv',milestones)
 manifest=dict(status='complete',mode='auxiliary-only diagnostic; not a candidate training arm',device=str(dev),gpu=torch.cuda.get_device_name(dev),updates=a.updates,optimizer='AdamW lr 1e-5 with 50-step warmup, beta .9,.99, wd 1e-5',ema_decay=.99,source_contexts=str(ctxp),source_context_sha256=sha(ctxp),test_partition_accessed=False,physical_target='same frozen prediction-conditioned smooth support correction targets as the paired A/C fixed-context fit; native loss omitted only to test target accessibility',initializer=str(P0),initializer_sha256=sha(P0),caveat='Any target fit can occur at the cost of native reconstruction and does not establish generalization or generation quality.')
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(dict(status='complete',out=str(out),manifest=manifest,milestones=milestones),indent=2))
if __name__=='__main__':main()
