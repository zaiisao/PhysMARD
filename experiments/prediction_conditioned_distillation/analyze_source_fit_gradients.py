#!/usr/bin/env python3
"""Compare native and correction-target gradients at fixed source contexts."""
import argparse,csv,json,sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery'),str(ROOT/'experiments/comprehensive_physical_failure_audit')]
from campaign import P0,INIT,make_details,model_state,restore_rng,scalar,replicas
from train_contact_arms import is_trainable_contact,is_conditioning_head

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--root',default='/disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216');ap.add_argument('--out',default=None);a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required; no fallback')
 torch.cuda.set_device(dev);torch.set_num_threads(4);root=Path(a.root);out=Path(a.out) if a.out else root/'gradient_interaction.csv'
 ctx=torch.load(root/'fixed_contexts.pt',map_location='cpu',weights_only=False);groups=ctx['train']
 p0=torch.load(P0,map_location='cpu',weights_only=False);init=torch.load(INIT,map_location='cpu',weights_only=False);model=model_state(p0,init).to(dev);del init
 trainable=[]
 for n,p in model.named_parameters():
  yes=is_trainable_contact(n) or is_conditioning_head(n) or n.startswith('DiffMLPs.net.')
  p.requires_grad_(yes)
  if yes:trainable.append((n,p))
 params=[p for n,p in trainable];initial={n:p.detach().cpu().clone() for n,p in trainable};rows=[]
 sources=[('P0',None,'raw')]
 for arm in ('A','C'):
  for step in (100,300):
   sources.append((arm,root/f'checkpoint_{arm}_{step:06d}.pt','raw'))
   if step==300:sources.append((arm,root/f'checkpoint_{arm}_{step:06d}.pt','ema'))
 for arm,path,variant in sources:
  with torch.no_grad():
   for n,p in trainable:p.copy_(initial[n].to(dev,dtype=p.dtype))
  if path is not None:
   ck=torch.load(path,map_location='cpu',weights_only=False);sd=model.state_dict();weights=ck['raw'] if variant=='raw' else ck['ema']
   for n,v in weights.items():sd[n]=v.to(dev,dtype=sd[n].dtype)
   model.load_state_dict(sd,strict=True);step=int(ck['step'])
  else:step=0
  model.train();model.clip_model.eval()
  for gi,rec in enumerate(groups):
   restore_rng(rec['rng'],dev)
   z=rec['z'].to(dev);g=rec['geometry'].to(dev);s=rec['states'].to(dev);lens=rec['lengths'].to(dev);mask=rec['mask'].to(dev)
   detail=make_details(model,z,rec['captions'],lens//4,g,s)
   if not torch.equal(detail['sequence_mask'],mask):raise RuntimeError('fixed context mask mismatch')
   target=rec['target'].to(dev)[mask].repeat(replicas(detail),1)
   aux=(detail['predicted_tokens']-target).square().mean();native=detail['loss']
   gn=torch.autograd.grad(native,params,retain_graph=True,allow_unused=True)
   ga=torch.autograd.grad(aux,params,allow_unused=True)
   n2=torch.zeros((),device=dev);a2=torch.zeros((),device=dev);dot_t=torch.zeros((),device=dev)
   for p,x,y in zip(params,gn,ga):
    if x is not None:n2+=x.detach().float().square().sum()
    if y is not None:a2+=y.detach().float().square().sum()
    if x is not None and y is not None:dot_t+=(x.detach().float()*y.detach().float()).sum()
   nnorm=float(n2.sqrt().cpu());anorm=float(a2.sqrt().cpu());dot=float(dot_t.cpu())
   cosine=dot/max(nnorm*anorm,1e-30)
   rows.append(dict(arm=arm,step=step,weight_variant=variant,context_group=gi,source_ids='|'.join(rec['ids']),native_loss=scalar(native),fixed_target_loss=scalar(aux),native_gradient_norm=nnorm,aux_gradient_norm=anorm,weighted_aux_to_native_gradient_ratio=.291686683340165*anorm/max(nnorm,1e-30),native_aux_gradient_cosine=cosine))
   del detail,aux,native,gn,ga
  if path is not None:del ck
 with out.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps(dict(output=str(out),rows=rows),indent=2))
if __name__=='__main__':main()
