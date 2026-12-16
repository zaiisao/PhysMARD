#!/usr/bin/env python3
"""Temporary per-source objective fits to distinguish local objective incentives."""
import argparse,json
import numpy as np
import torch
from evaluate_training_matched import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    out=ROOT/'experiments/physical_failure_attribution/results/local_objectives';out.mkdir(parents=True,exist_ok=True)
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    tr,va=panels(mn.cpu().numpy(),sd.cpu().numpy())
    fixed=np.load(ROOT/'experiments/physical_failure_attribution/results/training_matched/fixed_conditions.npz',allow_pickle=False)
    fi={str(v):i for i,v in enumerate(fixed['ids'])}
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval().requires_grad_(False)
    m,p3,ck=model_for('J2',1000,'ema',dev)
    names=set(ck['ema_contact']);params=[p for k,p in m.named_parameters() if k in names]
    for k,p in m.named_parameters():p.requires_grad_(k in names)
    start=[p.detach().clone() for p in params]
    rows=[]
    def data(r):
      i=fi[r['id']];n=r['n'];x=torch.tensor(r['x'][None],device=dev)
      g=torch.tensor(fixed['geometry'][i:i+1],device=dev);s=torch.tensor(fixed['states'][i:i+1],device=dev)
      tl=torch.tensor([n//4],device=dev);fl=torch.tensor([n],device=dev)
      with torch.no_grad():z=ae.encode(x).transpose(1,2);ref=recover_from_ric(x*sd+mn,22)[0].cpu().numpy()
      return z,g,s,tl,fl,ref
    def losses(r,seed):
      z,g,s,tl,fl,ref=data(r);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
      la=MARDM.forward_loss(m,z.transpose(1,2),[r['caption']],tl,geometry=g,contact_states=s)
      torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
      ix,xt,t,cond=m.full_mask_probe(z,[r['caption']],tl,torch.tensor([25],device=dev),g,s)
      pred=m.DiffMLPs.ddim_x0(xt,t,cond,reduced_steps=0)
      full=z.reshape(-1,512).clone();full[ix]=pred
      dec=PhysMARD.decoder_time_major(ae.decode(full.reshape(1,49,512).transpose(1,2))).float()
      lb,_=m.physics_nll(dec,None,fl,mn,sd,sequence_t=torch.tensor([25],device=dev),geometry=g,contact_states=s,contact_calibration=p3.posterior.scales())
      return la,lb,dec,ref
    def score(r,seed,source,mode,step,role):
      with torch.no_grad():
        la,lb,dec,ref=losses(r,seed)
        j=recover_from_ric(dec*sd+mn,22)[0].cpu().numpy();i=fi[r['id']]
        disp=float(torch.sqrt(sum((p-v).square().sum() for p,v in zip(params,start))))
        rows.append(dict(source=source,id=r['id'],role=role,mode=mode,step=step,A=float(la),B=float(lb),parameter_l2=disp,**metric(j,ref,fixed['states'][i],fixed['geometry'][i],r['n'])))
    for r in tr[:4]:
      seed=SEED+sum(map(ord,r['id']))
      for mode in ('A','B','A+B'):
        with torch.no_grad():
          for p,v in zip(params,start):p.copy_(v)
        opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.99),weight_decay=1e-5)
        score(r,seed,r['id'],mode,0,'fit_source')
        for step in range(1,21):
          opt.zero_grad(set_to_none=True);la,lb,_,_=losses(r,seed)
          loss=la if mode=='A' else lb if mode=='B' else la+lb
          loss.backward();opt.step()
          if step in (5,20):score(r,seed,r['id'],mode,step,'fit_source')
        # New noise on the fitted source and disjoint validation motions.
        score(r,seed+1000,r['id'],mode,20,'new_noise')
        for v in va[:4]:score(v,SEED+sum(map(ord,v['id']))+1000,r['id'],mode,20,'validation')
        writecsv(out/'per_case.csv',rows)
      print(r['id'],len(rows),flush=True)
    with torch.no_grad():
      for p,v in zip(params,start):p.copy_(v)
    (out/'manifest.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(dev),initialization='J2 EMA +1000',fit_sources=[r['id'] for r in tr[:4]],validation_sources=[r['id'] for r in va[:4]],steps=20,optimizer='fresh AdamW lr=1e-4 betas=.9,.99 decay=1e-5, constant rate',objective='native A, exact Scheme1 B at t=25, or A+B; fixed source context/noise, frozen posterior; no persistent weights',limits='Small local fits with a fixed timestep and fresh optimizer. Validation averages repeat each validation motion across four fitted models.'),indent=2)+'\n')
if __name__=='__main__':main()
