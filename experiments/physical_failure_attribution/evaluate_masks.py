#!/usr/bin/env python3
"""Controlled masking and contact-state strata for clean estimates."""
import argparse,json
import numpy as np
import torch
from evaluate_training_matched import *
from evaluate_reverse_decoder import decode

def state_metrics(j,g,s,n,masked):
    ankle=torch.tensor(j[:,[7,8]].transpose(1,0,2));toe=torch.tensor(j[:,[10,11]].transpose(1,0,2))
    pts=support_point_positions(ankle,toe,torch.tensor(g).reshape(2,6)).numpy()
    s=s[:,:n];idx=np.where(s>=5,2,1);p=pts[np.arange(2)[:,None],np.arange(n)[None,:],idx]
    v=np.linalg.norm(np.diff(p[:,:,[0,2]],axis=1)*20,axis=-1)
    select=masked[1:] & masked[:-1] & (idx[:,1:]==idx[:,:-1])
    out={}
    for label,states in [('stick',[1,3,5]),('slide',[2,4,6]),('air',[0])]:
      ok=select & np.isin(s[:,1:],states) & np.isin(s[:,:-1],states)
      frames=np.isin(s,states)&masked[None,:]
      out[label+'_transitions']=int(ok.sum());out[label+'_speed_mps']=float(v[ok].mean()) if ok.any() else float('nan')
      out[label+'_height_m']=float(p[...,1][frames].mean()) if frames.any() else float('nan')
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    out=ROOT/'experiments/physical_failure_attribution/results/masks';out.mkdir(parents=True,exist_ok=True)
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    _,val=panels(mn.cpu().numpy(),sd.cpu().numpy())
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval()
    rows=[]
    with torch.no_grad():
      for arm in ('J0','J1','J2','J3'):
        m,_,_=model_for(arm,1000,'ema',dev);m.eval()
        for r in val:
          n=r['n'];N=n//4;x=torch.tensor(r['x'][None],device=dev);z=ae.encode(x);seq=z.transpose(1,2)
          g=torch.tensor(r['g'][None],device=dev);sp=np.zeros((1,2,196),np.int64);sp[0,:,:n]=r['s'];s=torch.tensor(sp,device=dev);tl=torch.tensor([N],device=dev)
          refj=recover_from_ric(x*sd+mn,22)[0].cpu().numpy();seed=SEED+sum(map(ord,r['id']))
          order=np.random.default_rng(seed).permutation(N)
          for tval in T_GRID:
            torch.manual_seed(seed+tval);torch.cuda.manual_seed_all(seed+tval)
            ix,xt,t,c=m.full_mask_probe(seq,[r['caption']],tl,torch.tensor([tval],device=dev),g,s)
            for ratio in (.25,.5,.75,1.):
              chosen=np.sort(order[:max(1,round(N*ratio))]);mask=torch.zeros((1,49),dtype=torch.bool,device=dev);mask[0,chosen]=True
              pad=torch.arange(49,device=dev)[None]>=tl[:,None]
              inp=seq.clone();inp[mask]=m.mask_latent[0,0];inp[pad]=0
              contact=m.contact_tokens(g,s,pad);hidden=m.forward(inp,m.encode_text([r['caption']]),pad,contact=contact)[mask]
              ids=torch.tensor(chosen,device=dev);noisy=xt[ids];tt=t[ids]
              for est,zz in [('direct',m.DiffMLPs.net(noisy,tt,c=hidden)),('scheme1',m.DiffMLPs.ddim_x0(noisy,tt,hidden,reduced_steps=0))]:
                full=seq.clone();full[mask]=zz;j=decode(ae,full.transpose(1,2),mn,sd)[0].cpu().numpy()
                fm=np.repeat(mask[0,:N].cpu().numpy(),4)
                rows.append(dict(arm=arm,id=r['id'],category=r['category'],timestep=tval,mask_ratio=ratio,estimator=est,**metric(j,refj,r['s'],r['g'],n),**state_metrics(j[:n],r['g'],r['s'],n,fm)))
        writecsv(out/'per_case.csv',rows);print(arm,len(rows),flush=True)
        del m;torch.cuda.empty_cache()
    (out/'manifest.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(dev),panel='8 common validation motions',weights='EMA +1000',mask='nested random valid token subsets; visible tokens are reference; no native random replacement',noise='shared full-mask q noise across mask ratios and arms',state_metrics='fixed P3 states, transitions with both frames in masked tokens and same support landmark; units m/s and m'),indent=2)+'\n')
if __name__=='__main__':main()
