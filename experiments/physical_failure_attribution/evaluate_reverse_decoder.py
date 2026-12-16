#!/usr/bin/env python3
"""Controlled inner diffusion trajectories and decoder perturbations on reference contexts."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from evaluate_training_matched import *

def decode(ae,z,mn,sd):
    x=PhysMARD.decoder_time_major(ae.decode(z)).float()
    return recover_from_ric(x*sd+mn,22)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');ap.add_argument('--out',type=Path,default=ROOT/'experiments/physical_failure_attribution/results/reverse_decoder');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True)
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    _,val=panels(mn.cpu().numpy(),sd.cpu().numpy())
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval()
    reverse=[];robust=[];store=Path('/disk4/jaehoon/physmard_physical_failure_attribution_20261216/decoder');store.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
      for arm in ('J0','J1','J2','J3'):
        m,_,_=model_for(arm,1000,'ema',dev);m.eval();diff=m.DiffMLPs.gen_diffusion
        for ri,r in enumerate(val):
          n=r['n'];tl=torch.tensor([n//4],device=dev);x=torch.tensor(r['x'][None],device=dev)
          g=torch.tensor(r['g'][None],device=dev);sp=np.zeros((1,2,196),np.int64);sp[0,:,:n]=r['s'];s=torch.tensor(sp,device=dev)
          z=ae.encode(x);seq=z.transpose(1,2);refj=recover_from_ric(x*sd+mn,22)[0].cpu().numpy()
          ae_j=decode(ae,z,mn,sd)[0].cpu().numpy();base=dict(arm=arm,variant='ema',id=r['id'],category=r['category'],length=n)
          torch.manual_seed(SEED+ri);torch.cuda.manual_seed_all(SEED+ri)
          ix,xt,t,c=m.full_mask_probe(seq,[r['caption']],tl,torch.tensor([49],device=dev),g,s)
          valid=seq.reshape(-1,512)[ix];N=len(ix)
          # All masked context and a second context with half of reference tokens visible.
          positions=torch.arange(N,device=dev);selected=positions[::2]
          masked=seq.clone();masked[0,selected]=m.mask_latent[0,0]
          pad=torch.arange(seq.shape[1],device=dev)[None]>=tl[:,None]
          masked[pad]=0
          contact=m.contact_tokens(g,s,pad)
          hidden=m.forward(masked,m.encode_text([r['caption']]),pad,contact=contact)[0,selected]
          for context,ii,cc in [('all_mask',positions,c),('half_oracle',selected,hidden)]:
            clean=valid[ii]
            for init in ('q_reference','gaussian'):
              seed=SEED+ri+100;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
              eps=torch.randn_like(clean);tt=torch.full((len(ii),),diff.num_timesteps-1,device=dev,dtype=torch.long)
              init_x=diff.q_sample(clean,tt,noise=eps) if init=='q_reference' else eps
              for k,out in enumerate(diff.p_sample_loop_progressive(m.DiffMLPs.net,init_x.shape,noise=init_x,clip_denoised=False,model_kwargs={'c':cc},device=dev)):
                if k not in (0,14,29,44,49):continue
                full=seq.clone();full[0,ii]=out['pred_xstart']
                jj=decode(ae,full.transpose(1,2),mn,sd)[0].cpu().numpy()
                reverse.append({**base,'context':context,'initialization':init,'reverse_step':diff.num_timesteps-1-k,'target_fraction':len(ii)/N,**metric(jj,refj,r['s'],r['g'],n)})
          # Actual direct-prediction error at three forward timesteps; controls preserve total norm.
          for tval in T_GRID:
            torch.manual_seed(SEED+ri+tval);torch.cuda.manual_seed_all(SEED+ri+tval)
            ix,xt,t,c=m.full_mask_probe(seq,[r['caption']],tl,torch.tensor([tval],device=dev),g,s)
            pred=m.DiffMLPs.net(xt,t,c=c);e=pred-seq.reshape(-1,512)[ix]
            torch.manual_seed(SEED+ri+900+tval)
            shuffle=e[torch.randperm(N,device=dev)]
            centered=e-e.mean(0,keepdim=True)
            cov=(torch.randn(N,N,device=dev)@centered)/max(1,N-1)**.5+e.mean(0,keepdim=True)
            rand=torch.randn_like(e)
            norm=e.norm().clamp_min(1e-12)
            controls={'actual':e,'temporal_shuffle':shuffle,'covariance_matched':cov*norm/cov.norm().clamp_min(1e-12),'isotropic':rand*norm/rand.norm().clamp_min(1e-12)}
            if ri==0:np.savez_compressed(store/f'{arm}_t{tval}.npz',error=e.cpu().numpy(),indices=ix.cpu().numpy())
            labels=[(name,alpha) for name in controls for alpha in (0.05,0.1,0.25,0.5,1.)]
            for name,alpha in labels:
              pert=controls[name]*alpha;full=seq.clone().reshape(-1,512);full[ix]+=pert
              jj=decode(ae,full.reshape(1,49,512).transpose(1,2),mn,sd)[0].cpu().numpy()
              robust.append({**base,'timestep':tval,'control':name,'alpha':alpha,'latent_rms':float(pert.square().mean().sqrt()),'decoded_joint_rms_to_ae_m':float(np.sqrt(np.mean((jj[:n]-ae_j[:n])**2))),**metric(jj,refj,r['s'],r['g'],n)})
        writecsv(a.out/'reverse_per_case.csv',reverse);writecsv(a.out/'decoder_per_case.csv',robust);print(arm,len(reverse),len(robust),flush=True)
        del m;torch.cuda.empty_cache()
    (a.out/'manifest.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(dev),panel='8 validation motions, same training-matched panel',weights='EMA +1000',reverse='native DDPM inner token sampler, CFG=1; all mask or alternating half reference tokens visible; q-reference or Gaussian initialization, same noise streams. Metrics cover full sequence; visible tokens held at reference.',decoder='direct xstart errors from all-mask predictions; valid tokens only; controls match sequence Frobenius norm. Covariance control samples from empirical centered token errors plus mean, then rescales. Temporal shuffle preserves token error vectors.',timesteps=T_GRID,arrays=str(store),limitations='Reference context and partial masks are controlled probes, not complete native MAR generation. Error distributions vary by checkpoint; compare at matched alpha and inspect latent_rms.'),indent=2)+'\n')
if __name__=='__main__':main()
