#!/usr/bin/env python3
"""Native generation under matched P3 conditions and text guidance scales."""
import argparse,json,types
from pathlib import Path
import numpy as np
import torch
from evaluate_training_matched import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');ap.add_argument('--out',type=Path,default=ROOT/'experiments/physical_failure_attribution/results/cfg');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True)
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval()
    ref=np.load('/disk4/jaehoon/physmard_scheme1_joint_training_20261216/generation/J0/J0_ema_step1000_generated.npz',allow_pickle=False)
    items=json.loads(PANEL.read_text())['items'];rows=[]
    motion_dir=Path('/disk4/jaehoon/physmard_physical_failure_attribution_20261216/cfg');motion_dir.mkdir(parents=True,exist_ok=True)
    for arm in ('J0','J1','J2','J3'):
      m,_,_=model_for(arm,1000,'ema',dev);m.eval();original_cfg=m.forward_with_CFG
      def safe_cfg(self,latents,cond_vector,padding_mask,cfg=3,mask=None,force_mask=False,hard_pseudo_reorder=False,contact=None):
        assert mask is not None and not force_mask and not hard_pseudo_reorder
        h=self.forward(latents,cond_vector,padding_mask,contact=contact)[mask]
        if cfg==1:
          tokens=self.DiffMLPs.sample(h,1,1)
        else:
          u=self.forward(latents,cond_vector,padding_mask,force_mask=True,contact=contact)[mask]
          dd=self.DiffMLPs;noise=torch.randn(h.shape[0],dd.in_channels).to(h.device)
          def guided(x,t):
            conditional,unconditional=dd.net(torch.cat([x,x]),torch.cat([t,t]),c=torch.cat([h,u])).chunk(2)
            return unconditional+cfg*(conditional-unconditional)
          tokens=dd.gen_diffusion.p_sample_loop(guided,noise.shape,noise,clip_denoised=False,model_kwargs={},progress=False,temperature=1.)
        out=latents.clone();out[mask]=tokens;return out
      m.forward_with_CFG=types.MethodType(safe_cfg,m)
      for cfg in (1.,2.,3.,4.5):
        generated=[]
        for seed in (2026121501,2026121502):
          inds=np.flatnonzero((ref['plan']=='natural')&(ref['seed']==seed));ns=ref['lengths'][inds].astype(int);L=int(max(ns))
          caps=[items[int(ref['panel_index'][i])]['caption'] for i in inds]
          gs=ref['geometry'][inds];ss=ref['contact_states'][inds,:,:L].astype('int64')
          torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
          with torch.no_grad():
            z=m.generate(caps,torch.tensor(ns//4,device=dev),timesteps=18,cond_scale=cfg,geometry=torch.tensor(gs,device=dev),contact_states=torch.tensor(ss,device=dev))
            dec=PhysMARD.decoder_time_major(ae.decode(z)).float();jj=recover_from_ric(dec*sd+mn,22).cpu().numpy()
          for b,i in enumerate(inds):
            mid=str(ref['motion_ids'][i]);item=items[int(ref['panel_index'][i])];n=int(ns[b])
            r=prep(mid,caps[b],item['category'],'validation',motion(mid),int(item['reference_crop_start']),n,mn.cpu().numpy(),sd.cpu().numpy())
            x=torch.tensor(r['x'][None],device=dev);refj=recover_from_ric(x*sd+mn,22)[0].cpu().numpy()
            rows.append(dict(arm=arm,variant='ema',cfg=cfg,id=mid,seed=seed,category=item['category'],length=n,**metric(jj[b],refj,ss[b],gs[b],n)))
            arr=np.zeros((196,67),dtype='f');arr[:dec.shape[1]]=dec[b].cpu().numpy();generated.append(arr)
        np.savez_compressed(motion_dir/f'{arm}_cfg{cfg:g}.npz',normalized_features=np.stack(generated))
        writecsv(a.out/'per_case.csv',rows);print(arm,cfg,len(rows),flush=True)
      del m;torch.cuda.empty_cache()
    (a.out/'manifest.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(dev),weights='EMA +1000',panel='8 validation source motions, 2 seeds, natural fixed P3 conditions',scales=[1,2,3,4.5],MAR=18,sampler='native DDPM',seed_rule='same seed per batch of eight, matched across arms and scales; guided DDPM uses one innovation per token per step for all scales',generated_arrays=str(motion_dir),compatibility='CFG=1 single batch reshape fixed; guided xstart combines conditional and null text predictions on a shared noisy state and uses one innovation per token, matching native guidance law'),indent=2)+'\n')
if __name__=='__main__':main()
