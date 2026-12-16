#!/usr/bin/env python3
"""Inference-only refinement of native 50-step DDPM, using existing attribution helpers."""
import argparse, json, sys, types, csv
from pathlib import Path
import numpy as np
import torch


def schedule(base, n):
    a=np.asarray(base.alphas_cumprod,dtype=np.float64)
    assert len(a)==50 and np.all(np.diff(a)<0)
    # Preserve every trained knot when n is a multiple of 50. Interpolate log alpha.
    grid=np.linspace(-1,49,n+1)[1:]
    ac=np.exp(np.interp(grid,np.arange(-1,50),np.log(np.r_[1.,a])))
    prev=np.r_[1.,ac[:-1]]; beta=1-ac/prev
    var=beta*(1-prev)/(1-ac)
    c0=beta*np.sqrt(prev)/(1-ac); ct=(1-prev)*np.sqrt(1-beta)/(1-ac)
    return grid,ac,c0,ct,var


def sample(dd,h,n,initial,innov,mode='fractional'):
    grid,ac,c0,ct,var=schedule(dd.gen_diffusion,n)
    x=initial.clone(); kind=dd.gen_diffusion.model_mean_type.name
    for i in range(n-1,-1,-1):
        tval=max(0.,grid[i]); tval=round(tval) if mode=='nearest' else tval
        t=torch.full((len(x),),tval,device=x.device,dtype=torch.float32)
        y=dd.net(x,t,c=h)
        if kind=='EPSILON': y=(x-np.sqrt(1-ac[i])*y)/np.sqrt(ac[i])
        elif kind!='START_X': raise ValueError(kind)
        x=c0[i]*y+ct[i]*x
        if i: x=x+np.sqrt(var[i])*innov(i)
    return x


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--steps',nargs='+',type=int,default=[50,100,250,500,1000]);p.add_argument('--arms',nargs='+',default=['J0','J2','J3']);p.add_argument('--out',type=Path,required=True);p.add_argument('--nearest-control',action='store_true');p.add_argument('--official-checkpoint',type=Path,default=Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar'));a=p.parse_args()
    root=Path.cwd();sys.path.insert(0,str(root/'experiments/physical_failure_attribution'))
    import evaluate_training_matched as e
    from models.MARDM import MARDM_models
    dev=torch.device(a.device);torch.cuda.set_device(dev);a.out.mkdir(parents=True,exist_ok=True)
    mn=torch.tensor(np.load(Path(e.DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(e.DATA)/'Std.npy').astype('f'),device=dev)
    ae=e.AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(e.AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval()
    ref=np.load('/disk4/jaehoon/physmard_scheme1_joint_training_20261216/generation/J0/J0_ema_step1000_generated.npz',allow_pickle=False)
    items=json.loads(e.PANEL.read_text())['items'];rows=[];parity=[]
    for arm in a.arms:
      if arm == 'MARDM_EPS':
        checkpoint=torch.load(a.official_checkpoint,map_location='cpu',weights_only=False)
        m=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text').to(dev)
        state=checkpoint.get('ema_mardm',checkpoint.get('mardm'))
        if state is None: raise KeyError('official checkpoint has neither ema_mardm nor mardm')
        missing,unexpected=m.load_state_dict(state,strict=False)
        if unexpected or any(not k.startswith('clip_model.') for k in missing): raise RuntimeError(f'official checkpoint mismatch: missing={missing}, unexpected={unexpected}')
        m.eval()
      else:
        m,_,_=e.model_for(arm,1000,'ema',dev);m.eval()
      dd=m.DiffMLPs
      assert len(dd.train_diffusion.alphas_cumprod)==50
      assert np.allclose(dd.train_diffusion.alphas_cumprod,dd.gen_diffusion.alphas_cumprod)
      assert dd.gen_diffusion.model_var_type.name=='FIXED_SMALL'
      # Compare custom 50-step loop with native p_sample at identical RNG state.
      h=torch.randn(4,dd.net.cond_embed.in_features,device=dev);x=torch.randn(4,dd.in_channels,device=dev)
      state=torch.cuda.get_rng_state(dev)
      with torch.no_grad():
        native=dd.gen_diffusion.p_sample_loop(dd.net.forward,x.shape,x.clone(),clip_denoised=False,model_kwargs={'c':h},progress=False,temperature=1.)
        torch.cuda.set_rng_state(state,dev)
        custom=sample(dd,h,50,x,lambda i:torch.randn_like(x))
      err=float((native-custom).abs().max());parity.append(dict(arm=arm,max_abs=err));(a.out/'parity.json').write_text(json.dumps(parity,indent=2))
      if not torch.allclose(native,custom,atol=2e-4,rtol=2e-4): raise RuntimeError(f'Native parity failed: {err}')
      for n,mode in [(n,'fractional') for n in a.steps]+([(250,'nearest')] if a.nearest_control else []):
        for seed in (2026121501,2026121502):
          inds=np.flatnonzero((ref['plan']=='natural')&(ref['seed']==seed));ns=ref['lengths'][inds].astype(int);L=int(max(ns));caps=[items[int(ref['panel_index'][i])]['caption'] for i in inds];gs=ref['geometry'][inds];ss=ref['contact_states'][inds,:,:L].astype('int64')
          stage=[0]
          def safe_cfg(self,latents,cond_vector,padding_mask,cfg=1,mask=None,force_mask=False,hard_pseudo_reorder=False,contact=None):
            assert cfg==1 and mask is not None and not force_mask and not hard_pseudo_reorder
            h=self.forward(latents,cond_vector,padding_mask,contact=contact)[mask];stage[0]+=1
            # Separate per-stage RNG from MAR masking RNG; same initial noise across resolutions.
            g=torch.Generator(device=dev).manual_seed(seed+100003*stage[0]);x=torch.randn((len(h),dd.in_channels),device=dev,generator=g)
            # Independent Gaussian innovations with deterministic step seeds.
            fine=1000
            assert fine%n==0
            def innovation(i):
                k=fine//n; gg=torch.Generator(device=dev).manual_seed(seed+100003*stage[0]+10000019+i*k)
                # independent innovations across steps; not a Brownian-coupled comparison
                return torch.randn(x.shape,device=dev,generator=gg)
            tokens=sample(dd,h,n,x,innovation,mode);out=latents.clone();out[mask]=tokens;return out
          m.forward_with_CFG=types.MethodType(safe_cfg,m)
          torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
          with torch.no_grad():
            z=(m.generate(caps,torch.tensor(ns//4,device=dev),timesteps=18,cond_scale=1.) if arm == 'MARDM_EPS' else m.generate(caps,torch.tensor(ns//4,device=dev),timesteps=18,cond_scale=1.,geometry=torch.tensor(gs,device=dev),contact_states=torch.tensor(ss,device=dev)));dec=e.PhysMARD.decoder_time_major(ae.decode(z)).float();jj=e.recover_from_ric(dec*sd+mn,22).cpu().numpy()
          np.savez_compressed(a.out/f'{arm}_{n}_{mode}_{seed}.npz',normalized_features=dec.cpu().numpy(),lengths=ns,ids=ref['motion_ids'][inds])
          for b,i in enumerate(inds):
            mid=str(ref['motion_ids'][i]);item=items[int(ref['panel_index'][i])];length=int(ns[b]);r=e.prep(mid,caps[b],item['category'],'validation',e.motion(mid),int(item['reference_crop_start']),length,mn.cpu().numpy(),sd.cpu().numpy());xx=torch.tensor(r['x'][None],device=dev);refj=e.recover_from_ric(xx*sd+mn,22)[0].cpu().numpy()
            rows.append(dict(arm=arm,steps=n,mode=mode,id=mid,seed=seed,**e.metric(jj[b],refj,ss[b],gs[b],length)))
          e.writecsv(a.out/'per_case.csv',rows);print(arm,n,mode,seed,flush=True)
      del m,dd;torch.cuda.empty_cache()
    (a.out/'manifest.json').write_text(json.dumps(dict(steps=a.steps,arms=a.arms,cfg=1,MAR=18,interpolation='piecewise log cumulative alpha; fractional original timestep; clamp below t=0',rng='matched initial noise per MAR stage; innovations not fully coupled across resolutions',panel='existing eight validation sources, two seeds, fixed P3'),indent=2))

if __name__=='__main__':main()
