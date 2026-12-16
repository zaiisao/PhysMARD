#!/usr/bin/env python3
"""Track clean assembled MAR outputs; vary inner sampler and outer iteration count."""
import argparse,json,types
from pathlib import Path
import numpy as np
import torch
from evaluate_training_matched import *
from models.foot_contact.manuscript_posterior import ffbs_sample

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');ap.add_argument('--out',type=Path,default=ROOT/'experiments/physical_failure_attribution/results/rollout');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True)
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval()
    ref=np.load('/disk4/jaehoon/physmard_scheme1_joint_training_20261216/generation/J0/J0_ema_step1000_generated.npz',allow_pickle=False)
    items=json.loads(PANEL.read_text())['items'];rows=[]
    store=Path('/disk4/jaehoon/physmard_physical_failure_attribution_20261216/rollout');store.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
      for arm in ('J0','J1','J2','J3'):
        m,p3,_=model_for(arm,1000,'ema',dev);m.eval();ds=m.DiffMLPs;original_sample=ds.sample
        cache={};iteration=[0];sampler=['DDPM'];count=[18]
        def cfg(self,latents,cond_vector,padding_mask,cfg=1,mask=None,force_mask=False,hard_pseudo_reorder=False,contact=None):
          assert cfg==1 and mask is not None
          h=self.forward(latents,cond_vector,padding_mask,force_mask=force_mask,contact=contact)
          out=latents.clone();out[mask]=self.DiffMLPs.sample(h[mask],1,1)
          k=iteration[0];iteration[0]+=1
          if k in (0,count[0]//2,count[0]-1):cache[k]=out.detach().clone()
          return out
        def sample(self,z,temperature=1.,cfg=1.):
          if sampler[0]=='DDPM':return original_sample(z,temperature,cfg)
          noise=torch.randn(z.shape[0],self.in_channels,device=z.device)
          return self.gen_diffusion.ddim_sample_loop(self.net,noise.shape,noise=noise,clip_denoised=False,model_kwargs=dict(c=z),device=z.device,eta=0.)
        m.forward_with_CFG=types.MethodType(cfg,m);ds.sample=types.MethodType(sample,ds)
        for seed in (2026121501,2026121502):
          inds=np.flatnonzero((ref['plan']=='natural')&(ref['seed']==seed));ns=ref['lengths'][inds].astype(int);L=int(max(ns));b=len(inds)
          caps=[items[int(ref['panel_index'][i])]['caption'] for i in inds];tl=torch.tensor(ns//4,device=dev)
          fg=torch.tensor(ref['geometry'][inds],device=dev);fs=torch.tensor(ref['contact_states'][inds,:,:L].astype('int64'),device=dev)
          text=m.encode_text(caps);sides=torch.arange(2,device=dev).repeat(b);side_text=text.repeat_interleave(2,0)
          torch.manual_seed(seed+700);torch.cuda.manual_seed_all(seed+700)
          mu,chol=p3.posterior.geometry_population(side_text,sides)
          pg=(mu+(chol@torch.randn_like(mu).unsqueeze(-1)).squeeze(-1)).reshape(b,12)
          init,edges=p3.posterior.contact_prior(side_text,pg.reshape(b*2,6),sides,L)
          lengths=torch.tensor(ns,device=dev).repeat_interleave(2);frame=init.new_zeros((b*2,L,7))
          ps=ffbs_sample(init,frame,edges,lengths,1)[0].reshape(b,2,L)
          np.savez_compressed(store/f'{arm}_{seed}_prior.npz',geometry=pg.cpu().numpy(),states=ps.cpu().numpy())
          refs=[]
          for q,i in enumerate(inds):
            mid=str(ref['motion_ids'][i]);item=items[int(ref['panel_index'][i])]
            r=prep(mid,caps[q],item['category'],'validation',motion(mid),int(item['reference_crop_start']),int(ns[q]),mn.cpu().numpy(),sd.cpu().numpy())
            xx=torch.tensor(r['x'][None],device=dev);refs.append(recover_from_ric(xx*sd+mn,22)[0].cpu().numpy())
          for condition,inner,outer in [('fixed_P3','DDPM',18),('fixed_P3','DDPM',10),('fixed_P3','DDIM',18),('fixed_P3','DDIM',10),('text_prior','DDPM',18)]:
            sampler[0]=inner;count[0]=outer;iteration[0]=0;cache.clear()
            g,s=(fg,fs) if condition=='fixed_P3' else (pg,ps)
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            z=m.generate(caps,tl,timesteps=outer,cond_scale=1,geometry=g,contact_states=s)
            for k,seq in sorted(cache.items()):
              decoded=PhysMARD.decoder_time_major(ae.decode(seq.transpose(1,2))).float()
              jj=recover_from_ric(decoded*sd+mn,22).cpu().numpy()
              for q,i in enumerate(inds):
                rows.append(dict(arm=arm,variant='ema',id=str(ref['motion_ids'][i]),seed=seed,condition=condition,inner=inner,outer=outer,mar_pass=k,**metric(jj[q],refs[q],fs[q].cpu().numpy(),fg[q].cpu().numpy(),int(ns[q]))))
        writecsv(a.out/'per_case.csv',rows);print(arm,len(rows),flush=True)
        del m,p3;torch.cuda.empty_cache()
    (a.out/'manifest.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(dev),panel='8 validation motions, 2 seeds',weights='EMA +1000',cfg=1,conditions='fixed P3 or each checkpoint text geometry population and contact prior; prior conditions shared RNG',samplers='native DDPM vs deterministic DDIM eta=0, 50 inner steps, 10 vs 18 outer passes',outputs='clean sampled token latents assembled after selected MAR passes; not noisy intermediate diffusion states',prior_arrays=str(store),scoring='fixed external P3 geometry and contact states for all conditions',limits='MAR schedule depends on total passes; comparisons are factorial, but sampler and outer changes can interact.'),indent=2)+'\n')
if __name__=='__main__':main()
