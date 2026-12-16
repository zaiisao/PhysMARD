#!/usr/bin/env python3
"""Compare coupled guidance with native DDPM token sampling on identical noise."""
import argparse,json
from unittest.mock import patch
import numpy as np
import torch
from evaluate_training_matched import *

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    m,_,_=model_for('J3',1000,'ema',dev);m.eval()
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    _,val=panels(mn.cpu().numpy(),sd.cpu().numpy());r=val[0]
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval()
    x=torch.tensor(r['x'][None],device=dev);z=ae.encode(x).transpose(1,2);n=r['n'];tl=torch.tensor([n//4],device=dev)
    g=torch.tensor(r['g'][None],device=dev);sp=np.zeros((1,2,196),np.int64);sp[0,:,:n]=r['s'];s=torch.tensor(sp,device=dev)
    ix,xt,t,h=m.full_mask_probe(z,[r['caption']],tl,torch.tensor([25],device=dev),g,s)
    pad=torch.arange(49,device=dev)[None]>=tl[:,None];inp=torch.where(pad[...,None],torch.zeros_like(z),m.mask_latent.repeat(1,49,1))
    u=m.forward(inp,m.encode_text([r['caption']]),pad,force_mask=True,contact=m.contact_tokens(g,s,pad))[0,ix]
    h=h[:3];u=u[:3];net=m.DiffMLPs.net;diff=m.DiffMLPs.gen_diffusion
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    init=torch.randn(3,512,device=dev);innov=[torch.randn_like(init) for _ in range(diff.num_timesteps)]
    rows=[]
    for scale in (1.,2.,4.5):
      def run(fn,noise,kwargs,doubled):
        i=[0]
        def draw(x,*args,**kw):
          v=innov[i[0]];i[0]+=1
          return torch.cat([v,v]) if doubled else v
        with patch('torch.randn_like',side_effect=draw):
          out=diff.p_sample_loop(fn,noise.shape,noise,clip_denoised=False,model_kwargs=kwargs,progress=False)
        assert i[0]==diff.num_timesteps
        return out
      native=run(net.forward_with_cfg,torch.cat([init,init]),dict(c=torch.cat([h,u]),cfg_scale=scale),True)[:3]
      def guided(x,t):
        if scale==1:return net(x,t,c=h)
        f,v=net(torch.cat([x,x]),torch.cat([t,t]),c=torch.cat([h,u])).chunk(2)
        return v+scale*(f-v)
      coupled=run(guided,init,{},False)
      rows.append(dict(scale=scale,max_abs=float((native-coupled).abs().max()),rms=float((native-coupled).square().mean().sqrt())))
    out=ROOT/'experiments/physical_failure_attribution/results/cfg/parity.json'
    out.write_text(json.dumps(dict(device=torch.cuda.get_device_name(dev),comparison='native doubled CFG token chain vs coupled single batch chain; identical initial state and innovations',results=rows),indent=2)+'\n')
    print(rows)
if __name__=='__main__':main()
