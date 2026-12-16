#!/usr/bin/env python3
"""Monte Carlo estimates of Scheme 1 A/B/C/D under checkpoint posterior draws."""
import argparse,json
import numpy as np
import torch
from evaluate_training_matched import *
from experiments.scheme1_joint_training.train_scheme1 import joint_terms,split_world_ankle_toe

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    out=ROOT/'experiments/physical_failure_attribution/results/objective';out.mkdir(parents=True,exist_ok=True)
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    tr,va=panels(mn.cpu().numpy(),sd.cpu().numpy());fixed=np.load(ROOT/'experiments/physical_failure_attribution/results/training_matched/fixed_conditions.npz',allow_pickle=False)
    fi={str(x):i for i,x in enumerate(fixed['ids'])}
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval()
    rows=[]
    for arm in ('J0','J1','J2','J3'):
      for variant in ('raw','ema'):
        m,p3,_=model_for(arm,1000,variant,dev);p3.posterior.train()
        for r in tr+va:
          x=torch.tensor(r['x'][None],device=dev);n=torch.tensor([r['n']],device=dev);tl=n//4
          z=ae.encode(x);text=m.encode_text([r['caption']]);ank,toe=split_world_ankle_toe(x,n,mn,sd)
          for draw in range(2):
            seed=SEED+sum(map(ord,r['id']))+10000*draw
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            gr=torch.Generator(device=dev).manual_seed(seed+1);pr=torch.Generator(device=dev).manual_seed(seed+2)
            g,s,c,d,pm=joint_terms(p3.posterior,ank,toe,n,text,gr,pr)
            la=MARDM.forward_loss(m,z,[r['caption']],tl,geometry=g,contact_states=s)
            tt=torch.randint(m.DiffMLPs.train_diffusion.num_timesteps,(1,),device=dev)
            ix,xt,t,cond=m.full_mask_probe(z.transpose(1,2),[r['caption']],tl,tt,g,s)
            pred=m.DiffMLPs.ddim_x0(xt,t,cond,reduced_steps=0)
            clean=z.transpose(1,2).reshape(-1,512).clone();clean[ix]=pred
            dec=PhysMARD.decoder_time_major(ae.decode(clean.reshape(1,49,512).transpose(1,2))).float()
            lb,terms=m.physics_nll(dec,None,n,mn,sd,sequence_t=tt,geometry=g,contact_states=s,contact_calibration=p3.posterior.scales())
            total=la+(lb if arm in ('J1','J3') else 0)+(c+d if arm in ('J2','J3') else 0)
            rows.append(dict(arm=arm,variant=variant,id=r['id'],split=r['split'],draw=draw,timestep=int(tt),A=float(la),B=float(lb),C_negative=float(c),D=float(d),total=float(total),kl_raw=float(pm['kl_raw']),**{k:float(v) for k,v in terms.items() if torch.is_tensor(v) and v.numel()==1}))
        writecsv(out/'per_case.csv',rows);print(arm,variant,len(rows),flush=True);del m,p3;torch.cuda.empty_cache()
    (out/'manifest.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(dev),draws_per_source=2,weights='raw and EMA +1000',estimator='exact joint_terms and native A, uniform sequence timestep and Scheme1 B; per motion batch size one, fresh posterior and noise draws',signs='C_negative is already negated, total A+B+C_negative+D for J3; absent terms omitted for other arms'),indent=2)+'\n')
if __name__=='__main__':main()
