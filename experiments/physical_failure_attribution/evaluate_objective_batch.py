#!/usr/bin/env python3
"""Check actual batch size four Scheme 1 objective reduction."""
import argparse,json
import numpy as np
import torch
from evaluate_training_matched import *
from experiments.scheme1_joint_training.train_scheme1 import joint_terms,split_world_ankle_toe,physics_loss

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    out=ROOT/'experiments/physical_failure_attribution/results/objective_batch';out.mkdir(parents=True,exist_ok=True)
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    tr,va=panels(mn.cpu().numpy(),sd.cpu().numpy())
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval()
    rows=[]
    for arm in ('J0','J1','J2','J3'):
      for variant in ('raw','ema'):
        m,p3,_=model_for(arm,1000,variant,dev);p3.posterior.train()
        for split,records in [('train',tr),('validation',va)]:
          for batch in range(2):
            rr=records[batch*4:batch*4+4];x=torch.tensor(np.stack([r['x'] for r in rr]),device=dev);n=torch.tensor([r['n'] for r in rr],device=dev);caps=[r['caption'] for r in rr]
            for draw in range(2):
              seed=SEED+batch+100*draw+(1000 if split=='validation' else 0)
              torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
              gen=lambda off:torch.Generator(device=dev).manual_seed(seed+off)
              z=ae.encode(x);text=m.encode_text(caps);ank,toe=split_world_ankle_toe(x,n,mn,sd)
              g,s,c,d,pm=joint_terms(p3.posterior,ank,toe,n,text,gen(1),gen(2))
              la=MARDM.forward_loss(m,z,caps,n//4,geometry=g,contact_states=s)
              lb,_=physics_loss(m,ae,z.transpose(1,2),caps,n//4,n,g,s,mn,sd,p3.posterior,gen(3))
              total=la+(lb if arm in ('J1','J3') else 0)+(c+d if arm in ('J2','J3') else 0)
              rows.append(dict(arm=arm,variant=variant,split=split,batch=batch,draw=draw,ids=';'.join(r['id'] for r in rr),A=float(la),B=float(lb),C_negative=float(c),D=float(d),total=float(total)))
        writecsv(out/'per_batch.csv',rows);print(arm,variant,len(rows),flush=True);del m,p3;torch.cuda.empty_cache()
    (out/'manifest.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(dev),batch_size=4,draws_per_batch=2,batches_per_split=2,conditions='checkpoint posterior sampled via original joint_terms',scope='exact batch reduction; B C D computed for all arms for comparison and included in total only when trained. Batch means are descriptive; no independent frame or draw inference.'),indent=2)+'\n')
if __name__=='__main__':main()
