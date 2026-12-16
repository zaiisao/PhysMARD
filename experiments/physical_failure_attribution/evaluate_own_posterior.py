#!/usr/bin/env python3
"""Measure estimators under each checkpoint's own training posterior."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from evaluate_training_matched import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    out=ROOT/'experiments/physical_failure_attribution/results/own_posterior';out.mkdir(parents=True,exist_ok=True)
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    tr,va=panels(mn.cpu().numpy(),sd.cpu().numpy())
    fixed=np.load(ROOT/'experiments/physical_failure_attribution/results/training_matched/fixed_conditions.npz',allow_pickle=False)
    fi={str(x):i for i,x in enumerate(fixed['ids'])}
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval()
    rows=[]
    for arm in ('J0','J1','J2','J3'):
      for variant in ('raw','ema'):
        m,p3,_=model_for(arm,1000,variant,dev)
        for r0 in tr+va:
          r=dict(r0);i=fi[r['id']];r['eval_g']=fixed['geometry'][i];r['eval_s']=fixed['states'][i,:,:r['n']]
          seed=SEED+sum(map(ord,r['id']));torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
          x=torch.tensor(r['x'][None],device=dev);n=torch.tensor([r['n']],device=dev)
          with torch.no_grad():g,s=p3.sample(x,n,m.encode_text([r['caption']]),mn,sd)
          r['g']=g[0].cpu().numpy();r['s']=s[0,:,:r['n']].cpu().numpy();r['condition_source']='checkpoint_posterior_sample'
          rows.extend(evaluate(m,p3,ae,r,mn,sd,dev,arm,1000,variant))
        writecsv(out/'per_case.csv',rows);print(arm,variant,len(rows),flush=True)
        del m,p3;torch.cuda.empty_cache()
    (out/'manifest.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(dev),panel='same 8 training and 8 validation motions',conditions='each checkpoint posterior sampled on reference motion with matched RNG; external P3 conditions retained for independent physical scoring',weights='raw and EMA generator; checkpoint posterior has one stored version',estimators='same as training_matched'),indent=2)+'\n')
if __name__=='__main__':main()
