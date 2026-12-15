#!/usr/bin/env python3
"""Evaluate fixed prediction-conditioned targets across saved checkpoints.

This supplies a true source-fitting curve on the same train IDs, crops, masks,
noise, P3 draws, and teacher targets at each milestone, separate from val IDs.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery'),str(ROOT/'experiments/comprehensive_physical_failure_audit')]
from campaign import P0,INIT,AE_PATH,P3,DATA,model_state,make_records,evaluate,sha
from models.AE import AE_models
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from utils.datasets import Text2MotionDataset
from train_contact_arms import make_state
from torch.utils.data._utils.collate import default_collate

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--count',type=int,default=8);ap.add_argument('--seed',type=int,default=2026121699);a=ap.parse_args()
 dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(4);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);root=Path(a.root)
 mn_np=np.load(DATA/'Mean.npy').astype('f');sd_np=np.load(DATA/'Std.npy').astype('f');mn=torch.tensor(mn_np,device=dev);sd=torch.tensor(sd_np,device=dev)
 train=Text2MotionDataset(mn_np,sd_np,str(DATA/'train.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
 val=Text2MotionDataset(mn_np,sd_np,str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
 rng=np.random.default_rng(a.seed);ti=rng.permutation(len(train))[:a.count].tolist();vi=rng.permutation(len(val))[:a.count].tolist()
 tb=default_collate([train[i] for i in ti]);vb=default_collate([val[i] for i in vi])
 tc,tm,tl=tb;vc,vm,vl=vb;tids=[str(train.name_list[i]) for i in ti];vids=[str(val.name_list[i]) for i in vi]
 if set(tids)&set(vids):raise RuntimeError('train and val source IDs overlap')
 p0=torch.load(P0,map_location='cpu',weights_only=False);init=torch.load(INIT,map_location='cpu',weights_only=False)
 model=model_state(p0,init).to(dev).eval();teacher=model_state(p0,init).to(dev).eval().requires_grad_(False);del init
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True);ae.eval().requires_grad_(False)
 p3=P3PosteriorConditioner(P3,ROOT/'configs/physmard_p3_scheme2_adaptation.json',dev)
 source=make_records(tm,tc,tl,tids,teacher,ae,p3,mn,sd,dev,a.seed+1);held=make_records(vm,vc,vl,vids,teacher,ae,p3,mn,sd,dev,a.seed+2)
 np.savez_compressed(out/'fixed_contexts.npz',train_ids=np.array(tids),val_ids=np.array(vids),train_base=source['base'].numpy(),train_target=source['target'].numpy(),train_mask=source['mask'].numpy(),train_geometry=source['geometry'].numpy(),train_states=source['states'].numpy(),train_lengths=source['lengths'].numpy(),val_base=held['base'].numpy(),val_target=held['target'].numpy(),val_mask=held['mask'].numpy(),val_geometry=held['geometry'].numpy(),val_states=held['states'].numpy(),val_lengths=held['lengths'].numpy())
 rows=[];manifest=[]
 for arm in 'ABC':
  for step in (0,100,300,1000):
   ckpath=root/f'arm_{arm}'/f'checkpoint_{step:06d}.pt'
   if not ckpath.exists():continue
   ck=torch.load(ckpath,map_location='cpu',weights_only=False);state=model.state_dict()
   variants=('raw','ema') if step>0 else ('raw',)
   for variant in variants:
    weights=ck['raw'] if variant=='raw' else ck['ema']
    for n,v in weights.items():state[n]=v.to(device=dev,dtype=state[n].dtype)
    model.load_state_dict(state,strict=True);model.eval()
    for split,rec in [('train_split_calibration',source),('heldout_val',held)]:
     rr=evaluate(model,rec,ae,mn,sd,dev,f'{arm}_{variant}_{split}')
     for q in rr:q.update(step=step,checkpoint_sha256=sha(ckpath),split=split,weight_variant=variant)
     rows.extend(rr)
   manifest.append(dict(arm=arm,step=step,path=str(ckpath),sha256=sha(ckpath),bytes=ckpath.stat().st_size))
   del ck
 with (out/'fixed_curve_per_motion.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 sums=[]
 for arm in 'ABC':
  for step in (0,100,300,1000):
   for variant in ('raw','ema'):
    for split in ('train_split_calibration','heldout_val'):
     rr=[r for r in rows if r['arm']==f'{arm}_{variant}_{split}' and int(r['step'])==step]
     valx=np.asarray([float(r['prediction_recovery']) for r in rr if np.isfinite(float(r['prediction_recovery']))])
     if len(valx):sums.append(dict(arm=arm,step=step,weight_variant=variant,split=split,n=len(valx),mean_recovery=float(valx.mean()),median_recovery=float(np.median(valx)),positive=int((valx>0).sum()),feasible=sum(int(r['feasible']) for r in rr)))
 with (out/'fixed_curve_summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(sums[0]));w.writeheader();w.writerows(sums)
 meta=dict(seed=a.seed,train_ids=tids,val_ids=vids,disjoint=not bool(set(tids)&set(vids)),test_accessed=False,p0_sha256=sha(P0),ae_sha256=sha(AE_PATH),p3_sha256=p3.checkpoint_sha256,checkpoints=manifest,teacher_target='frozen P0 EMA x0 prediction; physical target uses same coherent x0 + clean context and smooth fixed-intent support oracle; target fixed across all scored checkpoints',rng='fixed per-split replay in MARDM.forward_loss; identical source/validation contexts across checkpoints')
 (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(dict(manifest=meta,summary=sums),indent=2))
if __name__=='__main__':main()
