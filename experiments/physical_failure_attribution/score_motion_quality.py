#!/usr/bin/env python3
"""Measure temporal amplitude and skeletal guardrails on saved CFG motions."""
import argparse,json
import numpy as np
import torch
from evaluate_training_matched import *

BONES=[(0,2),(2,5),(5,8),(8,11),(0,1),(1,4),(4,7),(7,10),(0,3),(3,6),(6,9),(9,12),(12,15),(9,14),(14,17),(17,19),(19,21),(9,13),(13,16),(16,18),(18,20)]
def measures(j,ref,n):
    j=j[:n];ref=ref[:n];pose=j-j[:,0:1];bone=np.stack([np.linalg.norm(j[:,a]-j[:,b],axis=-1) for a,b in BONES],axis=-1)
    rb=np.stack([np.linalg.norm(ref[:,a]-ref[:,b],axis=-1) for a,b in BONES],axis=-1)
    return dict(pose_temporal_rms_m=float(np.sqrt(np.mean((pose-pose.mean(0))**2))),
      root_vertical_range_m=float(np.ptp(j[:,0,1])),
      joint_penetration_fraction=float(np.mean(j[:,:,1]<-.001)),
      joint_penetration_max_m=float(np.maximum(-j[:,:,1],0).max()),
      bone_length_rmse_to_reference_m=float(np.sqrt(np.mean((bone-rb)**2))),
      bone_length_temporal_std_m=float(bone.std(0).mean()))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');a=ap.parse_args();dev=torch.device(a.device);torch.cuda.set_device(dev)
    ref=np.load('/disk4/jaehoon/physmard_scheme1_joint_training_20261216/generation/J0/J0_ema_step1000_generated.npz',allow_pickle=False)
    items=json.loads(PANEL.read_text())['items'];inds=np.concatenate([np.flatnonzero((ref['plan']=='natural')&(ref['seed']==seed)) for seed in (2026121501,2026121502)])
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    refs=[]
    for i in inds:
      item=items[int(ref['panel_index'][i])];mid=str(ref['motion_ids'][i])
      r=prep(mid,item['caption'],item['category'],'validation',motion(mid),int(item['reference_crop_start']),int(ref['lengths'][i]),mn.cpu().numpy(),sd.cpu().numpy())
      refs.append(recover_from_ric(torch.tensor(r['x'][None],device=dev)*sd+mn,22)[0].cpu().numpy())
    rows=[];root=Path('/disk4/jaehoon/physmard_physical_failure_attribution_20261216/cfg')
    for arm in ('J0','J1','J2','J3'):
      for cfg in (1.,2.,3.,4.5):
        x=torch.tensor(np.load(root/f'{arm}_cfg{cfg:g}.npz')['normalized_features'],device=dev)
        jj=recover_from_ric(x*sd+mn,22).cpu().numpy()
        for b,i in enumerate(inds):
          rows.append(dict(arm=arm,cfg=cfg,id=str(ref['motion_ids'][i]),seed=int(ref['seed'][i]),**measures(jj[b],refs[b],int(ref['lengths'][i]))))
    writecsv(ROOT/'experiments/physical_failure_attribution/results/cfg/motion_quality.csv',rows)
if __name__=='__main__':main()
