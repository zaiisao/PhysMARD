#!/usr/bin/env python3
"""Score saved CFG motions with the existing HumanML3D semantic evaluator.

Run from a directory containing checkpoints/t2m and glove symlinks to existing assets.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from evaluate_training_matched import *
from physmard_attention_generation_probe import semantic_scores

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');a=ap.parse_args();dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    root=Path('/disk4/jaehoon/physmard_physical_failure_attribution_20261216/cfg')
    ref=np.load('/disk4/jaehoon/physmard_scheme1_joint_training_20261216/generation/J0/J0_ema_step1000_generated.npz',allow_pickle=False)
    panel=json.loads(PANEL.read_text())['items'];inds=np.concatenate([np.flatnonzero((ref['plan']=='natural')&(ref['seed']==seed)) for seed in (2026121501,2026121502)])
    items=[panel[int(ref['panel_index'][i])] for i in inds];lengths=ref['lengths'][inds]
    tm,ts=(np.load(Path(DATA)/f'{k}.npy').astype('f') for k in ('Mean','Std'))
    em,es=(np.load(ROOT/'utils/eval_mean_std/t2m'/f'eval_{k}.npy').astype('f') for k in ('mean','std'))
    rows=[];arrays=[];all_items=[];all_lengths=[]
    for arm in ('J0','J1','J2','J3'):
      for cfg in (1.,2.,3.,4.5):
        features=np.load(root/f'{arm}_cfg{cfg:g}.npz')['normalized_features']*ts[None,None]+tm[None,None]
        arrays.extend(features);all_items.extend(items);all_lengths.extend(lengths)
        rows.extend(dict(arm=arm,cfg=cfg,id=str(ref['motion_ids'][i]),seed=int(ref['seed'][i])) for i in inds)
    scores=semantic_scores(arrays,all_items,all_lengths,em,es,dev,16)
    for row,(clip,dist) in zip(rows,scores):row.update(clip_alignment=clip,matching_distance=dist)
    writecsv(ROOT/'experiments/physical_failure_attribution/results/cfg/semantics.csv',rows)
if __name__=='__main__':main()
