#!/usr/bin/env python3
"""Paired source-ID bootstrap contrasts for fixed-context target recovery."""
import argparse,csv
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--bootstrap',type=int,default=4000);a=p.parse_args()
 with open(a.input) as f: rows=list(csv.DictReader(f))
 out=[];rng=np.random.default_rng(20261217)
 for split in ('train_split_calibration','heldout_val'):
  for variant in ('raw','ema'):
   for step in (0,100,300,1000):
    for contrast,xarm,yarm in (('B-A','B','A'),('C-A','C','A'),('C-B','C','B')):
     x={r['id']:float(r['prediction_recovery']) for r in rows if r['split']==split and r['weight_variant']==variant and r['arm']==f'{xarm}_{variant}_{split}' and int(r['step'])==step}
     y={r['id']:float(r['prediction_recovery']) for r in rows if r['split']==split and r['weight_variant']==variant and r['arm']==f'{yarm}_{variant}_{split}' and int(r['step'])==step}
     ids=sorted(x.keys()&y.keys());v=np.array([x[i]-y[i] for i in ids],dtype=float)
     if len(v)==0:continue
     b=v[rng.integers(len(v),size=(a.bootstrap,len(v)))].mean(axis=1)
     out.append(dict(split=split,variant=variant,step=step,contrast=contrast,n_sources=len(v),mean_difference=v.mean(),ci_low=np.quantile(b,.025),ci_high=np.quantile(b,.975)))
 Path(a.output).parent.mkdir(parents=True,exist_ok=True)
 with open(a.output,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
if __name__=='__main__':main()
