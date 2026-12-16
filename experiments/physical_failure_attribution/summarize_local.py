#!/usr/bin/env python3
"""Summarize temporary fits, clustering validation results by target motion."""
import csv
from collections import defaultdict
import numpy as np
from summarize import ROOT,finite,stats,write
p=ROOT/'results/local_objectives'
metrics=('A','B','parameter_l2','fixed_stick_support_speed_mps','root_travel_m','root_foot_cancellation_ratio','whole_body_speed_mps','pose_rms_to_reference_m')
groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
for r in csv.DictReader((p/'per_case.csv').open()):
    for m in metrics:
      v=finite(r.get(m))
      if v is not None:groups[r['mode'],r['role'],r['step']][m][r['id']].append(v)
rows=[];pairs=[]
for (mode,role,step),ms in groups.items():
    for m,by in ms.items():
      n,mu,lo,hi=stats([np.mean(v) for v in by.values()])
      rows.append(dict(mode=mode,role=role,step=step,metric=m,n_sources=n,mean=mu,ci_low=lo,ci_high=hi))
    if role=='fit_source' and step!='0':
      for m,by in ms.items():
        base=groups[mode,role,'0'][m]
        ds=[np.mean(by[i])-np.mean(base[i]) for i in by.keys()&base.keys()]
        n,mu,lo,hi=stats(ds);pairs.append(dict(contrast=mode+' minus initial',role=role,step=step,metric=m,n_sources=n,mean_delta=mu,ci_low=lo,ci_high=hi))
for role,step in [('fit_source','20'),('new_noise','20'),('validation','20')]:
    for a,b in [('A+B','A'),('B','A+B')]:
      for m in metrics:
        aa=groups[a,role,step][m];bb=groups[b,role,step][m]
        ds=[np.mean(aa[i])-np.mean(bb[i]) for i in aa.keys()&bb.keys()]
        n,mu,lo,hi=stats(ds);pairs.append(dict(contrast=a+' minus '+b,role=role,step=step,metric=m,n_sources=n,mean_delta=mu,ci_low=lo,ci_high=hi))
write(p/'summary.csv',rows);write(p/'paired_contrasts.csv',pairs)
