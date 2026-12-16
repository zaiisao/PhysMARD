#!/usr/bin/env python3
"""Summarize controlled masks and exploratory source categories."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from summarize import ROOT,finite,stats,write,METRICS
R=ROOT/'results'
def run(path,keys,metrics,out):
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in csv.DictReader(path.open()):
      k=tuple(r.get(x,'') for x in keys)
      for m in metrics:
        v=finite(r.get(m))
        if v is not None:groups[k][m][r['id']].append(v)
    rows=[]
    for k,ms in groups.items():
      for m,by in ms.items():
        n,mu,lo,hi=stats([np.mean(v) for v in by.values()])
        rows.append(dict(zip(keys,k))|dict(metric=m,n=n,mean=mu,ci_low=lo,ci_high=hi))
    write(out,rows)
if __name__=='__main__':
    extra=[f'{s}_{v}' for s in ('stick','slide','air') for v in ('speed_mps','height_m','transitions')]
    run(R/'masks/per_case.csv',['arm','timestep','mask_ratio','estimator'],METRICS+extra,R/'masks/summary.csv')
    run(R/'masks/per_case.csv',['arm','category','timestep','mask_ratio','estimator'],['fixed_stick_support_speed_mps','root_travel_m','root_foot_cancellation_ratio']+extra,R/'masks/category_summary.csv')
    run(R/'training_matched/per_case.csv',['arm','step','variant','split','category','estimator','physical_timestep'],['fixed_stick_support_speed_mps','root_travel_m','root_foot_cancellation_ratio','native_loss','B_scheme1_nll'],R/'training_matched/category_summary.csv')
    groups=defaultdict(dict)
    for r in csv.DictReader((R/'masks/per_case.csv').open()):
      k=(r['arm'],r['timestep'],r['mask_ratio'],r['estimator']);groups[k][r['id']]=r
    out=[]
    for k,by in groups.items():
      arm,*rest=k
      if arm not in ('J1','J3'):continue
      ctl={'J1':'J0','J3':'J2'}[arm];base=groups[(ctl,*rest)]
      for metric in ('fixed_stick_support_speed_mps','root_travel_m','root_foot_cancellation_ratio','stick_speed_mps','slide_speed_mps','air_speed_mps'):
        vals=[]
        for i in by.keys()&base.keys():
          a=finite(by[i].get(metric));b=finite(base[i].get(metric))
          if a is not None and b is not None:vals.append(a-b)
        if vals:
          n,mu,lo,hi=stats(vals);out.append(dict(arm=arm,control=ctl,timestep=rest[0],mask_ratio=rest[1],estimator=rest[2],metric=metric,n=n,mean_delta=mu,ci_low=lo,ci_high=hi))
    write(R/'masks/paired_contrasts.csv',out)
