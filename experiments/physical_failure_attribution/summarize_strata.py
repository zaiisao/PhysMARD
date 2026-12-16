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
