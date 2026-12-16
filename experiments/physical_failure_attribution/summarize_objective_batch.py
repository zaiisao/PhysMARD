#!/usr/bin/env python3
"""Describe matched batch reductions without treating batches as independent motions."""
import csv
from collections import defaultdict
import numpy as np
from summarize import ROOT,write
p=ROOT/'results/objective_batch'
g=defaultdict(list)
for r in csv.DictReader((p/'per_batch.csv').open()):
    g[r['arm'],r['variant'],r['split']].append(r)
rows=[]
for (arm,var,split),rr in g.items():
    for metric in ('A','B','C_negative','D','total'):
        a=np.array([float(r[metric]) for r in rr])
        rows.append(dict(arm=arm,variant=var,split=split,metric=metric,n_batches=len(rr),mean=float(a.mean()),minimum=float(a.min()),maximum=float(a.max())))
write(p/'summary.csv',rows)
