#!/usr/bin/env python3
"""Summarize objective draws at the source-motion level."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from summarize import ROOT,finite,stats,write
p=ROOT/'results/objective'
groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
for r in csv.DictReader((p/'per_case.csv').open()):
    key=(r['arm'],r['variant'],r['split'])
    for m in ('A','B','C_negative','D','total','kl_raw','contact_height_residual','contact_pitch_residual','contact_velocity_residual'):
        v=finite(r.get(m))
        if v is not None:groups[key][m][r['id']].append(v)
rows=[]
for key,ms in groups.items():
    for m,by in ms.items():
        n,mu,lo,hi=stats([np.mean(v) for v in by.values()])
        rows.append(dict(arm=key[0],variant=key[1],split=key[2],metric=m,n=n,mean=mu,ci_low=lo,ci_high=hi))
write(p/'summary.csv',rows)
