#!/usr/bin/env python3
import csv,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from analyze_ddpm_refinement import read_csv,write_csv,cluster_ci

def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 rows=read_csv(a.input);rng=np.random.default_rng(20261217);metrics=['clip_alignment','matching_distance'];absolute=[];paired=[]
 groups=sorted(set((r['arm'],int(r['steps']),r['mode']) for r in rows),key=lambda q:(q[0],q[1],q[2]))
 for arm,n,mode in groups:
  cur=[r for r in rows if r['arm']==arm and int(r['steps'])==n and r['mode']==mode]
  base=[r for r in rows if r['arm']==arm and int(r['steps'])==50 and r['mode']=='fractional']
  for metric in metrics:
   by={}
   for r in cur:
    v=float(r[metric]);by.setdefault(r['id'],[]).append(v)
   m,lo,hi,nids=cluster_ci({k:float(np.mean(v)) for k,v in by.items()},rng)
   absolute.append(dict(arm=arm,steps=n,mode=mode,metric=metric,mean=m,ci95_low=lo,ci95_high=hi,n_sources=nids))
   if (n,mode)!=(50,'fractional'):
    bm={(r['id'],r['seed']):float(r[metric]) for r in base};d={}
    for r in cur:
     k=(r['id'],r['seed'])
     if k in bm:d.setdefault(r['id'],[]).append(float(r[metric])-bm[k])
    x,xl,xh,nx=cluster_ci({k:float(np.mean(v)) for k,v in d.items()},rng)
    paired.append(dict(arm=arm,steps=n,mode=mode,reference='same_arm_50_fractional',metric=metric,paired_difference=x,ci95_low=xl,ci95_high=xh,n_sources=nx))
 write_csv(a.out.with_name('semantic_summary.csv'),absolute);write_csv(a.out.with_name('semantic_paired_differences.csv'),paired)
 for arm in sorted({r['arm'] for r in absolute}):
  for metric in metrics:
   vals=[r for r in absolute if r['arm']==arm and r['metric']==metric and r['mode']=='fractional']
   print(arm,metric,[(r['steps'],round(r['mean'],4)) for r in sorted(vals,key=lambda x:x['steps'])])
if __name__=='__main__':main()
