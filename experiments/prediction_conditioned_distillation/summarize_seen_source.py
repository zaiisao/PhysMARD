#!/usr/bin/env python3
"""Paired source-bootstrap contrasts for the optimizer-history replay panel."""
import argparse,csv
from collections import defaultdict
from pathlib import Path
import numpy as np

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--bootstrap',type=int,default=10000);ap.add_argument('--seed',type=int,default=2026121624);a=ap.parse_args()
 rows=list(csv.DictReader(open(a.input)));by=defaultdict(dict)
 for r in rows:
  by[(r['step'],r['weight_variant'],r['split'],r['arm'][0])][r['id']]=float(r['prediction_recovery'])
 rng=np.random.default_rng(a.seed);out=[]
 for (step,variant,split,arm),left in sorted(by.items()):
  if arm=='A':continue
  for control in ('A','B'):
   if arm==control:continue
   right=by.get((step,variant,split,control),{})
   ids=sorted(set(left)&set(right))
   if not ids:continue
   d=np.array([left[k]-right[k] for k in ids],dtype=float)
   draws=np.empty(a.bootstrap)
   for j in range(a.bootstrap):draws[j]=np.mean(d[rng.integers(0,len(d),len(d))])
   out.append(dict(step=int(step),weight_variant=variant,split=split,contrast=f'{arm}-{control}',n_sources=len(ids),mean_difference=float(d.mean()),median_difference=float(np.median(d)),ci95_low=float(np.quantile(draws,.025)),ci95_high=float(np.quantile(draws,.975)),positive_sources=int((d>0).sum()),bootstrap_seed=a.seed,bootstrap_replicates=a.bootstrap))
  initial=by.get(('0','raw',split,arm),{})
  ids=sorted(set(left)&set(initial))
  if int(step)>0 and ids:
   d=np.array([left[k]-initial[k] for k in ids],dtype=float);draws=np.empty(a.bootstrap)
   for j in range(a.bootstrap):draws[j]=np.mean(d[rng.integers(0,len(d),len(d))])
   out.append(dict(step=int(step),weight_variant=variant,split=split,contrast=f'{arm}-initial',n_sources=len(ids),mean_difference=float(d.mean()),median_difference=float(np.median(d)),ci95_low=float(np.quantile(draws,.025)),ci95_high=float(np.quantile(draws,.975)),positive_sources=int((d>0).sum()),bootstrap_seed=a.seed,bootstrap_replicates=a.bootstrap))
 path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 print(f'wrote {len(out)} paired contrasts to {path}')
if __name__=='__main__':main()
