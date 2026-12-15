#!/usr/bin/env python3
"""Create paired source-cluster summaries from saved recovery CSVs."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 rows=[]
 for arm in 'ABC':
  f=root/f'arm_{arm}'/'recovery_per_motion.csv'
  if not f.exists():continue
  with f.open() as q:rows.extend(list(csv.DictReader(q)))
 rows=[r for r in rows if r.get('step') in {'100','300','1000'}]
 if not rows:raise RuntimeError('no milestone rows found')
 fields=list(rows[0]);
 with (out/'per_motion.csv').open('w',newline='') as q:
  w=csv.DictWriter(q,fieldnames=fields);w.writeheader();w.writerows(rows)
 summary=[]
 for arm in 'ABC':
  for step in (100,300,1000):
   for variant in ('raw_val','ema_val','raw_train_source','ema_train_source'):
    rr=[r for r in rows if r['arm']==f'{arm}_{variant}' and int(r['step'])==step]
    vals=np.asarray([float(r['prediction_recovery']) for r in rr if np.isfinite(float(r['prediction_recovery']))])
    if len(vals):summary.append(dict(arm=arm,step=step,variant=variant,n=len(vals),mean=float(vals.mean()),median=float(np.median(vals)),positive=int((vals>0).sum()),feasible=int(sum(int(r['feasible']) for r in rr))))
 with (out/'summary.csv').open('w',newline='') as q:
  w=csv.DictWriter(q,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 contrasts=[];rng=np.random.default_rng(20261216)
 for step in (100,300,1000):
  for label,xarm,yarm in [('B-A','B','A'),('C-A','C','A'),('C-B','C','B')]:
   x={r['id']:float(r['prediction_recovery']) for r in rows if int(r['step'])==step and r['arm']==f'{xarm}_raw_val'}
   y={r['id']:float(r['prediction_recovery']) for r in rows if int(r['step'])==step and r['arm']==f'{yarm}_raw_val'}
   ids=sorted(x.keys()&y.keys());v=np.asarray([x[i]-y[i] for i in ids])
   if not len(v):continue
   boot=v[rng.integers(len(v),size=(4000,len(v)))].mean(1)
   contrasts.append(dict(step=step,contrast=label,n_sources=len(v),mean=float(v.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
 with (out/'paired_contrasts.csv').open('w',newline='') as q:
  if contrasts:
   w=csv.DictWriter(q,fieldnames=list(contrasts[0]));w.writeheader();w.writerows(contrasts)
 report=dict(available_arms=sorted(set(r['arm'][0] for r in rows)),rows=len(rows),summary=summary,paired_contrasts=contrasts,
  caveat='Small fixed validation panel. Recovery is measured against the one initial-teacher correction target per motion and does not establish physical improvement or native generation transfer.')
 (out/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
