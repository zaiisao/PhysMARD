#!/usr/bin/env python3
"""Paired held-out fixed-draw denoising contrasts clustered by source motion."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def read(path):
 with open(path,newline='') as f:r=list(csv.DictReader(f))
 for x in r:
  for k in ('panel_index','checkpoint_step','length'):x[k]=int(x[k])
  x['mse']=float(x['mse'])
 return r

def ci(x,seed=20261215,n=5000):
 x=np.asarray(x,float);g=np.random.default_rng(seed);b=x[g.integers(0,len(x),(n,len(x)))].mean(1) if len(x)>1 else np.repeat(x[0],n)
 return {'mean':float(x.mean()),'ci95':[float(np.quantile(b,.025)),float(np.quantile(b,.975))],'positive_fraction':float((x>0).mean()),'n_clusters':len(x)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--inputs',nargs='+',required=True);p.add_argument('--output',required=True);p.add_argument('--panel',default='private/experiments/recovery_closeout_20261203/dev_panel_256.json');a=p.parse_args()
 panel=json.loads(Path(a.panel).read_text())['items'];rr=sum((read(x) for x in a.inputs),[]);cl={int(x['panel_index']):str(panel[int(x['panel_index'])].get('motion_key',x['motion_id'])) for x in rr}
 c={(x['arm'],x['variant'],x['panel_index'],x['context'],x['plan']):x['mse'] for x in rr};arms=sorted(set((x['arm'],x['variant']) for x in rr));out={'records':len(rr),'n_motion_ids':len(set(x['panel_index'] for x in rr)),'cluster_key':'motion_key','correct_vs_controls':[],'paired_arm_differences':[]}
 contexts=sorted(set(x['context'] for x in rr));motions=sorted(set(x['panel_index'] for x in rr))
 for arm,var in arms:
  for ctx in contexts:
   for control in ('shifted','contact_disabled'):
    ds=[]
    for i in motions:
     a0=c.get((arm,var,i,ctx,control));a1=c.get((arm,var,i,ctx,'correct'))
     if a0 is not None and a1 is not None:ds.append((cl[i],a0-a1))
    by={}
    for k,v in ds:by.setdefault(k,[]).append(v)
    if by:out['correct_vs_controls'].append({'arm':arm,'variant':var,'context':ctx,'contrast':f'{control}_minus_correct_mse',**ci([np.mean(v) for v in by.values()])})
 for a1,b1 in [('B','A'),('C','A'),('C','B')]:
  for var in sorted(set(v for x,v in arms if x==a1)&set(v for x,v in arms if x==b1)):
   for ctx in contexts:
    ds=[]
    for i in motions:
     x=c.get((a1,var,i,ctx,'correct'));y=c.get((b1,var,i,ctx,'correct'))
     if x is not None and y is not None:ds.append((cl[i],x-y))
    by={}
    for k,v in ds:by.setdefault(k,[]).append(v)
    if by:out['paired_arm_differences'].append({'contrast':f'{a1}_minus_{b1}_correct_mse','variant':var,'context':ctx,**ci([np.mean(v) for v in by.values()])})
 Path(a.output).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'records':out['records'],'n_motion_ids':out['n_motion_ids']},indent=2))
if __name__=='__main__':main()
