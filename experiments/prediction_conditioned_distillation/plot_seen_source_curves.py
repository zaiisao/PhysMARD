#!/usr/bin/env python3
"""Plot fixed-context target recovery by milestone for the source replay."""
import argparse,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--bootstrap',type=int,default=5000);ap.add_argument('--seed',type=int,default=2026121625);a=ap.parse_args()
 rows=list(csv.DictReader(open(a.input)));data=defaultdict(dict)
 for r in rows:data[(int(r['step']),r['weight_variant'],r['split'],r['arm'][0])][r['id']]=float(r['prediction_recovery'])
 rng=np.random.default_rng(a.seed);fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
 colors={'A':'#4c78a8','B':'#f58518','C':'#54a24b'};steps=(0,100,300,1000)
 for ri,variant in enumerate(('raw','ema')):
  for ci,split in enumerate(('train_split_calibration','heldout_val')):
   ax=axes[ri,ci]
   for arm in 'ABC':
    means=[];lo=[];hi=[]
    for step in steps:
     source_variant='raw' if step==0 else variant
     v=np.asarray(list(data[(step,source_variant,split,arm)].values()),dtype=float)
     if not len(v):means.append(np.nan);lo.append(np.nan);hi.append(np.nan);continue
     boot=np.array([v[rng.integers(0,len(v),len(v))].mean() for _ in range(a.bootstrap)])
     means.append(v.mean());lo.append(np.quantile(boot,.025));hi.append(np.quantile(boot,.975))
    ax.plot(steps,means,'o-',label=arm,color=colors[arm]);ax.fill_between(steps,lo,hi,color=colors[arm],alpha=.15)
   ax.axhline(0,color='black',linewidth=.8,linestyle='--');ax.set_title(f'{variant.upper()} · {"seen-source" if ci==0 else "held-out"}')
   ax.grid(alpha=.2);ax.set_xticks(steps)
   if ci==0:ax.set_ylabel('Prediction recovery (positive is toward target)')
   if ri==1:ax.set_xlabel('Additional updates')
   if ri==0 and ci==0:ax.legend(title='Arm',frameon=False)
 fig.suptitle('Fixed-context oracle-target recovery (95% motion-bootstrap intervals)',fontsize=12,y=.99)
 fig.tight_layout(rect=[0,0,1,.96]);p=Path(a.output);p.parent.mkdir(parents=True,exist_ok=True);fig.savefig(p,dpi=180,bbox_inches='tight');print(p)
if __name__=='__main__':main()
