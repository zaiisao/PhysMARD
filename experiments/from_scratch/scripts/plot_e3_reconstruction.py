#!/usr/bin/env python3
"""Plot held-out E3 reconstruction curves across saved training milestones."""
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt

METRICS=[('position_rmse_m','Position RMSE (m)'),
 ('velocity_rmse_m_per_frame','Velocity RMSE (m/frame)'),
 ('root_relative_acceleration_rmse_m_per_frame2','Root-relative acceleration RMSE (m/frame²)')]
CONTEXTS=[('partial_t0','Partial mask, t=0'),('all_mask_t0','All mask, t=0'),('all_mask_t24','All mask, t=24')]
COLORS={'A':'#333333','B':'#2878B5','C':'#D65F00'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=json.loads(a.input.read_text());s=d.get('summary');steps=[0,1000,3000,10000]
 fig,axs=plt.subplots(3,3,figsize=(13,10),sharex=True)
 for i,(metric,title) in enumerate(METRICS):
  for j,(ctx,ctitle) in enumerate(CONTEXTS):
   ax=axs[i,j]
   for arm in 'ABC':
    for weight,ls,labelw in [('raw','-','raw'),('ema','--','EMA')]:
     ys=[]
     for u in steps:
       tag='initializer_'+weight if u==0 else f'{arm}_u{u}_{weight}'
       if s is not None:
        val=s[tag][ctx][metric]['mean'] if tag in s and ctx in s[tag] and metric in s[tag][ctx] else float('nan')
       else:
        rows=d.get('per_motion',{}).get(tag,[])
        context,timestep={'partial_t0':('partial',0),'all_mask_t0':('all_mask',0),'all_mask_t24':('all_mask',24)}[ctx]
        vals=[r[metric] for r in rows if r['context']==context and r['timestep']==timestep and r.get(metric) is not None]
        val=float(sum(vals)/len(vals)) if vals else float('nan')
       ys.append(val)
     ax.plot(steps,ys,marker='o',color=COLORS[arm],linestyle=ls,label=f'{arm} {labelw}')
   ax.set_title(f'{title}\n{ctitle}');ax.grid(alpha=.25)
   if i==2:ax.set_xlabel('Additional updates')
   if j==0:ax.set_ylabel(title)
   if i==0 and j==2:ax.legend(fontsize=7,ncol=2)
 fig.suptitle('Held-out reconstruction — fixed motions, masks, timesteps and noise',y=1.01)
 fig.tight_layout();a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=180,bbox_inches='tight');plt.close(fig)
 print(a.out)
if __name__=='__main__':main()
