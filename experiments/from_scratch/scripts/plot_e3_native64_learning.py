#!/usr/bin/env python3
"""Plot native 64-panel quality and physical metrics across E3 checkpoints."""
import argparse,json,re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

METRICS=[('quality.fid','FID'),('quality.r_precision_top1_top2_top3.0','R-precision top 1'),
 ('quality.clip_alignment','CLIP alignment'),('overall_motion_means.ep_fast_jitter_rms_cm','B6 episode high-frequency jitter (cm)'),
 ('overall_motion_means.ep_net_disp_cm','B6 episode net displacement (cm)'),
 ('overall_motion_means.contact_motion_speed_cm_s','B6 contact motion speed (cm/s)')]
COLORS={'A':'#333333','B':'#2878B5','C':'#D65F00'}

def get(d,path):
 for k in path.split('.'):d=d[int(k)] if k.isdigit() else d[k]
 return float(d)

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,action='append',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 data=[json.loads(x.read_text()) for x in a.input];by_seed={}
 for d in data:
  for seed,summ in d['summaries_by_seed'].items():by_seed[seed]=summ
 records={}
 for seed,summ in by_seed.items():
  for tag,v in summ.items():
   m=re.fullmatch(r'([ABC])_plus(\d+)_(ema_)?mardm',tag)
   arm='init' if tag.startswith('baseline_') else m.group(1) if m else None
   upd=0 if arm=='init' else int(m.group(2)) if m else None
   weight='raw' if arm=='init' or not m.group(3) else 'ema'
   if arm is None:continue
   vals={name:get(v,path) for path,name in METRICS}
   if arm=='init':
    for target in 'ABC':records.setdefault((target,0,weight),{}).setdefault(seed,{}).update(vals)
   else:records.setdefault((arm,upd,weight),{}).setdefault(seed,{}).update(vals)
 xs=sorted({k[1] for k in records});fig,axs=plt.subplots(2,3,figsize=(13,7.5),sharex=True)
 for ax,(metric,title) in zip(axs.flat,METRICS):
  groups=sorted({(arm,weight) for arm,upd,weight in records})
  for arm,weight in groups:
   updates=sorted(u for a,u,w in records if a==arm and w==weight);means=[];errs=[]
   for upd in updates:
    vals=[r[metric] for r in records[(arm,upd,weight)].values() if metric in r]
    means.append(float(np.mean(vals)) if vals else np.nan)
    errs.append(float(np.std(vals,ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else 0.)
   color='#777777' if arm=='init' else COLORS[arm];marker='x' if arm=='init' else 'o'
   ax.errorbar(updates,means,yerr=errs,color=color,marker=marker,
     linestyle='none' if arm=='init' else ('-' if weight=='raw' else '--'),capsize=3,label=f'{arm} {weight}')
  ax.set_title(title);ax.grid(alpha=.25);ax.set_xticks(xs);ax.set_xlabel('Additional updates')
 ax.legend(fontsize=7,ncol=2,bbox_to_anchor=(1.02,1.0),loc='upper left')
 fig.suptitle('Native MAR18/DDPM50/CFG1 — 64-motion screening panel; FID is descriptive',y=1.01)
 fig.tight_layout();a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=180,bbox_inches='tight');plt.close(fig)
 print(a.out)
if __name__=='__main__':main()
