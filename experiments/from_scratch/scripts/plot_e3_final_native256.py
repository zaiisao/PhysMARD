#!/usr/bin/env python3
"""Plot final paired E3 256-panel physical and semantic summaries."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

MODELS=['shared_initializer_101000','original_pretrained','A_plus10000','B_plus10000','C_plus10000']
LABELS=['Initializer','Original pretrained','A: VLB','B: velocity','C: acceleration']
COLORS=['#4c78a8','#9467bd','#555555','#2ca02c','#d62728']

def mean(rows,key):
 v=[r[key] for r in rows if isinstance(r.get(key),(int,float)) and np.isfinite(r[key])]
 return float(np.mean(v)) if v else np.nan

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
 d=json.loads(a.input.read_text());per=d['per_motion'];
 fig,axs=plt.subplots(2,3,figsize=(15,8))
 metrics=[('ep_fast_jitter_rms_cm','B6 episode fast jitter (cm)',False),('ep_slow_speed_cm_s','B6 slow episode speed (cm/s)',False),('ep_net_disp_cm','B6 episode net displacement (cm)',False),
  ('root_foot_cancellation_efficiency','Root-foot cancellation efficiency',True),('near_5mm_episode_displacement_cm','Geometric ≤5 mm episode displacement (cm)',False),('penetration_fraction','Geometric ground penetration fraction',False)]
 x=np.arange(len(MODELS));width=.36
 for ax,(metric,title,greater) in zip(axs.ravel(),metrics):
  for j,weight in enumerate(['mardm','ema_mardm']):
   vals=[]
   for stem in MODELS:
    tag=f'{stem}_{weight}';vals.append(mean(per.get(tag,[]),metric))
   ax.bar(x+(j-.5)*width,vals,width,label='raw' if weight=='mardm' else 'EMA',color=('#9ecae1' if j==0 else '#2171b5') if j==0 else ('#fcae91' if j==0 else '#cb181d'))
  ax.set_title(title);ax.set_xticks(x);ax.set_xticklabels(LABELS,rotation=25,ha='right');ax.grid(axis='y',alpha=.2)
  if ax is axs[0,0]:ax.legend()
 fig.suptitle('Final native 256-motion panel — physical metrics (lower is better except cancellation)',y=.995)
 fig.tight_layout(rect=[0,0,1,.95]);a.out_dir.mkdir(parents=True,exist_ok=True);fig.savefig(a.out_dir/'native256_physical_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)

 q=d['quality_by_tag_and_seed'];fig,axs=plt.subplots(2,5,figsize=(20,8))
 qmetrics=[('fid','FID',False),('r_precision_top1_top2_top3','R-precision top-1',True),('matching_distance','Matching distance',False),('clip_alignment','CLIP alignment',True),('diversity','Diversity',True)]
 for row,weight in enumerate(['mardm','ema_mardm']):
  for col,(key,title,greater) in enumerate(qmetrics):
   ax=axs[row,col];names=MODELS+['frozen_AE_reconstruction','recorded'];labels=LABELS+['Frozen AE','Recorded']
   for i,(stem,label,color) in enumerate(zip(names,labels,COLORS+['#888888','black'])):
    tag=f'{stem}_{weight}' if stem in MODELS else stem;vals=[]
    for item in q.get(tag,[]):
     v=item.get(key)
     if isinstance(v,list):v=v[0]
     if isinstance(v,(int,float)):vals.append(float(v))
    if not vals:continue
    jitter=np.linspace(-.06,.06,len(vals)) if len(vals)>1 else np.array([0.])
    ax.scatter(np.full(len(vals),i)+jitter,vals,color=color,s=24,alpha=.8)
    ax.plot([i-.16,i+.16],[np.mean(vals)]*2,color=color,lw=2)
   ax.set_title(f'{title} — {weight}');ax.set_xticks(range(len(names)));ax.set_xticklabels(labels,rotation=65,ha='right');ax.grid(axis='y',alpha=.2)
 fig.suptitle('Native semantic quality and motion diversity — points are matched-seed panel estimates',y=.995)
 fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(a.out_dir/'native256_semantic_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
 print(json.dumps({'out_dir':str(a.out_dir)}))
if __name__=='__main__':main()
