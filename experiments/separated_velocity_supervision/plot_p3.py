#!/usr/bin/env python3
"""Plot paired P3 generation deltas against native-only reversible update."""
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent
P=ROOT/'results/p3/paired_summary.json';O=ROOT/'results/p3'
METRICS=[('b6_sticking_speed_m_s','B6 inferred sticking speed (m/s)'),
('near_ground_foot_speed_m_s','Near-ground foot speed (m/s)'),
('foot_high_frequency_acceleration_rms_m_s2','Foot high-frequency acceleration (m/s²)'),
('root_travel_m','Root travel (m)'),('clip_alignment','MotionCLIP alignment')]
ARMS=['B_world_foot_actual_combined_adamw','E_root_plus_relative_foot_actual_combined_adamw','F_hybrid_foot_actual_combined_adamw']
LABELS={ARMS[0]:'B world',ARMS[1]:'E separated',ARMS[2]:'F hybrid'}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=P);ap.add_argument('--out',type=Path,default=O/'generation_paired_deltas.png');a=ap.parse_args();d=json.load(open(a.input));items=d['comparisons']
 conds=[(1,1.),(1,4.5),(18,1.),(18,4.5)]
 fig,axs=plt.subplots(len(METRICS),len(conds),figsize=(13,12),constrained_layout=True)
 for r,(metric,title) in enumerate(METRICS):
  for c,(mar,cfg) in enumerate(conds):
   ax=axs[r,c]
   for ai,arm in enumerate(ARMS):
    x=next(z for z in items if z['candidate']==arm and z['mar']==mar and z['cfg']==cfg and z['metric']==metric)
    s=x['paired_cluster_bootstrap'];m=s['mean'];lo,hi=s['ci95'];ax.errorbar(ai,m,yerr=[[m-lo],[hi-m]],fmt='o',capsize=2,color=['#3973ac','#e08b32','#4b8b54'][ai])
   ax.axhline(0,color='black',lw=.8);ax.grid(axis='y',alpha=.2)
   if r==0:ax.set_title(f'MAR {mar}, CFG {cfg:g}')
   if c==0:ax.set_ylabel(title+'\nΔ vs native-only')
   ax.set_xticks(range(3),['B','E','F'] if r==len(METRICS)-1 else [])
 fig.suptitle('P3 one-step generation screen: paired source-cluster deltas, 95% bootstrap intervals')
 a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=180);print(a.out)
if __name__=='__main__':main()
