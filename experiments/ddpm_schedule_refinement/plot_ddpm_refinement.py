#!/usr/bin/env python3
import csv
from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):return list(csv.DictReader(open(p,newline='')))
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);a=p.parse_args();r=a.results
 s=read(r/'condition_summary.csv');arms=['MARDM_EPS','J0','J2','J3'];colors={'MARDM_EPS':'black','J0':'#1f77b4','J2':'#ff7f0e','J3':'#2ca02c'}
 jobs=[('fixed_stick_support_speed_mps','Fixed support speed (m/s)','sliding_by_steps.png'),('root_foot_cancellation_ratio','Root–foot cancellation ratio','cancellation_by_steps.png')]
 for metric,label,file in jobs:
  fig,ax=plt.subplots(figsize=(7.2,4.6))
  for arm in arms:
   vals=sorted([x for x in s if x['arm']==arm and x['metric']==metric and x['mode']=='fractional'],key=lambda x:int(x['steps']))
   ax.errorbar([int(x['steps']) for x in vals],[float(x['mean']) for x in vals],yerr=[[float(x['mean'])-float(x['ci95_low']) for x in vals],[float(x['ci95_high'])-float(x['mean']) for x in vals]],marker='o',capsize=3,label=arm,color=colors[arm])
   near=next((x for x in s if x['arm']==arm and int(x['steps'])==250 and x['metric']==metric and x['mode']=='nearest'),None)
   if near:ax.scatter([250],[float(near['mean'])],marker='x',s=55,color=colors[arm])
  ax.set_xscale('log');ax.set_xticks([50,100,250,500,1000]);ax.set_xticklabels(['50','100','250','500','1000']);ax.set_xlabel('Reverse transitions');ax.set_ylabel(label);ax.grid(alpha=.25);ax.legend(frameon=False,ncol=2);fig.tight_layout();fig.savefig(r/file,dpi=170);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(10,4.2))
 for ax,metric,label in [(axs[0],'root_travel_m','Root travel (m)'),(axs[1],'swing_support_speed_mps','Swing support speed (m/s)')]:
  for arm in arms:
   vals=sorted([x for x in s if x['arm']==arm and x['metric']==metric and x['mode']=='fractional'],key=lambda x:int(x['steps']))
   ax.errorbar([int(x['steps']) for x in vals],[float(x['mean']) for x in vals],yerr=[[float(x['mean'])-float(x['ci95_low']) for x in vals],[float(x['ci95_high'])-float(x['mean']) for x in vals]],marker='o',capsize=3,label=arm,color=colors[arm])
  ax.set_xscale('log');ax.set_xticks([50,100,250,500,1000]);ax.set_xticklabels(['50','100','250','500','1000']);ax.set_xlabel('Reverse transitions');ax.set_ylabel(label);ax.grid(alpha=.25)
 axs[0].legend(frameon=False,ncol=2);fig.tight_layout();fig.savefig(r/'movement_preservation_by_steps.png',dpi=170);plt.close(fig)
if __name__=='__main__':main()
