#!/usr/bin/env python3
"""Plot source bootstrap CFG and stage contrasts from the saved tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg');matplotlib.rcParams['svg.hashsalt']='physmard'
import matplotlib.pyplot as plt
import numpy as np
from summarize import ROOT
R=ROOT/'results'
def load(p):return list(csv.DictReader(p.open()))
def main():
    cfg=load(R/'cfg/summary.csv');contr=load(R/'attribution_contrasts.csv')
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,metric,title in zip(axs.flat[:3],['fixed_stick_support_speed_mps','root_travel_m','clip_alignment'],['Sticking support speed (m/s)','Root travel (m)','Text alignment']):
      for arm in ('J0','J1','J2','J3'):
        rr=sorted([r for r in cfg if r['arm']==arm and r['metric']==metric],key=lambda r:float(r['cfg']))
        x=np.array([float(r['cfg']) for r in rr]);y=np.array([float(r['mean']) for r in rr])
        ax.plot(x,y,marker='o',label=arm)
        ax.fill_between(x,[float(r['ci_low']) for r in rr],[float(r['ci_high']) for r in rr],alpha=.08)
      ax.set_xlabel('Text CFG');ax.set_ylabel(title);ax.grid(alpha=.25)
    ax=axs.flat[3];stages=['S0 physical estimator t25','S1 direct t25','S2 all mask reverse q','S3 half oracle reverse Gaussian','S4 fixed P3 MAR18','S5 text prior MAR18']
    for arm in ('J1','J3'):
      rr=[next(r for r in contr if r['arm']==arm and r['stage']==s and r['metric']=='fixed_stick_support_speed_mps') for s in stages]
      y=np.array([float(r['mean_delta']) for r in rr]);lo=np.array([float(r['ci_low']) for r in rr]);hi=np.array([float(r['ci_high']) for r in rr])
      ax.errorbar(np.arange(len(y)),y,yerr=[y-lo,hi-y],marker='o',label=arm,capsize=2)
    ax.axhline(0,color='black',linewidth=.7);ax.set_xticks(range(6),['S0','S1','S2','S3','S4','S5']);ax.set_ylabel('Speed difference (m/s)');ax.grid(alpha=.25)
    axs.flat[0].legend();ax.legend();fig.tight_layout();fig.savefig(R/'attribution.svg',metadata={'Date':None});plt.close(fig)
    path=R/'attribution.svg';path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
if __name__=='__main__':main()
