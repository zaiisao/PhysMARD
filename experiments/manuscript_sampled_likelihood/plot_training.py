#!/usr/bin/env python3
"""Plot native/physical losses and gradient budget from saved training JSONL."""
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt

def load(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def main():
 p=argparse.ArgumentParser();p.add_argument('--B',required=True);p.add_argument('--C',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 fig,ax=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
 colors={'B':'#2764ae','C':'#ca4b32'}
 for arm,path in [('B',a.B),('C',a.C)]:
  r=load(path);x=[z['update'] for z in r];c=colors[arm]
  ax[0,0].plot(x,[z['native_loss'] for z in r],color=c,alpha=.65,label=arm)
  ax[0,1].plot(x,[z['physics_likelihood'] for z in r],color=c,alpha=.65,label=arm)
  ax[1,0].plot(x,[z['weighted_physics_native_grad_ratio'] for z in r],color=c,alpha=.7,label=arm)
  ax[1,1].plot(x,[z['alpha'] for z in r],color=c,alpha=.65,label=arm)
 for aa,title,ylabel in [(ax[0,0],'Native MARDM loss','Loss'),(ax[0,1],'Original Eq. 51 auxiliary value','Likelihood value'),(ax[1,0],'Weighted physics/native gradient ratio','Ratio'),(ax[1,1],'Per-update auxiliary multiplier','alpha')]:
  aa.set_title(title);aa.set_xlabel('Additional update');aa.set_ylabel(ylabel);aa.grid(alpha=.2);aa.legend()
 ax[1,0].axhline(.1,color='black',linestyle='--',linewidth=1,label='10% cap');ax[1,0].set_ylim(bottom=0)
 Path(a.output).parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=160);plt.close(fig)
if __name__=='__main__':main()
