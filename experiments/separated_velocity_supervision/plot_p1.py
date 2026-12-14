#!/usr/bin/env python3
"""Plot P1 held-out decoder correction curves with source-cluster bootstrap CIs."""
import argparse,csv,json,gzip
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
CSV=ROOT/'results/p1/per_motion_corrections.csv.gz'
OUT=ROOT/'results/p1'
METRICS=[('root_horizontal_velocity_rmse_m_s','Root velocity RMSE (m/s)'),
         ('root_relative_foot_velocity_rmse_m_s','Relative foot velocity RMSE (m/s)'),
         ('world_foot_velocity_rmse_m_s','World foot velocity RMSE (m/s)'),
         ('whole_joint_position_rmse_m','Whole-joint position RMSE (m)')]
OBJECTIVES=['B_world_foot','E_root_plus_relative_foot','F_hybrid_foot']
LABELS={'B_world_foot':'World-foot (B)','E_root_plus_relative_foot':'Separated (E)','F_hybrid_foot':'Hybrid (F)','A_uncorrected':'No correction (A)'}
BUDGETS=[.005,.01,.025,.05,.1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--seed',type=int,default=84017);a=ap.parse_args()
 rows=list(csv.DictReader(gzip.open(CSV,'rt')))
 held=[r for r in rows if r['split']=='heldout' and int(r['timestep']) in (0,4,9,24,40)]
 base={}
 for r in held:
  if r['objective']=='A_uncorrected':
   k=(r['source_cluster'],r['mask_mode'],r['timestep'],r['replication_index'])
   base[k]=r
 rng=np.random.default_rng(a.seed);cluster_ids=sorted({r['source_cluster'] for r in held})
 fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
 summary=[]
 for ax,(metric,label) in zip(axs.ravel(),METRICS):
  source_base={c:[] for c in cluster_ids}
  for (c,mode,t,rep),r in base.items():source_base[c].append(float(r[metric]))
  basevals=np.array([np.mean(source_base[c]) for c in cluster_ids])
  bsidx=rng.integers(0,len(cluster_ids),size=(a.bootstrap,len(cluster_ids)))
  baseboot=basevals[bsidx].mean(1)
  ax.axhline(basevals.mean(),color='black',linestyle='--',linewidth=1.5,label=LABELS['A_uncorrected'])
  ax.fill_between([.004,.12],np.quantile(baseboot,.025),np.quantile(baseboot,.975),color='black',alpha=.08)
  for obj in OBJECTIVES:
   series=[]
   for budget in BUDGETS:
    objrows=[r for r in held if r['objective']==obj and abs(float(r['budget_fraction'])-budget)<1e-9]
    per={c:[] for c in cluster_ids}
    for r in objrows:per[r['source_cluster']].append(float(r[metric]))
    vals=np.array([np.mean(per[c]) for c in cluster_ids]); boots=vals[bsidx].mean(1)
    lo,hi=np.quantile(boots,[.025,.975]);mean=vals.mean();series.append((budget,mean,lo,hi))
    summary.append({'split':'heldout','metric':metric,'objective':obj,'budget_fraction':budget,'mean':float(mean),'ci95':[float(lo),float(hi)],'clusters':len(cluster_ids)})
   x=np.array([q[0] for q in series]);y=np.array([q[1] for q in series]);lo=np.array([q[2] for q in series]);hi=np.array([q[3] for q in series])
   ax.plot(x,y,marker='o',label=LABELS[obj]);ax.fill_between(x,lo,hi,alpha=.14)
  ax.set_xscale('log');ax.set_xlabel('Latent correction budget / original latent error norm');ax.set_ylabel(label);ax.grid(alpha=.25)
 axs[0,0].legend(fontsize=8)
 fig.suptitle('P1 nonlinear decoder response — held-out source clusters (95% bootstrap CI)')
 fig.savefig(OUT/'decoder_correction_curves.png',dpi=180)
 (OUT/'decoder_curve_summary.json').write_text(json.dumps({'bootstrap_replicates':a.bootstrap,'seed':a.seed,'rows':summary},indent=2)+'\n')
 print('wrote',OUT/'decoder_correction_curves.png')
if __name__=='__main__':main()
