#!/usr/bin/env python3
"""Compact tables, source-cluster bootstrap intervals, and figures for Stage 5."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'experiments'/'from_scratch'/'diagnostics'/'probabilistic_trajectory_likelihood'

def boot_mean(vals,groups,n=5000,seed=918):
 vals=np.asarray(vals,float); groups=np.asarray(groups); ug=np.unique(groups); rng=np.random.default_rng(seed); by={g:vals[groups==g] for g in ug}; bs=[]
 for _ in range(n):
  chosen=rng.choice(ug,len(ug),replace=True); bs.append(np.mean(np.concatenate([by[g] for g in chosen])))
 return [float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]

def main():
 gradients={a:json.load(open(OUT/f'actual_gradients_{a}.json'))['rows'] for a in 'BC'}; summary={};csv=['arm,context,t,n,median_traj_vlb_ratio,mean_traj_vlb_ratio,median_phys_vlb_ratio,mean_phys_vlb_ratio,mean_cos_traj_vlb,mean_cos_phys_vlb,negative_traj_fraction,negative_phys_fraction,trajectory_ratio_ci_low,trajectory_ratio_ci_high']
 for a,rows in gradients.items():
  summary[a]={}
  for ctx in ['partial','all_mask']:
   summary[a][ctx]={}
   for t in sorted(set(r['timestep'] for r in rows)):
    rr=[r for r in rows if r['context']==ctx and r['timestep']==t]; mids=[r['motion_id'] for r in rr]
    tr=np.array([r['gradient_norms']['trajectory_to_vlb_ratio'] for r in rr]);ph=np.array([r['gradient_norms']['physics_to_vlb_ratio'] for r in rr]);ct=np.array([r['gradient_cosines']['trajectory_vs_vlb']['cosine'] for r in rr]);cp=np.array([r['gradient_cosines']['physics_vs_vlb']['cosine'] for r in rr])
    row={'n':len(rr),'n_motion_clusters':len(set(mids)),'trajectory_ratio_median':float(np.median(tr)),'trajectory_ratio_mean':float(tr.mean()),'trajectory_ratio_p95':float(np.percentile(tr,95)),'trajectory_ratio_bootstrap95':boot_mean(tr,mids,seed=918+t),'physics_ratio_median':float(np.median(ph)),'physics_ratio_mean':float(ph.mean()),'physics_ratio_p95':float(np.percentile(ph,95)),'trajectory_cosine_mean':float(ct.mean()),'trajectory_cosine_sd':float(ct.std(ddof=1)),'trajectory_negative_fraction':float(np.mean(ct<0)),'physics_cosine_mean':float(cp.mean()),'physics_cosine_sd':float(cp.std(ddof=1)),'physics_negative_fraction':float(np.mean(cp<0)),'mean_parameter_group_norms':{k:float(np.mean([r['gradient_norms']['vlb_parameter'][k] for r in rr])) for k in ['all','transformer','diffusion_mlp','prediction_output','input_context_projection']}}
    summary[a][ctx][str(t)]=row
    csv.append(','.join(map(str,[a,ctx,t,len(rr),np.median(tr),tr.mean(),np.median(ph),ph.mean(),ct.mean(),cp.mean(),np.mean(ct<0),np.mean(cp<0),*row['trajectory_ratio_bootstrap95']])))
 (OUT/'actual_gradient_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');(OUT/'actual_gradient_summary.csv').write_text('\n'.join(csv)+'\n')
 # Time-dependent gradient ratios/cosines.
 fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True);colors={'B':'tab:blue','C':'tab:orange'}
 for ax,metric,title,log in [(axs[0,0],'trajectory_ratio_median','Trajectory / VLB parameter-gradient norm ratio',True),(axs[0,1],'physics_ratio_median','Physics / VLB parameter-gradient norm ratio',True),(axs[1,0],'trajectory_cosine_mean','Trajectory vs VLB cosine',False),(axs[1,1],'physics_cosine_mean','Physics vs VLB cosine',False)]:
  for a in 'BC':
   for ctx,ls in [('partial','--'),('all_mask','-')]:
    ts=sorted(map(int,summary[a][ctx]));v=[summary[a][ctx][str(t)][metric] for t in ts];ax.plot(ts,v,marker='o',linestyle=ls,color=colors[a],label=f'{a}/{ctx}')
  if log:ax.set_yscale('log')
  else:ax.axhline(0,color='black',linewidth=.8)
  ax.set_xlabel('diffusion timestep');ax.set_title(title);ax.grid(alpha=.25);ax.legend(fontsize=7,ncol=2)
 fig.savefig(OUT/'actual_gradient_timestep.png',dpi=180);plt.close(fig)
 # Correction deltas, pairing by evaluated motion cluster and source motion for originating examples.
 dat=json.load(open(OUT/'local_corrections.json'));rr=dat['rows']; corr={}
 for a in 'ABCD':
  corr[a]={}
  for scope,select,keycluster in [('source',lambda r:r['evaluated_motion']==r['source_motion'] and r['context']=='partial','source_motion'),('heldout_allmask',lambda r:r['evaluated_motion']!=r['source_motion'] and r['context']=='all_mask','evaluated_motion')]:
   q=[r for r in rr if r.get('condition')=='parameter_direction_step' and r['arm']==a and select(r)]
   metrics=['position_rmse_m','root_relative_rmse_m','acceleration_rmse_m_frame2','trajectory_nll','physics_nll'];res={'n_rows':len(q),'paired_motion_means':{}}
   for k in metrics:
    by={m:[] for m in sorted(set(x[keycluster] for x in q))}
    for x in q:by[x[keycluster]].append(x['paired_delta_vs_base'][k])
    mids=[m for m,v in by.items() if v];v=[float(np.mean(by[m])) for m in mids]
    res['paired_motion_means'][k]={'mean_delta':float(np.mean(v)),'median_delta':float(np.median(v)),'bootstrap95_source_cluster':boot_mean(v,mids,seed=122+ord(a)+len(scope)),'per_motion_delta':dict(zip(mids,v))}
   corr[a][scope]=res
  q=[r for r in rr if r.get('condition')=='direct_latent_direction_step' and r['arm']==a]
  corr[a]['direct_latent']={'n':len(q),'paired_by_source':{}}
  by={m:[] for m in sorted(set(x['source_motion'] for x in q))}
  for x in q:by[x['source_motion']].append(x)
  for m,vv in by.items():
   base=[x for x in rr if x.get('condition')=='origin' and x['source_motion']==m][0]['metrics'];x=vv[0]
   dd={k:(x['metrics'][k]-base[k] if isinstance(x['metrics'][k],(int,float)) and isinstance(base[k],(int,float)) else None) for k in base}
   for f in ['fixed_reference_sticking_speed_cm_s','recorded_reference_sticking_speed_cm_s']:
    dd[f]={q:(x['metrics'][f][q]-base[f][q] if x['metrics'][f][q] is not None and base[f][q] is not None else None) for q in x['metrics'][f]}
   corr[a]['direct_latent']['paired_by_source'][m]=dd
 (OUT/'correction_summary.json').write_text(json.dumps(corr,indent=2,allow_nan=False)+'\n')
 # Plot paired source and holdout changes. NLL lower is improvement.
 metrics=['position_rmse_m','acceleration_rmse_m_frame2','physics_nll'];fig,axs=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
 for ax,k in zip(axs,metrics):
  xx=np.arange(4);w=.34
  for j,scope in enumerate(['source','heldout_allmask']):
   vals=[corr[a][scope]['paired_motion_means'][k]['mean_delta'] for a in 'ABCD'];ax.bar(xx+(j-.5)*w,vals,w,label=scope)
  ax.set_xticks(xx);ax.set_xticklabels(list('ABCD'));ax.set_title(k);ax.axhline(0,color='black',linewidth=.7);ax.grid(axis='y',alpha=.25);ax.legend(fontsize=7)
 fig.savefig(OUT/'local_correction_paired_deltas.png',dpi=180);plt.close(fig)
 print('Wrote actual gradient and local correction summaries.')
if __name__=='__main__':main()
