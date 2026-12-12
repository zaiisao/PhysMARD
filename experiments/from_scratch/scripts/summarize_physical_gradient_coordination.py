#!/usr/bin/env python3
"""Summarize paired timestep/mask/checkpoint gradient rows."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'experiments'/'from_scratch'/'diagnostics'/'physical_gradient_coordination'
GROUPS=['all','transformer','diffusion_mlp','prediction_output','input_context_projection']

def val(row,weight,key,group='all'):
 return row[weight][key][group]

def first_order(nd,np_,cos):
 dot=float(cos)*float(nd)*float(np_); denom=max(float(nd),1e-30); denp=max(float(np_),1e-30)
 nsum=float(np.sqrt(max(nd*nd+np_*np_+2*dot,0.)))
 return {'unit_data_step_delta_data':-float(nd),'unit_data_step_delta_physics':-dot/denom,'unit_physics_step_delta_data':-dot/denp,'unit_physics_step_delta_physics':-float(np_),'unit_combined_step_delta_data':-(nd*nd+dot)/max(nsum,1e-30),'unit_combined_step_delta_physics':-(np_*np_+dot)/max(nsum,1e-30),'combined_direction_norm':nsum}

def bootstrap_cluster(values,clusters,n=3000,seed=214):
 groups=sorted(set(clusters)); by={g:[v for v,c in zip(values,clusters) if c==g] for g in groups}; rng=np.random.default_rng(seed); boot=[]
 for _ in range(n):
  sel=rng.choice(groups,len(groups),replace=True); boot.append(np.mean([v for g in sel for v in by[g]]))
 return np.percentile(boot,[2.5,97.5]).tolist()

def main():
 rows=[]
 for arm in ['B','C']:
  d=json.load(open(OUT/f'gradient_rows_{arm}.json')); rows.extend(d['rows'])
 summary={}
 for arm in ['B','C']:
  summary[arm]={}
  for ctx in ['partial_hybrid','all_mask_full_prediction']:
   summary[arm][ctx]={}
   for t in sorted(set(r['timestep'] for r in rows)):
    rr=[r for r in rows if r['arm']==arm and r['context']==ctx and r['timestep']==t]
    if not rr:continue
    x={'n_motion_noise_observations':len(rr),'n_motions':len(set(r['motion_id'] for r in rr)),'noise_draws_per_motion':len(set(r['noise_seed'] for r in rr))}
    for g in GROUPS:
     nd=np.asarray([val(r,'raw_gradient_norms','data',g) for r in rr]); np_=np.asarray([val(r,'raw_gradient_norms','physical',g) for r in rr]); cos=np.asarray([r['raw_alignment'][g]['cosine'] for r in rr]); ratios=np.divide(np_,nd,out=np.zeros_like(np_),where=nd>0)
     x[g]={'data_grad_norm_mean':float(nd.mean()),'physics_grad_norm_mean':float(np_.mean()),'physics_to_data_norm_ratio_mean':float(ratios.mean()),'cosine_mean':float(cos.mean()),'cosine_sd':float(cos.std(ddof=1)) if len(cos)>1 else 0.,'negative_alignment_fraction':float(np.mean(cos<0)),'negative_alignment_magnitude_mean':float(np.mean(np.abs(cos[cos<0]))) if np.any(cos<0) else 0.,'cosine_ci95_source_cluster':bootstrap_cluster(cos.tolist(),[r['motion_id'] for r in rr],seed=214+t)}
     if g=='all':
      x['first_order_per_unit_direction']=first_order(float(nd.mean()),float(np_.mean()),float(cos.mean()))
      ndmc=np.asarray([val(r,'training_mc_weighted_gradient_norms','data','all') for r in rr]);
      if t==0:
       npm=np.asarray([val(r,'training_mc_weighted_gradient_norms','current_endpoint_physical','all') for r in rr]); ctrain=np.asarray([r['current_training_weighted_alignment']['all']['cosine'] for r in rr]); x['current_training_weighted']={'data_norm_mean':float(ndmc.mean()),'physical_norm_mean':float(npm.mean()),'physical_to_data_ratio_mean':float(np.mean(npm/np.maximum(ndmc,1e-30))),'cosine_mean':float(ctrain.mean()),'negative_alignment_fraction':float(np.mean(ctrain<0))}
      cand=np.asarray([r['candidate_uniform_time_mean_physical_norms']['all'] for r in rr]); candcos=np.asarray([r['candidate_mean_alignment_vs_mc_vlb']['all']['cosine'] for r in rr]); cratio=cand/np.maximum(ndmc,1e-30); x['candidate_uniform_time_mean']={'physical_norm_mean':float(cand.mean()),'physical_to_mc_vlb_ratio_mean':float(cratio.mean()),'cosine_vs_mc_vlb_mean':float(candcos.mean()),'negative_alignment_fraction':float(np.mean(candcos<0)),'first_order_per_unit_direction':first_order(float(ndmc.mean()),float(cand.mean()),float(candcos.mean()))}
      csum=np.asarray([r['candidate_uniform_time_sum_physical_norms']['all'] for r in rr]); csumratio=csum/np.maximum(ndmc,1e-30); x['candidate_uniform_time_sum']={'physical_norm_mean':float(csum.mean()),'physical_to_mc_vlb_ratio_mean':float(csumratio.mean())}
    summary[arm][ctx][str(t)]=x
 # category and motion variability at informative points
 strata={}
 for arm in ['B','C']:
  for ctx in ['partial_hybrid','all_mask_full_prediction']:
   for t in [0,10,24,40,49]:
    rr=[r for r in rows if r['arm']==arm and r['context']==ctx and r['timestep']==t]
    strata[f'{arm}/{ctx}/t{t}']={}
    for cat in sorted(set(r['category'] for r in rr)):
     cr=[r for r in rr if r['category']==cat]; strata[f'{arm}/{ctx}/t{t}'][cat]={'n':len(cr),'mean_cosine':float(np.mean([r['raw_alignment']['all']['cosine'] for r in cr])),'negative_fraction':float(np.mean([r['raw_alignment']['all']['cosine']<0 for r in cr])),'mean_norm_ratio':float(np.mean([r['raw_gradient_norms']['physical']['all']/max(r['raw_gradient_norms']['data']['all'],1e-30) for r in cr]))}
 out={'metadata':{'timestep_grid':[0,1,2,5,10,15,20,24,30,40,45,49],'arms':['B','C'],'contexts':['partial_hybrid','all_mask_full_prediction'],'bootstrap_unit':'motion_id/source cluster; noise replicates remain nested within motion','gradient_reduction':'sequence-summed token VLB and sequence-summed fixed-B6 episode velocity NLL; common 1/norm_scale trainer factor cancels cosine/norm ratios','negative_cosine_caution':'Negative alignment is not itself evidence that physics is harmful; use first-order changes and generated-motion outcomes.'},'per_arm_context_timestep':summary,'category_strata':strata}
 (OUT/'gradient_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 # tabular compact view
 lines=['arm,context,t,all_data_grad_norm,all_physics_grad_norm,raw_ratio,raw_cosine,negative_fraction,train_weighted_ratio,train_weighted_cosine,candidate_mean_phys_to_mc_vlb_ratio,candidate_mean_cosine']
 for arm in ['B','C']:
  for ctx in summary[arm]:
   for t,x in summary[arm][ctx].items():
    a=x['all'];tw=x.get('current_training_weighted',{});cm=x.get('candidate_uniform_time_mean',{});lines.append(','.join(map(str,[arm,ctx,t,a['data_grad_norm_mean'],a['physics_grad_norm_mean'],a['physics_to_data_norm_ratio_mean'],a['cosine_mean'],a['negative_alignment_fraction'],tw.get('physical_to_data_ratio_mean',''),tw.get('cosine_mean',''),cm.get('physical_to_mc_vlb_ratio_mean',''),cm.get('cosine_vs_mc_vlb_mean','')])))
 (OUT/'gradient_summary.csv').write_text('\n'.join(lines)+'\n')
 fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True); colors={'B':'tab:blue','C':'tab:orange'}
 for ax,key,title,ylabel in [(axs[0,0],'cosine_mean','Gradient direction','cosine(g_data,g_phys)'),(axs[0,1],'physics_to_data_norm_ratio_mean','Physical/data gradient ratio','||g_phys|| / ||g_data||'),(axs[1,0],'negative_alignment_fraction','Negative alignment frequency','fraction cosine < 0'),(axs[1,1],'candidate_uniform_time_mean','Uniform-time candidate ratio','||E_t g_phys|| / ||g_VLB,MC||')]:
  for arm in ['B','C']:
   for ctx,ls in [('partial_hybrid','--'),('all_mask_full_prediction','-')]:
    tt=sorted(map(int,summary[arm][ctx])); vals=[]
    for t in tt:
     timestep_row=summary[arm][ctx][str(t)]; row=timestep_row['all']
     vals.append(row[key] if key in row else timestep_row.get('candidate_uniform_time_mean',{}).get('physical_to_mc_vlb_ratio_mean',np.nan))
    ax.plot(tt,vals,marker='o',linestyle=ls,color=colors[arm],label=f'Arm {arm}, {"partial" if ls=="--" else "all-mask"}')
  ax.set_title(title);ax.set_xlabel('DDPM timestep');ax.set_ylabel(ylabel);ax.grid(alpha=.25);ax.legend(fontsize=8)
 fig.savefig(OUT/'gradient_timestep_summary.png',dpi=180);plt.close(fig)
 # Per-parameter-group cosine plots
 fig,axs=plt.subplots(len(GROUPS),1,figsize=(10,12),sharex=True,constrained_layout=True)
 for ax,g in zip(axs,GROUPS):
  for arm,ctx,ls in [('B','partial_hybrid','--'),('B','all_mask_full_prediction','-'),('C','partial_hybrid','--'),('C','all_mask_full_prediction','-')]:
   tt=sorted(map(int,summary[arm][ctx])); vals=[summary[arm][ctx][str(t)][g]['cosine_mean'] for t in tt];ax.plot(tt,vals,marker='.',linestyle=ls,color=colors[arm],label=f'{arm} {ctx}')
  ax.axhline(0,color='black',linewidth=.7);ax.set_ylabel(g);ax.grid(alpha=.25);ax.legend(fontsize=7,ncol=2)
 axs[-1].set_xlabel('DDPM timestep');fig.suptitle('VLB versus physical gradient cosine by parameter group');fig.savefig(OUT/'parameter_group_cosines.png',dpi=180);plt.close(fig)
 print('wrote gradient_summary.json/csv and plots')

if __name__=='__main__':main()
