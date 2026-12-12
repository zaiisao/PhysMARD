#!/usr/bin/env python3
"""Aggregate cached CFG origin dose-response metrics and produce report figures (CPU only)."""
import gzip,json
from pathlib import Path
import numpy as np

ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_origin'
MODELS=('Original_pretrained','A_native_MSE','B_VLB','C_VLB_physics')
SCALES=(0.,1.,2.,3.,4.5);SEEDS=(712046,712047)
METRICS=(
 'phase8d.contact_motion_speed_cm_s','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm',
 'phase8d.coverage_fraction','phase8d.fixed_floor_positive_separation_mm','all_grounded_horizontal_speed_mps',
 'near_plane_penetration_gt5mm_fraction','near_plane_floating_gt20mm_fraction','root_speed_mps','swing_foot_speed_mps',
 'joint_speed_mps','joint_acceleration_mps2','b6.grounded_probability_mean','b6.sticking_probability_mean',
 'b6.sliding_probability_mean','b6.airborne_probability_mean','b6.grounded_airborne_entropy_nats_mean',
 'b6.conditional_stick_slide_entropy_nats_given_contact','grounded_geometry.grounded_weighted_clearance_mm_mean',
 'contact_episode_duration_s','contact_fragmentation_per_minute','contact_episode_net_displacement_cm',
 'long_contact_episode_duration_s','long_contact_episode_net_displacement_cm')
CATS=('stationary','walking','running','jumping','dancing','deliberate_foot_lift')

def nested(r,key):
 for k in key.split('.'):r=r[k]
 return float(r) if isinstance(r,(int,float,np.number)) and np.isfinite(r) else None
def flat_nested(m,key):
 if key=='flat_slide_given_flat_posterior':key='flat_sliding_probability_given_flat'
 vals=[]
 for foot in m['feet']:
  cur=foot
  for k in key.split('.'):cur=cur[k]
  vals.append(float(cur))
 return float(np.mean(vals))
def boot(rows,vals,seed,category=None,nboot=4000):
 by={}
 for r,v in zip(rows,vals):
  if category is not None and r.get('category')!=category:continue
  if v is None or not np.isfinite(v):continue
  cid=r['motion_id'].split('_')[-1].lstrip('M');by.setdefault(cid,[]).append(float(v))
 if not by:return {'n_source_clusters':0,'mean':None,'ci95':None}
 ids=sorted(by);means=np.asarray([np.mean(by[i]) for i in ids]);rng=np.random.default_rng(seed)
 draws=rng.choice(means,(nboot,len(means)),replace=True).mean(1)
 return {'n_source_clusters':len(ids),'mean':float(means.mean()),'ci95':np.percentile(draws,[2.5,97.5]).tolist()}
def load():
 per=json.load(gzip.open(OUT/'per_motion_metrics.json.gz','rt'))
 sem=json.loads((OUT/'semantic_metrics.json').read_text())
 flat=json.load(gzip.open(OUT/'flat_geometry_per_motion.json.gz','rt'))
 rows=json.loads((ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json').read_text())
 rows=sorted(rows,key=lambda r:int(r['panel_index']))
 return rows,per,sem,flat
def main():
 rows,per,sem,flat=load()
 expected={f'{m}|cfg{s:g}|seed{seed}' for m in MODELS for s in SCALES for seed in SEEDS}
 assert expected<=set(per) and expected<=set(sem) and expected<=set(flat), 'cached evaluation does not contain all 40 run cells'
 report={'experiment':'CFG dose response; fixed native 18 MAR passes, 50-step DDPM','panel_size':len(rows),'models':list(MODELS),'cfg_scales':list(SCALES),'seeds':list(SEEDS),'device':'NVIDIA RTX A6000 (generation/evaluation)','physical_metrics':{},'near_plane_threshold_sensitivity':{},'flat_geometry_metrics':{},'semantic_metrics':{},'paired_cfg_vs_1':{},'paired_semantic_vs_1':{},'bootstrap':{'draws':4000,'cluster':'source motion identifier after stripping M prefix','pairing':'average two matched generation seeds per motion before bootstrap'}}
 legacy=json.loads((ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/mar_cfg_ablation_report.json').read_text())
 report['reference_distributions_from_corrected_phase8d']={name:legacy['physical_category_summary'][name]['all'] for name in ('Recorded','AE_reconstruction')}
 report['prior_native_M0_reference']={'same_checkpoint_seed712046_metrics':legacy['physical_category_summary']['M0']['all'],'prior_exact_baseline_reproduction':legacy['baseline_reproduction'],'caveat':'This audit used a deliberate shared CFG=1 Gaussian replay bank across scale/model cells. A separate unchanged native rerun on the same panel/seed did not numerically reproduce M0_final bitwise (see native_baseline_reproduction.json); random draws after the initial state remain sensitive to RNG consumption and CUDA execution. The 40-cell CFG dose response is internally paired under its documented replay protocol.'}
 try:report['native_baseline_reproduction']=json.loads((OUT/'native_baseline_reproduction.json').read_text())
 except Exception:pass
 for m in MODELS:
  report['physical_metrics'][m]={};report['near_plane_threshold_sensitivity'][m]={};report['flat_geometry_metrics'][m]={};report['semantic_metrics'][m]={};report['paired_cfg_vs_1'][m]={};report['paired_semantic_vs_1'][m]={}
  for sc in SCALES:
   key=str(sc);ks=[f'{m}|cfg{sc:g}|seed{s}' for s in SEEDS];rs=[per[k] for k in ks]
   out={}
   for metric in METRICS:
    vals=np.mean(np.asarray([[nested(r,metric) for r in run] for run in rs],dtype=float),axis=0)
    out[metric]=boot(rows,vals,991+int(sc*10)+len(metric))
   out['by_activity']={cat:{metric:boot(rows,[np.mean([nested(per[k][i],metric) for k in ks]) for i in range(len(rows))],1991+int(sc*10)+len(metric),cat) for metric in METRICS} for cat in CATS}
   report['physical_metrics'][m][key]=out
   report['near_plane_threshold_sensitivity'][m][key]={}
   for th in ('5mm','10mm','20mm','40mm','60mm'):
    report['near_plane_threshold_sensitivity'][m][key][th]={}
    for metric in ('coverage','horizontal_speed_mps','clearance_mm_median','penetration_gt5mm_fraction'):
     vals=[]
     for i in range(len(rows)):
      vs=[per[k][i]['near_plane'][th][metric] for k in ks]
      vs=[float(v) for v in vs if v is not None]
      vals.append(float(np.mean(vs)) if vs else None)
     report['near_plane_threshold_sensitivity'][m][key][th][metric]=boot(rows,vals,2991+int(sc*10)+len(metric)+len(th))
   fs=[flat[k] for k in ks];report['flat_geometry_metrics'][m][key]={}
   fkeys=('flat_slide_given_flat_posterior','support_level_three_point_ground_probability.20','canonical_three_point_ground_probability.20','tolerance_metrics.20.S0.transition_count','tolerance_metrics.20.S1.transition_count','tolerance_metrics.20.S2.transition_count','tolerance_metrics.20.fraction_unconstrained_pad_displacement')
   for metric in fkeys:
    vals=[np.mean([flat_nested(fsrun[i],metric) for fsrun in fs]) for i in range(len(rows))]
    report['flat_geometry_metrics'][m][key][metric]=boot(rows,vals,3991+int(sc*10)+len(metric))
   report['flat_geometry_metrics'][m][key]['by_activity']={cat:{metric:boot(rows,[np.mean([flat_nested(fsrun[i],metric) for fsrun in fs]) for i in range(len(rows))],4991+int(sc*10)+len(metric),cat) for metric in ('flat_slide_given_flat_posterior','support_level_three_point_ground_probability.20','tolerance_metrics.20.fraction_unconstrained_pad_displacement')} for cat in CATS}
   semrows=[sem[k] for k in ks]
   report['semantic_metrics'][m][key]={metric:{'seed_values':[float(x[metric]) for x in semrows],'mean':float(np.mean([x[metric] for x in semrows]))} for metric in ('fid','matching_distance','clip_alignment','diversity')}
   report['semantic_metrics'][m][key]['r_precision_top1_top2_top3_mean']=np.mean([x['r_precision_top1_top2_top3'] for x in semrows],axis=0).tolist()
  for sc in (0.,2.,3.,4.5):
   key=str(sc);report['paired_cfg_vs_1'][m][key]={};report['paired_semantic_vs_1'][m][key]={}
   for metric in METRICS:
    a=np.mean([[nested(per[f'{m}|cfg{sc:g}|seed{s}'][i],metric) for i in range(len(rows))] for s in SEEDS],axis=0)
    b=np.mean([[nested(per[f'{m}|cfg1|seed{s}'][i],metric) for i in range(len(rows))] for s in SEEDS],axis=0)
    report['paired_cfg_vs_1'][m][key][metric]=boot(rows,a-b,6001+int(sc*100)+len(metric))
    report['paired_cfg_vs_1'][m][key].setdefault('by_activity',{})[metric]={cat:boot(rows,a-b,7001+int(sc*100)+len(metric),cat) for cat in CATS}
   for metric in ('matching_distance','clip_alignment'):
    a=np.mean([[sem[f'{m}|cfg{sc:g}|seed{s}']['per_motion'][metric][i] for i in range(len(rows))] for s in SEEDS],axis=0)
    b=np.mean([[sem[f'{m}|cfg1|seed{s}']['per_motion'][metric][i] for i in range(len(rows))] for s in SEEDS],axis=0)
    report['paired_semantic_vs_1'][m][key][metric]=boot(rows,a-b,8001+int(sc*100)+len(metric))
   for metric in ('r_precision_top1_top2_top3',):
    report['paired_semantic_vs_1'][m][key][metric]=[]
    for j in range(3):
     a=np.mean([[sem[f'{m}|cfg{sc:g}|seed{s}']['per_motion'][metric][i][j] for i in range(len(rows))] for s in SEEDS],axis=0)
     b=np.mean([[sem[f'{m}|cfg1|seed{s}']['per_motion'][metric][i][j] for i in range(len(rows))] for s in SEEDS],axis=0)
     report['paired_semantic_vs_1'][m][key][metric].append(boot(rows,a-b,9001+int(sc*100)+j))
 (OUT/'cfg_origin_dose_response.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 make_plots(report);make_branch_plot()
 print('wrote cached aggregate report and figures')
def make_plots(report):
 import matplotlib.pyplot as plt
 colors={'Original_pretrained':'#2b6cb0','A_native_MSE':'#dd6b20','B_VLB':'#38a169','C_VLB_physics':'#805ad5'}
 fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
 metrics=[('phase8d.contact_motion_speed_cm_s','Grounded contact speed (cm/s)'),('contact_low_frequency_drift_cm_s','Low frequency drift (cm/s)'),('contact_high_frequency_jitter_cm','High frequency jitter (cm)'),('phase8d.coverage_fraction','B6 grounded coverage')]
 for ax,(metric,title) in zip(axs.flat,metrics):
  for m in MODELS:
   xs=np.asarray(SCALES);vals=[report['physical_metrics'][m][str(x)][metric]['mean'] for x in SCALES]
   lows=[report['physical_metrics'][m][str(x)][metric]['ci95'][0] for x in SCALES];highs=[report['physical_metrics'][m][str(x)][metric]['ci95'][1] for x in SCALES]
   ax.plot(xs,vals,marker='o',label=m,color=colors[m]);ax.fill_between(xs,lows,highs,color=colors[m],alpha=.12)
  ax.set_title(title);ax.set_xlabel('CFG scale');ax.grid(alpha=.25)
 axs[0,0].legend(fontsize=8);fig.savefig(OUT/'cfg_physical_dose_response.png',dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
 for ax,metric,title in ((axs[0],'fid','FID (64 motions; descriptive)'),(axs[1],'clip_alignment','CLIP alignment')):
  for m in MODELS:
   xs=np.asarray(SCALES);ys=[report['semantic_metrics'][m][str(x)][metric]['mean'] for x in SCALES]
   ax.plot(xs,ys,marker='o',label=m,color=colors[m])
  ax.set_title(title);ax.set_xlabel('CFG scale');ax.grid(alpha=.25)
 axs[0].set_ylabel('lower is better');axs[1].set_ylabel('higher is better');axs[0].legend(fontsize=8)
 fig.savefig(OUT/'cfg_semantic_dose_response.png',dpi=180);plt.close(fig)
def make_branch_plot():
 import ast,matplotlib.pyplot as plt
 d=json.loads((OUT/'branch_contact_nonlinearity_report.json').read_text());curves=d['fixed_mask_physical_curves'];post=d['branch_contact_disagreement']
 fig,axs=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
 xs=[0,1,2,3,4.5]
 for model,color in (('Original_pretrained','#2b6cb0'),('C_VLB_physics','#805ad5')):
  key=str((model,'generated_native_CFG4.5',18,49));y=curves[key];axs[0].plot(xs,[y[f'{x:.1f}'] for x in xs],marker='o',label=model,color=color)
 axs[0].set_title('Fixed-contact speed vs CFG (pass 18, t=0)');axs[0].set_xlabel('CFG scale');axs[0].set_ylabel('RMS horizontal contact speed (m/s)');axs[0].grid(alpha=.25);axs[0].legend(fontsize=8)
 for model,color in (('Original_pretrained','#2b6cb0'),('C_VLB_physics','#805ad5')):
  ys=[]
  for p in (1,4,8,18):
   v=post[str((model,'generated_native_CFG4.5',p,49))];ys.append(np.mean(v['per_motion_state_posterior_tv']))
  axs[1].plot([1,4,8,18],ys,marker='o',label=model,color=color)
 axs[1].set_title('Conditional/unconditional B6 posterior TV');axs[1].set_xlabel('MAR outer pass');axs[1].set_ylabel('Mean posterior TV (4 representative motions)');axs[1].grid(alpha=.25);axs[1].legend(fontsize=8)
 fig.savefig(OUT/'branch_disagreement_and_contact_response.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
