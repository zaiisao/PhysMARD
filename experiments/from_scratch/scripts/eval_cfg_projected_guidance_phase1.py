#!/usr/bin/env python3
"""Evaluate saved 256-panel CFG outputs with Phase 8D/B6 and T2M metrics."""
from __future__ import annotations
import csv, gzip, importlib, importlib.util, json, sys, time, argparse
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_projected_guidance/phase1_256'
GEN=OUT/'generations';PANEL=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
UI_PATH='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
B6_PATH='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt'
FATCAT='/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f'
TEACHER='/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'
MODELS=('B_VLB','C_VLB_physics');SCALES=(1.,1.25,1.5,2.,3.,4.5);SEEDS=(712046,712047)

def boot(rows,values,seed,category=None,n=4000):
 by={}
 for r,v in zip(rows,values):
  if category is not None and r.get('category')!=category:continue
  if v is None or not np.isfinite(v):continue
  cid=r['motion_id'].split('_')[-1].lstrip('M');by.setdefault(cid,[]).append(float(v))
 if not by:return {'n_source_clusters':0,'mean':None,'ci95':None}
 arr=np.asarray([np.mean(by[k]) for k in sorted(by)]);rng=np.random.default_rng(seed);draw=rng.choice(arr,(n,len(arr)),replace=True).mean(1)
 return {'n_source_clusters':len(arr),'mean':float(arr.mean()),'ci95':np.percentile(draw,[2.5,97.5]).tolist()}
def nested(r,key):
 for k in key.split('.'):r=r[k]
 return float(r) if isinstance(r,(int,float,np.number)) and np.isfinite(r) else None
def load_physical_cell(model,scale,seed,panel):
 arr=[]
 for ci in range((len(panel)+63)//64):
  path=GEN/f'{model}_cfg{scale:g}_seed{seed}_chunk{ci}.npz'
  if not path.exists():raise FileNotFoundError(path)
  d=np.load(path,allow_pickle=False);arr.append((d['panel_indices'],d['physical_motions']))
 cat=sorted([(int(i),m[j]) for ids,m in arr for j,i in enumerate(ids)],key=lambda x:x[0])
 return np.stack([x[1] for x in cat]).astype(np.float32)
def load_eval_cell(model,scale,seed,panel):
 arr=[]
 for ci in range((len(panel)+63)//64):
  d=np.load(GEN/f'{model}_cfg{scale:g}_seed{seed}_chunk{ci}.npz',allow_pickle=False);arr.append((d['panel_indices'],d['eval_normalized_motions']))
 cat=sorted([(int(i),m[j]) for ids,m in arr for j,i in enumerate(ids)],key=lambda x:x[0])
 # Evaluation-normalized arrays are padded to each chunk's own maximum length.
 # Restore one panel-wide time dimension before stacking chunks of different lengths.
 max_frames=max(int(r['frames']) for r in panel)
 out=np.zeros((len(panel),max_frames,67),np.float32)
 for i,motion in cat:out[i,:min(max_frames,len(motion))]=motion[:max_frames]
 return out

def main():
 global OUT,GEN
 parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=0,help='optional leading-panel smoke subset; default is all 256');parser.add_argument('--output',default='',help='optional output directory');parser.add_argument('--generation-dir',default='',help='optional generation directory');args=parser.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in project environment')
 if args.output:OUT=Path(args.output);OUT.mkdir(parents=True,exist_ok=True)
 if args.generation_dir:GEN=Path(args.generation_dir)
 torch.set_num_threads(4);device=torch.device('cuda:0');torch.cuda.set_device(device)
 sys.path.insert(0,str(ROOT));sys.path.extend([FATCAT,TEACHER])
 import experiments.from_scratch.scripts.run_mar_cfg_ablation as mar
 from original_raw_B6_source.inference import load_model as load_b6_model
 from models.AE import AE_models
 rows=sorted(json.loads(PANEL.read_text())['items'],key=lambda r:int(r['panel_index']))
 if args.limit:rows=rows[:args.limit]
 if len(rows)<=50:
  # Smoke-only fallback: production 256-item runs keep the unchanged 50-pair
  # diversity estimator; tiny smoke panels cannot satisfy its sample-count rule.
  _div=mar.calculate_diversity
  mar.calculate_diversity=lambda x,n:_div(x,min(n,len(x)-1))
 mar.DEVICE=device
 if (OUT/'per_motion_metrics.json.gz').exists():per=json.load(gzip.open(OUT/'per_motion_metrics.json.gz','rt'))
 else:per={}
 if (OUT/'semantic_metrics.json').exists():sem=json.loads((OUT/'semantic_metrics.json').read_text())
 else:sem={}
 ui_spec=importlib.util.spec_from_file_location('cfg_projected_guidance_ui',UI_PATH);ui=importlib.util.module_from_spec(ui_spec);sys.modules[ui_spec.name]=ui;ui_spec.loader.exec_module(ui)
 b6=load_b6_model('cuda:0',checkpoint=B6_PATH).eval();b6.requires_grad_(False);cfg=ui.Config(name='cfg_projected_guidance_phase1',arm='unrestricted')
 ev,glove=mar.get_evaluator(device)
 refz=np.load(REF,allow_pickle=False);eval_mean,eval_std=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'),np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
 panel_idx=np.asarray([int(r['panel_index']) for r in rows]);ref_eval=refz['normalized_motions'][panel_idx].astype(np.float32);ref_emb=mar.embeddings(ref_eval,rows,ev,glove)[1]
 ref_cache=OUT/'reference_physical_per_motion.json.gz'
 if ref_cache.exists():reference=json.load(gzip.open(ref_cache,'rt'))
 else:
  train_mean,train_std=np.load('/disk4/jaehoon/HumanML3D/Mean.npy'),np.load('/disk4/jaehoon/HumanML3D/Std.npy')
  rec=np.zeros((len(rows),ref_eval.shape[1],67),np.float32);ae_phys=np.zeros_like(rec)
  rec[:]=ref_eval*eval_std+eval_mean
  ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False)['ae']);ae.eval().to(device)
  with torch.no_grad():
   for i,row in enumerate(rows):
    L=int(row['frames']);x=(rec[i,:L]-train_mean)/train_std;pad=(-L)%4
    if pad:x=np.pad(x,((0,pad),(0,0)),mode='edge')
    tensor=torch.as_tensor(x[None],dtype=torch.float32,device=device);lat=ae.encode(tensor);dec=ae.decode(lat).squeeze(0).cpu().numpy()[:L]
    ae_phys[i,:L]=dec*train_std+train_mean
  reference={}
  for name,motions in (('Recorded',rec),('AE_reconstruction',ae_phys)):
   reference[name]=mar.per_motion_physics(motions,rows,b6,ui,cfg)
   for i,row in enumerate(rows):
    L=int(row['frames']);j=mar.recover_from_ric(motions[i,:L]);root=j[:,0,[0,2]]
    vel=np.diff(j,axis=0)*20.;acc=np.diff(vel,axis=0)*20.;jerk=np.diff(acc,axis=0)*20.;local=j[:,1:]-j[:,0:1]
    reference[name][i]['root_net_displacement_m']=float(np.linalg.norm(root[-1]-root[0]));reference[name][i]['root_path_length_m']=float(np.linalg.norm(np.diff(root,axis=0),axis=-1).sum())
    reference[name][i]['joint_jerk_mps3_mean']=float(np.linalg.norm(jerk,axis=-1).mean()) if len(jerk) else 0.;reference[name][i]['joint_pose_amplitude_rms_m']=float(np.sqrt(np.mean((local-local.mean(axis=0,keepdims=True))**2)))
   print('reference physical baseline',name,flush=True)
  with gzip.open(ref_cache,'wt') as f:json.dump(reference,f,separators=(',',':'),allow_nan=False)
 start=time.time()
 for model in MODELS:
  for seed in SEEDS:
   for scale in SCALES:
    key=f'{model}|cfg{scale:g}|seed{seed}'
    if key in per and key in sem:continue
    if key not in per:
     phys=load_physical_cell(model,scale,seed,rows)
     per[key]=mar.per_motion_physics(phys,rows,b6,ui,cfg)
     for i,row in enumerate(rows):
      L=int(row['frames']);j=mar.recover_from_ric(phys[i,:L]);root=j[:,0,[0,2]]
      vel=np.diff(j,axis=0)*20.;acc=np.diff(vel,axis=0)*20.;jerk=np.diff(acc,axis=0)*20.
      local=j[:,1:]-j[:,0:1]
      per[key][i]['root_net_displacement_m']=float(np.linalg.norm(root[-1]-root[0]))
      per[key][i]['root_path_length_m']=float(np.linalg.norm(np.diff(root,axis=0),axis=-1).sum())
      per[key][i]['joint_jerk_mps3_mean']=float(np.linalg.norm(jerk,axis=-1).mean()) if len(jerk) else 0.
      per[key][i]['joint_pose_amplitude_rms_m']=float(np.sqrt(np.mean((local-local.mean(axis=0,keepdims=True))**2)))
     with gzip.open(OUT/'per_motion_metrics.json.gz.tmp','wt') as f:json.dump(per,f,separators=(',',':'),allow_nan=False)
     (OUT/'per_motion_metrics.json.gz.tmp').replace(OUT/'per_motion_metrics.json.gz')
     print('physical',key,'motions',len(per[key]),flush=True)
    if key not in sem:
     motions=load_eval_cell(model,scale,seed,rows)
     sem[key]=mar.semantic_metrics(motions,rows,ref_emb,ev,glove,seed=seed)
     (OUT/'semantic_metrics.json').write_text(json.dumps(sem,indent=2,allow_nan=False)+'\n')
     print('semantic',key,flush=True)
 # Aggregate motion-level estimates, paired source-cluster bootstrap and activity strata.
 metric_keys=('phase8d.contact_motion_speed_cm_s','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm','phase8d.coverage_fraction','phase8d.fixed_floor_positive_separation_mm','all_grounded_horizontal_speed_mps','near_plane_penetration_gt5mm_fraction','near_plane_floating_gt20mm_fraction','root_speed_mps','root_net_displacement_m','root_path_length_m','joint_pose_amplitude_rms_m','swing_foot_speed_mps','joint_speed_mps','joint_acceleration_mps2','joint_jerk_mps3_mean','bone_length_sd_over_time_m','airborne_coverage','airborne_episode_duration_s','airborne_swing_foot_speed_mps','contact_fragmentation_per_minute','contact_episode_duration_s','contact_episode_net_displacement_cm','long_contact_episode_duration_s','long_contact_episode_net_displacement_cm','b6.grounded_probability_mean','b6.sticking_probability_mean','b6.sliding_probability_mean','b6.airborne_probability_mean','b6.grounded_airborne_entropy_nats_mean','b6.conditional_stick_slide_entropy_nats_given_contact')
 report={'panel_n':len(rows),'category_counts':{c:sum(r['category']==c for r in rows) for c in sorted({r['category'] for r in rows})},'panel_manifest':str(PANEL),'models':list(MODELS),'scales':list(SCALES),'seeds':list(SEEDS),'device':torch.cuda.get_device_name(device),'bootstrap':{'draws':4000,'cluster':'source ID after removing leading M; paired seed averages','seed_pairing':'same seed, chunk, token order and Gaussian noise bank across cells'},'physical':{},'semantic':{},'paired_cfg_vs_1':{},'paired_semantic_vs_1':{},'matched_training_C_minus_B_at_cfg1':{},'fixed_reference_masks':'Not applied to free generations because caption-matched outputs have no valid framewise temporal correspondence to recorded motions. Contact re-inference and B6-independent geometry of generated world trajectories are reported; fixed masks are used only for paired branch-local diagnostics.'}
 report['reference_physical']={name:{m:boot(rows,[nested(r,m) for r in source],6000+len(m)) for m in metric_keys} for name,source in reference.items()}
 for model in MODELS:
  report['physical'][model]={};report['semantic'][model]={}
  for scale in SCALES:
   ks=[f'{model}|cfg{scale:g}|seed{s}' for s in SEEDS];motion_rows=[]
   for i,row in enumerate(rows):
    rec={'motion_id':row['motion_id'],'category':row['category']}
    for metric in metric_keys:
     rec[metric]=float(np.mean([nested(per[k][i],metric) for k in ks]))
    rec['near_plane']={}
    for th in ('5mm','10mm','20mm','40mm','60mm'):
     for met in ('coverage','horizontal_speed_mps','clearance_mm_median','penetration_gt5mm_fraction'):
      vv=[per[k][i]['near_plane'][th][met] for k in ks if per[k][i]['near_plane'][th][met] is not None]
      rec['near_plane'].setdefault(th,{})[met]=float(np.mean(vv)) if vv else None
    motion_rows.append(rec)
   report['physical'][model][str(scale)]={m:boot(rows,[r[m] for r in motion_rows],1000+len(m)+int(scale*100)) for m in metric_keys}
   report['physical'][model][str(scale)]['near_plane_thresholds']={}
   for th in ('5mm','10mm','20mm','40mm','60mm'):
    report['physical'][model][str(scale)]['near_plane_thresholds'][th]={met:boot(rows,[r['near_plane'][th][met] for r in motion_rows],2000+len(met)+int(scale*100)+len(th)) for met in ('coverage','horizontal_speed_mps','clearance_mm_median','penetration_gt5mm_fraction')}
   report['physical'][model][str(scale)]['by_activity']={cat:{met:boot(rows,[r[met] for r in motion_rows],3000+len(met)+int(scale*100),category=cat) for met in metric_keys} for cat in ('stationary','walking','running','jumping','dancing')}
   sk=[sem[k] for k in ks]
   report['semantic'][model][str(scale)]={'fid':{'seed_values':[x['fid'] for x in sk],'mean':float(np.mean([x['fid'] for x in sk]))},'matching_distance':{'seed_values':[x['matching_distance'] for x in sk],'mean':float(np.mean([x['matching_distance'] for x in sk]))},'clip_alignment':{'seed_values':[x['clip_alignment'] for x in sk],'mean':float(np.mean([x['clip_alignment'] for x in sk]))},'diversity':{'seed_values':[x['diversity'] for x in sk],'mean':float(np.mean([x['diversity'] for x in sk]))},'r_precision_top1_top2_top3_mean':np.mean([x['r_precision_top1_top2_top3'] for x in sk],axis=0).tolist()}
  for scale in SCALES[1:]:
   report['paired_cfg_vs_1'].setdefault(model,{})[str(scale)]={}
   for metric in metric_keys:
    a=np.mean([[nested(per[f'{model}|cfg{scale:g}|seed{s}'][i],metric) for i in range(len(rows))] for s in SEEDS],axis=0)
    b=np.mean([[nested(per[f'{model}|cfg1|seed{s}'][i],metric) for i in range(len(rows))] for s in SEEDS],axis=0)
    report['paired_cfg_vs_1'][model][str(scale)][metric]=boot(rows,a-b,4000+len(metric)+int(scale*100))
   report['paired_semantic_vs_1'].setdefault(model,{})[str(scale)]={}
   for metric in ('matching_distance','clip_alignment'):
    va=np.mean([[sem[f'{model}|cfg{scale:g}|seed{s}']['per_motion'][metric][i] for i in range(len(rows))] for s in SEEDS],axis=0)
    vb=np.mean([[sem[f'{model}|cfg1|seed{s}']['per_motion'][metric][i] for i in range(len(rows))] for s in SEEDS],axis=0)
    report['paired_semantic_vs_1'][model][str(scale)][metric]=boot(rows,va-vb,7000+len(metric)+int(scale*100))
   for j,metric in enumerate(('r_precision_top1_top2_top3',)):
    for rank in range(3):
     va=np.mean([[sem[f'{model}|cfg{scale:g}|seed{s}']['per_motion'][metric][i][rank] for i in range(len(rows))] for s in SEEDS],axis=0)
     vb=np.mean([[sem[f'{model}|cfg1|seed{s}']['per_motion'][metric][i][rank] for i in range(len(rows))] for s in SEEDS],axis=0)
     report['paired_semantic_vs_1'][model][str(scale)][f'r_precision_top{rank+1}']=boot(rows,va-vb,7100+rank+int(scale*100))
 for metric in metric_keys:
  a=np.mean([[nested(per[f'C_VLB_physics|cfg1|seed{s}'][i],metric) for i in range(len(rows))] for s in SEEDS],axis=0)
  b=np.mean([[nested(per[f'B_VLB|cfg1|seed{s}'][i],metric) for i in range(len(rows))] for s in SEEDS],axis=0)
  report['matched_training_C_minus_B_at_cfg1'][metric]=boot(rows,a-b,5000+len(metric))
 report['matched_training_C_minus_B_by_cfg']={};report['cfg_by_training_interaction']={}
 for scale in SCALES:
  report['matched_training_C_minus_B_by_cfg'][str(scale)]={}
  report['cfg_by_training_interaction'][str(scale)]={}
  for metric in metric_keys:
   c=np.mean([[nested(per[f'C_VLB_physics|cfg{scale:g}|seed{s}'][i],metric) for i in range(len(rows))] for s in SEEDS],axis=0)
   b=np.mean([[nested(per[f'B_VLB|cfg{scale:g}|seed{s}'][i],metric) for i in range(len(rows))] for s in SEEDS],axis=0)
   report['matched_training_C_minus_B_by_cfg'][str(scale)][metric]=boot(rows,c-b,8100+len(metric)+int(scale*100))
   c1=np.mean([[nested(per[f'C_VLB_physics|cfg1|seed{s}'][i],metric) for i in range(len(rows))] for s in SEEDS],axis=0)
   b1=np.mean([[nested(per[f'B_VLB|cfg1|seed{s}'][i],metric) for i in range(len(rows))] for s in SEEDS],axis=0)
   report['cfg_by_training_interaction'][str(scale)][metric]=boot(rows,(c-c1)-(b-b1),9100+len(metric)+int(scale*100))
  for metric in ('clip_alignment','matching_distance'):
   c=np.mean([[sem[f'C_VLB_physics|cfg{scale:g}|seed{s}']['per_motion'][metric][i] for i in range(len(rows))] for s in SEEDS],axis=0)
   b=np.mean([[sem[f'B_VLB|cfg{scale:g}|seed{s}']['per_motion'][metric][i] for i in range(len(rows))] for s in SEEDS],axis=0)
   c1=np.mean([[sem[f'C_VLB_physics|cfg1|seed{s}']['per_motion'][metric][i] for i in range(len(rows))] for s in SEEDS],axis=0)
   b1=np.mean([[sem[f'B_VLB|cfg1|seed{s}']['per_motion'][metric][i] for i in range(len(rows))] for s in SEEDS],axis=0)
   report['cfg_by_training_interaction'][str(scale)][metric]=boot(rows,(c-c1)-(b-b1),10100+len(metric)+int(scale*100))
 (OUT/'phase1_256_results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 write_factorial_tables(report,per,sem,rows,metric_keys,OUT)
 plot_results(report)
 print('wrote full-panel report; seconds',time.time()-start,flush=True)

def plot_results(report):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 colors={'B_VLB':'#38a169','C_VLB_physics':'#805ad5'}
 fig,axs=plt.subplots(1,2,figsize=(11,4.7),constrained_layout=True)
 for model,color in colors.items():
  xs=[report['physical'][model][str(s)]['phase8d.contact_motion_speed_cm_s']['mean'] for s in SCALES]
  ys=[report['semantic'][model][str(s)]['clip_alignment']['mean'] for s in SCALES]
  axs[0].plot(xs,ys,marker='o',label=model,color=color)
  for s,x,y in zip(SCALES,xs,ys):axs[0].annotate(f'{s:g}',(x,y),xytext=(3,3),textcoords='offset points',fontsize=7)
  drift=[report['physical'][model][str(s)]['contact_low_frequency_drift_cm_s']['mean'] for s in SCALES]
  axs[1].plot(xs,drift,marker='o',label=model,color=color)
 axs[0].set_xlabel('Generated grounded contact speed (cm/s; lower is better)');axs[0].set_ylabel('CLIP alignment (higher is better)');axs[0].set_title('Physical–text alignment Pareto');axs[0].grid(alpha=.25);axs[0].legend(fontsize=8)
 axs[1].set_xlabel('Generated grounded contact speed (cm/s)');axs[1].set_ylabel('Low-frequency contact drift (cm/s)');axs[1].set_title('Contact speed and persistent drift');axs[1].grid(alpha=.25);axs[1].legend(fontsize=8)
 fig.savefig(OUT/'phase1_256_pareto.png',dpi=180);plt.close(fig)

def write_factorial_tables(report,per,sem,rows,metric_keys,out):
 fields=['contrast','model','cfg','metric','n_source_clusters','mean','ci95_low','ci95_high']
 summary=[]
 def add(contrast,model,cfg,metric,obj):
  if not obj or obj.get('mean') is None:return
  ci=obj.get('ci95') or [None,None]
  summary.append({'contrast':contrast,'model':model,'cfg':cfg,'metric':metric,'n_source_clusters':obj.get('n_source_clusters'),
                  'mean':obj.get('mean'),'ci95_low':ci[0],'ci95_high':ci[1]})
 for model,scales in report['paired_cfg_vs_1'].items():
  for scale,metrics in scales.items():
   for metric,obj in metrics.items():add('CFG_scale_minus_CFG1',model,scale,metric,obj)
 for model,scales in report['paired_semantic_vs_1'].items():
  for scale,metrics in scales.items():
   for metric,obj in metrics.items():add('CFG_scale_minus_CFG1',model,scale,metric,obj)
 for scale,metrics in report['matched_training_C_minus_B_by_cfg'].items():
  for metric,obj in metrics.items():add('C_minus_B_at_CFG', 'C_VLB_physics_minus_B_VLB',scale,metric,obj)
 for scale,metrics in report['cfg_by_training_interaction'].items():
  for metric,obj in metrics.items():add('CFG_by_training_interaction','C_vs_B',scale,metric,obj)
 with (out/'factorial_comparison_summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(summary)
 pair_fields=['contrast','motion_id','category','model','cfg','metric','delta']
 path=out/'paired_motion_deltas.csv.gz'
 with gzip.open(path,'wt',newline='') as f:
  w=csv.DictWriter(f,fieldnames=pair_fields);w.writeheader()
  def average(values):
   vals=[v for v in values if v is not None and np.isfinite(v)]
   return float(np.mean(vals)) if vals else None
  def emit(contrast,motion,category,model,scale,metric,value):
   if value is not None and np.isfinite(value):w.writerow({'contrast':contrast,'motion_id':motion,'category':category,'model':model,'cfg':scale,'metric':metric,'delta':value})
  for model in MODELS:
   for scale in SCALES[1:]:
    for i,row in enumerate(rows):
     for metric in metric_keys:
      a=average([nested(per[f'{model}|cfg{scale:g}|seed{s}'][i],metric) for s in SEEDS])
      b=average([nested(per[f'{model}|cfg1|seed{s}'][i],metric) for s in SEEDS])
      emit('CFG_scale_minus_CFG1',row['motion_id'],row['category'],model,scale,metric,None if a is None or b is None else a-b)
     for metric in ('matching_distance','clip_alignment'):
      a=average([sem[f'{model}|cfg{scale:g}|seed{s}']['per_motion'][metric][i] for s in SEEDS])
      b=average([sem[f'{model}|cfg1|seed{s}']['per_motion'][metric][i] for s in SEEDS])
      emit('CFG_scale_minus_CFG1',row['motion_id'],row['category'],model,scale,metric,None if a is None or b is None else a-b)
     for rank in range(3):
      a=average([sem[f'{model}|cfg{scale:g}|seed{s}']['per_motion']['r_precision_top1_top2_top3'][i][rank] for s in SEEDS])
      b=average([sem[f'{model}|cfg1|seed{s}']['per_motion']['r_precision_top1_top2_top3'][i][rank] for s in SEEDS])
      emit('CFG_scale_minus_CFG1',row['motion_id'],row['category'],model,scale,f'r_precision_top{rank+1}',None if a is None or b is None else a-b)
  for scale in SCALES:
   for i,row in enumerate(rows):
    for metric in metric_keys:
     c=average([nested(per[f'C_VLB_physics|cfg{scale:g}|seed{s}'][i],metric) for s in SEEDS])
     b=average([nested(per[f'B_VLB|cfg{scale:g}|seed{s}'][i],metric) for s in SEEDS])
     c1=average([nested(per[f'C_VLB_physics|cfg1|seed{s}'][i],metric) for s in SEEDS])
     b1=average([nested(per[f'B_VLB|cfg1|seed{s}'][i],metric) for s in SEEDS])
     emit('C_minus_B_at_CFG',row['motion_id'],row['category'],'C_VLB_physics_minus_B_VLB',scale,metric,None if c is None or b is None else c-b)
     if None not in (c,b,c1,b1):emit('CFG_by_training_interaction',row['motion_id'],row['category'],'C_vs_B',scale,metric,(c-c1)-(b-b1))
    for metric in ('matching_distance','clip_alignment'):
     cs=average([sem[f'C_VLB_physics|cfg{scale:g}|seed{s}']['per_motion'][metric][i] for s in SEEDS]);bs=average([sem[f'B_VLB|cfg{scale:g}|seed{s}']['per_motion'][metric][i] for s in SEEDS])
     c1s=average([sem[f'C_VLB_physics|cfg1|seed{s}']['per_motion'][metric][i] for s in SEEDS]);b1s=average([sem[f'B_VLB|cfg1|seed{s}']['per_motion'][metric][i] for s in SEEDS])
     if None not in (cs,bs,c1s,b1s):emit('CFG_by_training_interaction',row['motion_id'],row['category'],'C_vs_B',scale,metric,(cs-c1s)-(bs-b1s))

if __name__=='__main__':main()
