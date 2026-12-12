#!/usr/bin/env python3
"""Evaluate matched CFG origin generation with existing Phase 8D/T2M evaluators."""
import gzip,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace');sys.path.insert(0,str(ROOT));OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_origin';GEN=OUT/'generations'
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto');ARGS=parser.parse_args()
sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from original_raw_B6_source.inference import load_model as load_b6_model
from experiments.from_scratch.scripts.run_mar_cfg_ablation import per_motion_physics,semantic_metrics,get_evaluator
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric
PANEL=ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
UI_PATH='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py';B6_PATH='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt'
MODELS=('Original_pretrained','A_native_MSE','B_VLB','C_VLB_physics');SCALES=(0.,1.,2.,3.,4.5);SEEDS=(712046,712047)
METRICS=('phase8d.contact_motion_speed_cm_s','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm','phase8d.coverage_fraction','phase8d.fixed_floor_positive_separation_mm','all_grounded_horizontal_speed_mps','near_plane_penetration_gt5mm_fraction','near_plane_floating_gt20mm_fraction','root_speed_mps','swing_foot_speed_mps','joint_speed_mps','joint_acceleration_mps2','b6.grounded_probability_mean','b6.sticking_probability_mean','b6.sliding_probability_mean','b6.airborne_probability_mean','b6.grounded_airborne_entropy_nats_mean','b6.conditional_stick_slide_entropy_nats_given_contact','grounded_geometry.grounded_weighted_clearance_mm_mean','contact_episode_duration_s','contact_episode_fragmentation_per_minute','contact_episode_net_displacement_cm','long_contact_episode_duration_s','long_contact_episode_net_displacement_cm')
def nested(r,key):
 for k in key.split('.'):r=r[k]
 return float(r) if isinstance(r,(int,float,np.number)) and np.isfinite(r) else None
def flat_nested(motion,key):
 # source_stats returns one geometric audit per foot; summarize both feet equally.
 if key=='flat_slide_given_flat_posterior':key='flat_sliding_probability_given_flat'
 vals=[]
 for foot in motion['feet']:
  cur=foot
  for part in key.split('.'):cur=cur[part]
  vals.append(float(cur))
 return float(np.mean(vals))
def boot(rows,vals,nboot=4000,seed=51904,category=None):
 by={}
 for r,v in zip(rows,vals):
  if category is not None and r.get('category')!=category:continue
  if v is None or not np.isfinite(v):continue
  cid=r['motion_id'].split('_')[-1].lstrip('M');by.setdefault(cid,[]).append(float(v))
 if not by:return {'n_clusters':0}
 ids=sorted(by);means=np.array([np.mean(by[x]) for x in ids]);rng=np.random.default_rng(seed);draw=rng.choice(means,(nboot,len(means)),replace=True).mean(1)
 return {'n_source_clusters':len(ids),'mean':float(means.mean()),'ci95':np.percentile(draw,[2.5,97.5]).tolist()}
def main():
 torch.set_num_threads(4)
 if ARGS.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
 device=torch.device('cuda:0' if ARGS.device=='cuda' or (ARGS.device=='auto' and torch.cuda.is_available()) else 'cpu')
 if device.type=='cuda':torch.cuda.set_device(device)
 rows=sorted(json.loads(PANEL.read_text()),key=lambda r:int(r['panel_index']));mod=importlib.import_module('experiments.from_scratch.scripts.run_mar_cfg_ablation');mod.DEVICE=device
 ev,glove=get_evaluator(device)
 refz=np.load(REF,allow_pickle=False);idx=np.asarray([int(r['panel_index']) for r in rows]);ref_eval=refz['normalized_motions'][idx].astype(np.float32);ref_emb=mod.embeddings(ref_eval,rows,ev,glove)[1]
 spec=importlib.util.spec_from_file_location('ui_cfg_origin_eval',UI_PATH);ui=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ui;spec.loader.exec_module(ui);b6=load_b6_model('cpu',checkpoint=B6_PATH).eval();b6.requires_grad_(False);cfg=ui.Config(name='cfg_origin',arm='unrestricted')
 per={};sem={};flatper={};runs=[];t0=time.time()
 if (OUT/'per_motion_metrics.json.gz').exists():
  with gzip.open(OUT/'per_motion_metrics.json.gz','rt') as f:per=json.load(f)
 if (OUT/'semantic_metrics.json').exists():sem=json.loads((OUT/'semantic_metrics.json').read_text())
 if (OUT/'flat_geometry_per_motion.json.gz').exists():
  with gzip.open(OUT/'flat_geometry_per_motion.json.gz','rt') as f:flatper=json.load(f)
 flatmod=importlib.import_module('experiments.from_scratch.scripts.run_flat_foot_sliding_audit');flatmod.SAMPLES=8
 flat_cache=OUT/'flat_geometry_per_motion.jsonl';flat_done={}
 if flat_cache.exists():
  for line in flat_cache.read_text().splitlines():
   try:
    rec=json.loads(line);flat_done.setdefault(rec['run_key'],{})[rec['motion_index']]=rec['metrics']
   except Exception:pass
 for model in MODELS:
  for seed in SEEDS:
   for scale in SCALES:
    p=GEN/f'{model}_cfg{scale:g}_seed{seed}.npz'
    if not p.exists():
     print('incomplete generation grid; cannot evaluate missing cell',p,flush=True);return
    z=np.load(p,allow_pickle=False);phys=z['physical_motions'];eval_norm=z['eval_normalized_motions']
    key=f'{model}|cfg{scale:g}|seed{seed}'
    if key not in per:
     per[key]=per_motion_physics(phys,rows,b6,ui,cfg);sem[key]=semantic_metrics(eval_norm,rows,ref_emb,ev,glove,seed=seed)
     print('evaluated',key,flush=True)
    if key not in flatper:
     collected=[];done=flat_done.get(key,{})
     with flat_cache.open('a') as f:
      for i,(row,motion) in enumerate(zip(rows,phys)):
       if i in done:result=done[i]
       else:
        L=int(row['frames']);j=recover_from_ric(motion[:L].astype(np.float32));result=flatmod.source_stats(j,b6,ui,cfg,seed=734101+int(row['panel_index']),category=row.get('category','other'))
        f.write(json.dumps({'run_key':key,'motion_index':i,'metrics':result},separators=(',',':'))+'\n');f.flush()
       collected.append({'motion_id':row['motion_id'],'category':row.get('category','other'),**result})
       if (i+1)%16==0:print('flat geometry',key,i+1,'/',len(rows),flush=True)
     flatper[key]=collected
    runs.append({'model':model,'scale':scale,'seed':seed,'path':p.name,'n':len(rows)})
    (OUT/'per_motion_metrics.json.gz').write_bytes(gzip.compress(json.dumps(per,separators=(',',':'),allow_nan=False).encode(),compresslevel=6))
    (OUT/'semantic_metrics.json').write_text(json.dumps(sem,indent=2,allow_nan=False)+'\n')
    (OUT/'flat_geometry_per_motion.json.gz').write_bytes(gzip.compress(json.dumps(flatper,separators=(',',':'),allow_nan=False).encode(),compresslevel=6))
 # Use paired within-model CFG differences; first average the two noise seeds within each motion.
 report={'experiment':'CFG dose response; fixed 18 MAR passes, 50-step native DDPM','panel_size':len(rows),'motion_ids':[r['motion_id'] for r in rows],'seeds':list(SEEDS),'models':list(MODELS),'cfg_scales':list(SCALES),'device':torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu','physical_metrics':{},'flat_geometry_metrics':{},'semantic_metrics':{},'paired_cfg_vs_1':{},'motion_id_cluster_bootstrap':{'draws':4000,'cluster_key':'motion ID with leading M stripped; average paired seed deltas within motion'},'runtime_s':time.time()-t0}
 for m in MODELS:
  report['physical_metrics'][m]={};report['flat_geometry_metrics'][m]={};report['semantic_metrics'][m]={}
  for sc in SCALES:
   ks=[f'{m}|cfg{sc:g}|seed{s}' for s in SEEDS];rs=[per[k] for k in ks]
   report['physical_metrics'][m][str(sc)]={}
   for met in METRICS:
    vals=np.mean(np.array([[nested(r,met) for r in rr] for rr in rs],dtype=float),axis=0);report['physical_metrics'][m][str(sc)][met]=boot(rows,vals,seed=881+int(sc*10)+len(m))
   report['physical_metrics'][m][str(sc)]['near_plane_threshold_sensitivity']={}
   for th in ('5mm','10mm','20mm','40mm','60mm'):
    report['physical_metrics'][m][str(sc)]['near_plane_threshold_sensitivity'][th]={}
    for metric in ('coverage','horizontal_speed_mps','clearance_mm_median','penetration_gt5mm_fraction'):
     vals=[]
     for i in range(len(rows)):
      vv=[float(rr[i]['near_plane'][th][metric]) for rr in rs if rr[i]['near_plane'][th][metric] is not None]
      vals.append(float(np.mean(vv)) if vv else None)
     report['physical_metrics'][m][str(sc)]['near_plane_threshold_sensitivity'][th][metric]=boot(rows,vals,seed=1881+int(sc*10)+len(metric)+len(th))
   frows=[flatper[k] for k in ks];report['flat_geometry_metrics'][m][str(sc)]={}
   flatkeys=('flat_slide_given_flat_posterior','support_level_three_point_ground_probability.20','canonical_three_point_ground_probability.20','tolerance_metrics.20.S0.transition_count','tolerance_metrics.20.S1.transition_count','tolerance_metrics.20.S2.transition_count','tolerance_metrics.20.fraction_unconstrained_pad_displacement')
   for fk in flatkeys:
    vals=[]
    for i in range(len(rows)):
     vv=[]
     for fr in frows:
      cur=fr[i]
      vv.append(flat_nested(cur,fk))
     vals.append(float(np.mean(vv)))
    report['flat_geometry_metrics'][m][str(sc)][fk]=boot(rows,vals,seed=1381+int(sc*10)+len(fk))
   report['flat_geometry_metrics'][m][str(sc)]['by_activity']={}
   for cat in ('stationary','walking','running','jumping','dancing','deliberate_foot_lift'):
    report['flat_geometry_metrics'][m][str(sc)]['by_activity'][cat]={}
    for fk in ('flat_slide_given_flat_posterior','support_level_three_point_ground_probability.20','tolerance_metrics.20.fraction_unconstrained_pad_displacement'):
     vals=[]
     for i in range(len(rows)):
      vv=[]
      for fr in frows:
       cur=fr[i]
       vv.append(flat_nested(cur,fk))
      vals.append(float(np.mean(vv)))
     report['flat_geometry_metrics'][m][str(sc)]['by_activity'][cat][fk]=boot(rows,vals,seed=2381+int(sc*10)+len(fk),category=cat)
   semrows=[sem[k] for k in ks]
   report['semantic_metrics'][m][str(sc)]={}
   for metric in ('fid','matching_distance','clip_alignment','diversity'):
    report['semantic_metrics'][m][str(sc)][metric]={'seed_values':[float(x[metric]) for x in semrows],'mean':float(np.mean([x[metric] for x in semrows]))}
   report['semantic_metrics'][m][str(sc)]['r_precision_top1_top2_top3_mean']=np.mean([x['r_precision_top1_top2_top3'] for x in semrows],axis=0).tolist()
  report['paired_cfg_vs_1'][m]={}
  for sc in (0.,2.,3.,4.5):
   report['paired_cfg_vs_1'][m][str(sc)]={}
   for met in METRICS:
    va=np.mean(np.array([[nested(per[f'{m}|cfg{sc:g}|seed{s}'][i],met) for i in range(len(rows))] for s in SEEDS]),axis=0)
    vb=np.mean(np.array([[nested(per[f'{m}|cfg1|seed{s}'][i],met) for i in range(len(rows))] for s in SEEDS]),axis=0)
    report['paired_cfg_vs_1'][m][str(sc)][met]=boot(rows,va-vb,seed=281+int(sc*100)+len(m))
    report['paired_cfg_vs_1'][m][str(sc)].setdefault('by_activity',{}).setdefault(met,{})
    for cat in ('stationary','walking','running','jumping','dancing','deliberate_foot_lift'):
     report['paired_cfg_vs_1'][m][str(sc)]['by_activity'][met][cat]=boot(rows,va-vb,seed=1281+int(sc*100)+len(m)+len(met),category=cat)
   report['paired_cfg_vs_1'][m][str(sc)]['flat_geometry_metrics']={}
   for fk in ('flat_slide_given_flat_posterior','support_level_three_point_ground_probability.20','tolerance_metrics.20.fraction_unconstrained_pad_displacement'):
    va=[];vb=[]
    for i in range(len(rows)):
     a=[];b=[]
     for s in SEEDS:
      for fr,ls in ((flatper[f'{m}|cfg{sc:g}|seed{s}'],a),(flatper[f'{m}|cfg1|seed{s}'],b)):
       cur=fr[i]
       ls.append(flat_nested(cur,fk))
     va.append(float(np.mean(a)));vb.append(float(np.mean(b)))
    report['paired_cfg_vs_1'][m][str(sc)]['flat_geometry_metrics'][fk]=boot(rows,np.asarray(va)-np.asarray(vb),seed=3281+int(sc*100)+len(fk))
 (OUT/'cfg_origin_dose_response.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 print('saved',OUT/'cfg_origin_dose_response.json',flush=True)
if __name__=='__main__':main()
