#!/usr/bin/env python3
"""Paired A/B/C generation contrasts with source-motion-cluster bootstrap CIs."""
import argparse,csv,json
from pathlib import Path
import numpy as np

METRICS=('fixed_stick_speed_mps','fixed_contact_height_abs_m','fixed_air_height_m','fixed_air_speed_mps',
 'interval_left_ball_speed_mps','interval_left_clearance_m','root_path_m','root_vertical_range_m','pose_rms_m',
 'pose_temporal_rms_m','near_floor_speed_mps','near_floor_fraction','joint_penetration_gt1mm',
 'joint_penetration_max_m','airborne_fraction','clip_alignment','matching_distance','root_velocity_energy','relative_foot_velocity_energy','world_foot_velocity_energy','root_relative_velocity_cross_term','root_relative_velocity_cosine','root_foot_cancellation_efficiency','fixed_sticking_transitions')

def rows_read(p):
 with open(p,newline='') as f: rr=list(csv.DictReader(f))
 out=[]
 for r in rr:
  for k,v in list(r.items()):
   if k in ('panel_index','seed','step'):r[k]=int(v)
   else:
    try:r[k]=float(v)
    except (ValueError,TypeError):pass
  out.append(r)
 return out

def cluster_summary(values,seed=20261215,reps=5000):
 # values are one paired, seed-averaged number per source-motion cluster.
 x=np.asarray(values,dtype=float);x=x[np.isfinite(x)]
 if not len(x):return {'mean':None,'ci95':[None,None],'n_source_clusters':0}
 rng=np.random.default_rng(seed);means=np.mean(x[rng.integers(0,len(x),(reps,len(x)))],axis=1) if len(x)>1 else np.repeat(x[0],reps)
 return {'mean':float(x.mean()),'median':float(np.median(x)),
         'ci95':[float(np.quantile(means,.025)),float(np.quantile(means,.975))],
         'positive_cluster_fraction':float((x>0).mean()),'n_source_clusters':len(x)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--inputs',nargs='+',required=True);p.add_argument('--output',required=True)
 p.add_argument('--panel',default='private/experiments/recovery_closeout_20261203/dev_panel_256.json');a=p.parse_args()
 panel=json.loads(Path(a.panel).read_text())['items'];rr=sum((rows_read(x) for x in a.inputs),[])
 cell={(r['arm'],r['variant'],r['panel_index'],r['seed'],r['plan']):r for r in rr}
 clusters={i:str(panel[i].get('motion_key',panel[i].get('motion_id',i))) for i in set(r['panel_index'] for r in rr)}
 arms=sorted(set((r['arm'],r['variant']) for r in rr));seeds=sorted(set(r['seed'] for r in rr));motions=sorted(clusters)
 out={'status':'paired_screening','n_records':len(rr),'n_motion_ids':len(motions),'n_source_clusters':len(set(clusters.values())),
      'n_seeds':len(seeds),'arms':arms,'cluster_bootstrap_replicates':5000,'cluster_key':'motion_key from development panel',
      'natural_plan_summaries':[],'plan_contrasts':[],'paired_arm_differences':[]}
 for arm,var in arms:
  for metric in METRICS:
   vals=[]
   for i in motions:
    v=[cell[(arm,var,i,s,'natural')][metric] for s in seeds if (arm,var,i,s,'natural') in cell and metric in cell[(arm,var,i,s,'natural')]]
    if v: vals.append((clusters[i],float(np.mean(v))))
   if vals:
    by={}
    for cl,v in vals:by.setdefault(cl,[]).append(v)
    out['natural_plan_summaries'].append({'arm':arm,'variant':var,'metric':metric,
      **cluster_summary([np.mean(v) for v in by.values()])})
  for name,hi,lo,metric in [('slide_minus_stick','slide','stick','interval_left_ball_speed_mps'),
                              ('air_minus_stick','air','stick','interval_left_clearance_m')]:
   vals=[]
   for i in motions:
    dif=[]
    for s in seeds:
     x=cell.get((arm,var,i,s,hi));y=cell.get((arm,var,i,s,lo))
     if x and y and metric in x and metric in y:dif.append(x[metric]-y[metric])
    if dif:vals.append((clusters[i],float(np.mean(dif))))
   by={}
   for cl,v in vals:by.setdefault(cl,[]).append(v)
   if by:out['plan_contrasts'].append({'arm':arm,'variant':var,'contrast':name,'metric':metric,
      **cluster_summary([np.mean(v) for v in by.values()])})
 for av,bv in [('B','A'),('C','A'),('C','B')]:
  vars_common=sorted(set(v for x,v in arms if x==av)&set(v for x,v in arms if x==bv))
  for var in vars_common:
   for metric in METRICS:
    vals=[]
    for i in motions:
     dif=[]
     for s in seeds:
      x=cell.get((av,var,i,s,'natural'));y=cell.get((bv,var,i,s,'natural'))
      if x and y and metric in x and metric in y:dif.append(x[metric]-y[metric])
     if dif:vals.append((clusters[i],float(np.mean(dif))))
    by={}
    for cl,v in vals:by.setdefault(cl,[]).append(v)
    if by:out['paired_arm_differences'].append({'contrast':f'{av}-{bv}','variant':var,'metric':metric,
       **cluster_summary([np.mean(v) for v in by.values()])})
 Path(a.output).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(json.dumps({k:out[k] for k in ('n_records','n_motion_ids','n_source_clusters','n_seeds')},indent=2))
if __name__=='__main__':main()
