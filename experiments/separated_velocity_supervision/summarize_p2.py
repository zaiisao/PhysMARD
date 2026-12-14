#!/usr/bin/env python3
"""Paired source-cluster summaries for reversible P2 parameter updates."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

METRICS=['native_epsilon_mse','root_horizontal_velocity_rmse_m_s','root_relative_foot_velocity_rmse_m_s',
'world_foot_velocity_rmse_m_s','nonfoot_joint_velocity_rmse_m_s','whole_joint_position_rmse_m',
'world_joint_acceleration_rmse_m_s2','root_heading_mae_rad','near_ground_foot_speed_m_s',
'ground_penetration_depth_m','root_travel_m','swing_foot_speed_m_s','pose_amplitude_m',
'foot_high_frequency_acceleration_rms_m_s2','near_ground_lag4_displacement_m','bone_length_error_rmse_m',
'bone_temporal_variation_m','incremental_root_position_rmse_m','incremental_relative_foot_velocity_rms_m_s',
'incremental_world_foot_velocity_rms_m_s','incremental_noncontact_position_rmse_m','incremental_latent_rmse',
'b6_fixed_reference_sticking_nll_nats']
KEY=['condition','motion_index']

def read(path):
 with path.open() as f:return list(csv.DictReader(f))
def boot(values,ids,rng,n=2000):
 # values are one paired mean per source-motion cluster.
 x=np.asarray(values,dtype=float);ok=np.isfinite(x);x=x[ok]
 if not len(x):return {'mean':None,'ci95':[None,None],'clusters':0}
 idx=rng.integers(0,len(x),size=(n,len(x)));m=x[idx].mean(1)
 return {'mean':float(x.mean()),'ci95':[float(np.quantile(m,.025)),float(np.quantile(m,.975))],'clusters':len(x)}
def contrasts(left,right,by,rows,split,metric,rng,nboot):
 # Pair exact conditions and motions, average conditions within source cluster before bootstrap.
 l={(r['condition'],r['motion_index']):r for r in rows if r['method']==left and r['split']==split}
 rmap={(r['condition'],r['motion_index']):r for r in rows if r['method']==right and r['split']==split}
 per=defaultdict(list)
 for k,x in l.items():
  y=rmap.get(k)
  if y is None:continue
  try:per[x['source_cluster']].append(float(x[metric])-float(y[metric]))
  except (ValueError,KeyError):continue
 cs=sorted(c for c in per if per[c]);vals=[float(np.mean(per[c])) for c in cs]
 return boot(vals,cs,rng,nboot),len(per)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--seed',type=int,default=51217);a=ap.parse_args()
 rows=read(a.input);methods=sorted({r['method'] for r in rows});splits=sorted({r['split'] for r in rows});rng=np.random.default_rng(a.seed)
 tables=[]
 for split in splits:
  for candidate in methods:
   if candidate=='D0_native_adamw':continue
   for metric in METRICS:
    if metric.startswith('incremental_'):continue
    if metric not in rows[0]:continue
    stat,n=contrasts(candidate,'D0_native_adamw',None,rows,split,metric,rng,a.bootstrap)
    tables.append({'split':split,'candidate':candidate,'reference':'D0_native_adamw','metric':metric,'difference':'candidate minus native-only update','paired_cluster_bootstrap':stat,'matched_motion_conditions':n})
 # The prespecified primary arm comparisons, separately for actual combined and matched incremental updates.
 primary=[]
 for split in splits:
  for candidate,reference in [('E_root_plus_relative_foot_actual_combined_adamw','B_world_foot_actual_combined_adamw'),
                              ('F_hybrid_foot_actual_combined_adamw','B_world_foot_actual_combined_adamw'),
                              ('E_root_plus_relative_foot_matched_incremental_norm','B_world_foot_matched_incremental_norm'),
                              ('F_hybrid_foot_matched_incremental_norm','B_world_foot_matched_incremental_norm')]:
   if candidate not in methods or reference not in methods:continue
   for metric in METRICS:
    if metric not in rows[0]:continue
    stat,n=contrasts(candidate,reference,None,rows,split,metric,rng,a.bootstrap)
    primary.append({'split':split,'candidate':candidate,'reference':reference,'metric':metric,'difference':'candidate minus world-only update','paired_cluster_bootstrap':stat,'matched_motion_conditions':n})
 a.out.parent.mkdir(parents=True,exist_ok=True)
 (a.out/'paired_summary.json').write_text(json.dumps({'input':str(a.input),'rows':len(rows),'methods':methods,'bootstrap_replicates':a.bootstrap,'seed':a.seed,'candidate_vs_D0':tables,'primary_EF_vs_B':primary},indent=2)+'\n')
 with (a.out/'paired_contrasts.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['split','candidate','reference','metric','mean','ci95_lower','ci95_upper','clusters','matched_motion_conditions'],lineterminator='\n');w.writeheader()
  for x in tables+primary:
   s=x['paired_cluster_bootstrap'];w.writerow({'split':x['split'],'candidate':x['candidate'],'reference':x['reference'],'metric':x['metric'],'mean':s['mean'],'ci95_lower':s['ci95'][0],'ci95_upper':s['ci95'][1],'clusters':s['clusters'],'matched_motion_conditions':x['matched_motion_conditions']})
 print(json.dumps({'rows':len(rows),'methods':len(methods),'comparisons':len(tables)+len(primary),'out':str(a.out)},indent=2))
if __name__=='__main__':main()
