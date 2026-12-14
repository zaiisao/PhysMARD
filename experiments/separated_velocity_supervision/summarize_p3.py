#!/usr/bin/env python3
"""Paired source-cluster contrasts for the small P3 native generation screen."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
METRICS=['clip_alignment','root_travel_m','root_speed_mean_m_s','mean_joint_speed_m_s','mean_joint_acceleration_m_s2',
'near_ground_foot_speed_m_s','near_ground_foot_fraction','near_ground_lag4_displacement_m','swing_foot_speed_m_s',
'swing_foot_fraction','ground_penetration_depth_m','foot_high_frequency_acceleration_rms_m_s2','pose_amplitude_m',
'bone_length_temporal_variation_m','b6_contact_frame_coverage','b6_sticking_episodes','b6_sticking_transitions',
'b6_sticking_speed_m_s','b6_sticking_nll_nats']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--seed',type=int,default=97731);a=ap.parse_args()
 rows=list(csv.DictReader(a.input.open()));rng=np.random.default_rng(a.seed);by={(r['variant'],r['motion_index'],r['seed'],r['mar'],r['cfg']):r for r in rows};out=[]
 variants=sorted({r['variant'] for r in rows});splits=sorted({r['split'] for r in rows})
 for split in splits:
  for cand in variants:
   if cand=='A_native_adamw':continue
   for mar in sorted({int(r['mar']) for r in rows}):
    for cfg in sorted({float(r['cfg']) for r in rows}):
     for metric in METRICS:
      per=defaultdict(list)
      for r in rows:
       if r['split']!=split or r['variant']!=cand or int(r['mar'])!=mar or float(r['cfg'])!=cfg:continue
       ref=by.get(('A_native_adamw',r['motion_index'],r['seed'],r['mar'],r['cfg']))
       if ref is None:continue
       try:per[r['source_cluster']].append(float(r[metric])-float(ref[metric]))
       except (KeyError,ValueError):continue
      vals=np.asarray([np.mean(v) for v in per.values() if v],dtype=float)
      if len(vals):
       draws=rng.integers(0,len(vals),size=(a.bootstrap,len(vals)));b=vals[draws].mean(1);s={'mean':float(vals.mean()),'ci95':[float(np.quantile(b,.025)),float(np.quantile(b,.975))],'clusters':int(len(vals))}
      else:s={'mean':None,'ci95':[None,None],'clusters':0}
      out.append({'split':split,'candidate':cand,'reference':'A_native_adamw','mar':mar,'cfg':cfg,'metric':metric,'difference':'candidate minus native-only update','paired_cluster_bootstrap':s})
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'input':str(a.input),'bootstrap_replicates':a.bootstrap,'seed':a.seed,'comparisons':out},indent=2)+'\n')
 with (a.out.parent/'paired_contrasts.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['split','candidate','mar','cfg','metric','mean','ci95_lower','ci95_upper','clusters'],lineterminator='\n');w.writeheader()
  for x in out:
   s=x['paired_cluster_bootstrap'];w.writerow({'split':x['split'],'candidate':x['candidate'],'mar':x['mar'],'cfg':x['cfg'],'metric':x['metric'],'mean':s['mean'],'ci95_lower':s['ci95'][0],'ci95_upper':s['ci95'][1],'clusters':s['clusters']})
 print(json.dumps({'rows':len(rows),'contrasts':len(out),'out':str(a.out)},indent=2))
if __name__=='__main__':main()
