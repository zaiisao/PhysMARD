#!/usr/bin/env python3
"""Paired source-cluster summaries for P1 decoder corrections."""
import argparse,csv,json,gzip
from collections import defaultdict
from pathlib import Path
import numpy as np

METRICS=['root_horizontal_velocity_rmse_m_s','root_relative_foot_velocity_rmse_m_s',
         'world_foot_velocity_rmse_m_s','nonfoot_joint_velocity_rmse_m_s',
         'whole_joint_position_rmse_m','world_joint_acceleration_rmse_m_s2',
         'near_ground_foot_speed_m_s','ground_penetration_depth_m','root_travel_m',
         'swing_foot_speed_m_s','pose_amplitude_m','foot_high_frequency_acceleration_rms_m_s2',
         'near_ground_lag4_displacement_m','bone_length_error_rmse_m','bone_temporal_variation_m',
         'root_error_energy_m2_s2','relative_foot_error_energy_m2_s2','world_foot_error_energy_m2_s2',
         'error_cross_term_m2_s2','error_alignment','actual_movement_cancellation_efficiency']

def cluster_boot(values, clusters, seed, nboot=2000):
    # values already averaged within a source cluster.
    x=np.asarray(values,dtype=float); ok=np.isfinite(x); x=x[ok]
    if len(x)==0:return {'mean':None,'ci95':[None,None],'clusters':0}
    rng=np.random.default_rng(seed); means=np.empty(nboot)
    for i in range(nboot): means[i]=rng.choice(x,size=len(x),replace=True).mean()
    return {'mean':float(x.mean()),'ci95':[float(np.quantile(means,.025)),float(np.quantile(means,.975))],
            'clusters':int(len(x))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--bootstrap',type=int,default=2000);a=ap.parse_args()
    rows=list(csv.DictReader(gzip.open(a.input,'rt') if a.input.suffix=='.gz' else a.input.open()))
    def key(r):return (r['motion_index'],r['mask_mode'],r['timestep'],r['replication_index'],r['budget_fraction'])
    # Exact matching check and index by objective, condition.
    by={}
    for r in rows:
        if r['timestep']=='49':continue
        by[(r['objective'],key(r))]=r
    comparisons=[]
    split_types=sorted(set(r['split'] for r in rows))
    contrasts=[('B_world_foot','A_uncorrected'),('C_root','A_uncorrected'),('D_relative_foot','A_uncorrected'),
               ('E_root_plus_relative_foot','A_uncorrected'),('F_hybrid_foot','A_uncorrected'),
               ('G_root_plus_all_relative','A_uncorrected'),('H_root_all_relative_all_world','A_uncorrected'),
               ('B_gaussian','A_uncorrected'),('E_gaussian','A_uncorrected'),('F_gaussian','A_uncorrected'),
               ('E_gaussian','B_gaussian'),('F_gaussian','B_gaussian'),
               ('E_root_plus_relative_foot','B_world_foot'),('F_hybrid_foot','B_world_foot'),
               ('F_hybrid_foot','E_root_plus_relative_foot')]
    for split in split_types:
      for budget in sorted({r['budget_fraction'] for r in rows if r['timestep']!='49' and r['objective'] not in ('A_uncorrected',)}):
       for left,right in contrasts:
        # Average repeated conditions within motion before cluster bootstrap.
        motion_values=defaultdict(lambda:defaultdict(list)); cluster_by_motion={}
        for r in rows:
         if r['timestep']=='49' or r['split']!=split or r['objective']!=left or r['budget_fraction']!=budget:continue
         other_key=key(r)
         if right=='A_uncorrected': other_key=(r['motion_index'],r['mask_mode'],r['timestep'],r['replication_index'],'0.0')
         other=by.get((right,other_key))
         if other is None:continue
         motion=r['motion_index'];cluster_by_motion[motion]=r['source_cluster']
         for m in METRICS:
          try:v=float(r[m])-float(other[m])
          except (ValueError,KeyError):continue
          motion_values[m][motion].append(v)
        for metric,permotion in motion_values.items():
         percluster=defaultdict(list)
         for motion,vals in permotion.items():percluster[cluster_by_motion[motion]].append(float(np.nanmean(vals)))
         stats=cluster_boot([np.nanmean(v) for v in percluster.values()],list(percluster),
                            seed=1771+int(float(budget)*10000)+sum(map(ord,left+right+metric+split)),nboot=a.bootstrap)
         comparisons.append({'split':split,'budget_fraction':float(budget),'left_objective':left,'right_objective':right,
                             'metric':metric,'difference_units':'left minus right','paired_cluster_bootstrap':stats})
    # Finite-difference integrity checks from saved metric identity and budgets.
    max_identity=max(abs(float(r['decomposition_identity_residual'])) for r in rows if r.get('decomposition_identity_residual','') not in ('','nan'))
    summary={'input':str(a.input),'rows':len(rows),'bootstrap_replicates':a.bootstrap,
             'mean_tables':comparisons,'checks':{'max_error_energy_decomposition_residual_m2_s2':max_identity}}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'rows':len(rows),'comparisons':len(comparisons),'max_identity_residual':max_identity,'out':str(a.out)},indent=2))
if __name__=='__main__':main()
