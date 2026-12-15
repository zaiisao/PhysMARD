#!/usr/bin/env python3
"""Source-motion cluster bootstrap summaries for coordinate oracle gates."""
from pathlib import Path
import numpy as np,pandas as pd,json
ROOT=Path(__file__).resolve().parent; RES=ROOT/'results/oracle_support_ik';RNG=np.random.default_rng(20261219)
def ci(x,nboot=10000):
 x=np.asarray(x,float);x=x[np.isfinite(x)]
 if not len(x):return [float('nan')]*3
 b=np.array([x[RNG.integers(0,len(x),len(x))].mean() for _ in range(nboot)])
 return [float(x.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975))]
out=[]
for name,plancol in [('smooth_projection','plan'),('smooth_projection_rho200','plan')]:
 d=pd.read_csv(RES/name/'per_motion.csv')
 for group,g in [('all',d)]+list(d.groupby(plancol)):
  metrics=['support_speed_before_mps','support_speed_after_mps','support_speed_reduction_fraction','free_speed_abs_change_mps','p95_correction_velocity_mps','mean_endpoint_correction_m','reachability_alpha_left','reachability_alpha_right']
  cl=g.groupby('motion_id')[metrics].mean()
  for m in metrics:
   v,lo,hi=ci(cl[m]);out.append({'experiment':name,'stratum':group,'metric':m,'n_source_clusters':len(cl),'mean':v,'ci95_low':lo,'ci95_high':hi})
for route in ['recorded_gt','frozen_ae_roundtrip','GT_plus_local_3cm_slip']:
 d=pd.read_csv(RES/'gt_ae'/'per_motion.csv');g=d[d.route==route].groupby('source_id').mean(numeric_only=True)
 for m in ['support_speed_before_mps','support_speed_after_mps','relative_reduction','posterior_mean_stick']:
  v,lo,hi=ci(g[m]);out.append({'experiment':'gt_ae','stratum':route,'metric':m,'n_source_clusters':len(g),'mean':v,'ci95_low':lo,'ci95_high':hi})
for exp in ['latent_projection_smooth','latent_projection_preserving']:
 d=pd.read_csv(RES/exp/'per_motion.csv')
 metrics=['fixed_support_speed_ae_base','fixed_support_speed_coordinate_teacher','fixed_support_speed_ae_encoded_teacher','fixed_support_speed_latent_fit','latent_fit_reduction_fraction','ae_encoded_teacher_root_rmse_m','ae_encoded_teacher_noncontact_rmse_m','ae_encoded_teacher_max_bone_change_m','root_rmse_change_m','noncontact_rmse_change_m','max_bone_length_change_vs_ae_base_m']
 for mode,g in d.groupby('init_mode'):
  cl=g.groupby('motion_id')[metrics].mean()
  for m in metrics:
   v,lo,hi=ci(cl[m]);out.append({'experiment':exp,'stratum':mode,'metric':m,'n_source_clusters':len(cl),'mean':v,'ci95_low':lo,'ci95_high':hi})
pd.DataFrame(out).to_csv(RES/'cluster_bootstrap_summary.csv',index=False)
print(pd.DataFrame(out).to_string(index=False))
