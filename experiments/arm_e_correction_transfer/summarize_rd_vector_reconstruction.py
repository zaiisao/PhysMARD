#!/usr/bin/env python3
"""Paired milestone summaries for vector-level RD reconstruction decomposition."""
import argparse,json,shutil
from pathlib import Path
import numpy as np,pandas as pd

def cluster_delta_many(a,b,metrics,reps=10000,seed=733):
 cols=['motion_index','motion_id']+metrics
 x=a[cols].merge(b[cols],on=['motion_index','motion_id'],suffixes=('_rd','_init'),validate='one_to_one')
 delta=np.stack([x[f'{m}_rd'].to_numpy()-x[f'{m}_init'].to_numpy() for m in metrics],axis=1)
 groups=x.motion_id.to_numpy();ids=np.unique(groups)
 cluster=np.stack([np.nanmean(delta[groups==k],axis=0) for k in ids])
 rng=np.random.default_rng(seed);ix=rng.integers(0,len(ids),size=(reps,len(ids)))
 boots=np.nanmean(cluster[ix],axis=1)
 means=np.nanmean(cluster,axis=0);lo,hi=np.nanquantile(boots,[.025,.975],axis=0)
 return {m:{'mean_rd_minus_init':float(mu),'ci95':[float(l),float(h)],'n_motion_rows':int(len(x)),'n_source_ids':int(len(ids))} for m,mu,l,h in zip(metrics,means,lo,hi)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/rd_reconstruction32'));p.add_argument('--output',type=Path,default=Path('experiments/arm_e_correction_transfer/results/rd_vector_reconstruction32'));a=p.parse_args()
 steps=['000000','000300','001000','003000','010000'];modes=['t0_partial','t0_all','t24_partial','t24_all'];weights=['mardm','ema_mardm']
 metrics=['b6_fixed_reference_sticking_nll_nats','root_position_error_energy_m2','relative_world_foot_position_error_energy_m2','world_foot_position_error_energy_m2','root_relative_position_cross_term_m2','local_foot_position_error_energy_m2','heading_component_position_error_energy_m2','local_heading_interaction_position_energy_m2','root_velocity_error_energy_m2_s2','relative_world_foot_velocity_error_energy_m2_s2','world_foot_velocity_error_energy_m2_s2','root_relative_velocity_cross_term_m2_s2','local_foot_velocity_error_energy_m2_s2','heading_component_velocity_error_energy_m2_s2','local_component_velocity_error_energy_m2_s2','interaction_velocity_error_energy_m2_s2','relative_velocity_limb_heading_cross_energy_m2_s2','root_relative_local_foot_position_rmse_m','root_relative_local_foot_velocity_rmse_m_s','heading_only_foot_position_rmse_m','heading_only_foot_velocity_rmse_m_s','root_heading_mae_rad','root_heading_velocity_rmse_rad_s','root_relative_foot_position_rmse_m','foot_velocity_rmse_m_s','root_velocity_rmse_m_s','joint_velocity_rmse_m_s']
 a.output.mkdir(parents=True,exist_ok=True); loaded={};summ={'panel':32,'bootstrap_unit':'source motion_id, paired by motion_index','settings':{},'conditions':{}}
 for st in steps:
  for w in weights:
   key=f'{st}_{w}';loaded[key]={}
   for mode in modes:
    src=a.source/f'step{st}'/f'{w}_{mode}_per_motion.csv';d=pd.read_csv(src);loaded[key][mode]=d
    out=a.output/f'{key}_{mode}_per_motion.csv';shutil.copyfile(src,out)
    summ['conditions'][key+'_'+mode]={'mean':{},'vs_step0_same_weight':{}}
    for m in metrics:summ['conditions'][key+'_'+mode]['mean'][m]=float(d[m].mean())
    base_weight='ema_mardm' if st=='000000' else w
    base=loaded[f'000000_{base_weight}'][mode] if f'000000_{base_weight}' in loaded else pd.read_csv(a.source/'step000000'/f'{base_weight}_{mode}_per_motion.csv')
    summ['conditions'][key+'_'+mode]['vs_step0_same_weight']=cluster_delta_many(d,base,metrics,seed=733+int(st)+len(mode))
    worsened=int((d.root_relative_foot_position_rmse_m>base.root_relative_foot_position_rmse_m).sum())
    summ['conditions'][key+'_'+mode]['root_relative_foot_worsened_count_vs_init']=worsened
    summ['conditions'][key+'_'+mode]['n_motions']=int(len(d))
 (a.output/'summary.json').write_text(json.dumps(summ,indent=2,allow_nan=True)+'\n')
 print(a.output)
if __name__=='__main__':main()
