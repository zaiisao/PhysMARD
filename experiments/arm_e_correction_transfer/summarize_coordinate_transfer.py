#!/usr/bin/env python3
"""Add fixed-path B6 NLL and paired summaries to coordinate/A.E. transfer probe."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch,sticking_velocity_nll

def boot(x,seed=5821,reps=10000):
 x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
 if not len(x):return {'mean':None,'ci95':[None,None],'n':0}
 rng=np.random.default_rng(seed);b=x[rng.integers(0,len(x),(reps,len(x)))].mean(1)
 return {'mean':float(x.mean()),'median':float(np.median(x)),'ci95':np.quantile(b,[.025,.975]).tolist(),'n':int(len(x))}

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/coordinate_transfer'));p.add_argument('--output',type=Path,default=Path('experiments/arm_e_correction_transfer/results/coordinate_transfer'));a=p.parse_args()
 frame=pd.read_csv(a.source/'coordinate_transfer_per_motion.csv');arr=np.load(a.source/'coordinate_transfer_arrays.npz',allow_pickle=False)
 lens=arr['lengths'];conditions=['B0','B1_coord25','B2_ae_B0','B3_ae_B1'];outrows=[]
 for i,n in enumerate(lens):
  n=int(n);sup={'geometry':arr['geometry'][i].reshape(12),'contact_states':arr['contact_states'][i,:,:n],'support_heights':arr['support_heights'][i,:,:n]}
  row={'panel_index':int(arr['panel_indices'][i]),'motion_id':str(arr['motion_ids'][i]),'category':str(arr['categories'][i]),'split':str(arr['split'][i]),'length':n}
  for cond,key in zip(conditions,['B0_joints','B1_coord25_joints','B2_ae_B0_joints','B3_ae_B1_joints']):
   f=arr[key][i,:n];j=torch.as_tensor(f)
   nll,cov=sticking_velocity_nll(j,sup,n)
   row[f'{cond}_fixed_B6_nll_nats']=float(nll)
   row[f'{cond}_fixed_B6_episodes']=cov['episodes'];row[f'{cond}_fixed_B6_transitions']=cov['transitions']
  outrows.append(row)
 b6=pd.DataFrame(outrows);merged=frame.merge(b6,on=['panel_index','motion_id','category','split','length'],how='left',validate='many_to_one')
 a.output.mkdir(parents=True,exist_ok=True);merged.to_csv(a.output/'coordinate_transfer_per_motion.csv',index=False)
 comps={}
 for target,g in merged.groupby('target_reduction_fraction'):
  comps[str(target)]={}
  for split,h in g.groupby('split'):
   valid=h[np.isfinite(h.AE_correction_retention_rho)]
   entry={'n_selected':int(len(h)),'n_with_fixed_sticking_transitions':int(h.B0_fixed_B6_transitions.gt(0).sum()),'direct_target_met':int(h.direct_target_met.sum())}
   for metric in ['AE_correction_retention_rho','B0_contact_speed_m_s','B1_contact_speed_m_s','B2_AE_B0_contact_speed_m_s','B3_AE_B1_contact_speed_m_s','B0_root_position_rmse_m','B1_root_position_rmse_m','B2_root_position_rmse_m','B3_root_position_rmse_m','B0_noncontact_body_displacement_rmse_m','B1_noncontact_body_displacement_rmse_m','B2_noncontact_body_displacement_rmse_m','B3_noncontact_body_displacement_rmse_m','B1_thigh_knee_displacement_rmse_m','B1_bone_length_change_rms_m','B1_bone_length_change_max_m','B0_bone_length_change_max_m','B1_support_floor_penetration_mean_m','B0_support_floor_penetration_mean_m','B1_fixed_contact_height_abs_mean_m','B0_fixed_contact_height_abs_mean_m','B0_air_state_foot_speed_m_s_mean','B1_air_state_foot_speed_m_s_mean','B2_air_state_foot_speed_m_s_mean','B3_air_state_foot_speed_m_s_mean','B3_vs_B2_root_position_rmse_m','B3_vs_B2_noncontact_body_displacement_rmse_m','B3_vs_B2_bone_length_change_rms_m','B3_vs_B2_bone_length_change_max_m','B3_vs_B2_fixed_contact_height_abs_mean_m','B3_vs_B2_air_state_foot_speed_m_s_mean']:
    if metric in h:entry[metric]=boot(h[metric].to_numpy())
   comps[str(target)][split]=entry
 summary={'method':'Arm-E-style reconstruction: direct output-coordinate gradient descent on fixed-reference B6 support-point velocity RMS; no exact original Arm E artifact found','retention_definition':'(S(B2)-S(B3))/(S(B0)-S(B1)); B0 recorded, B1 direct coordinate correction, B2 AE encode/decode B0, B3 AE encode/decode B1','splits':'24 calibration / 8 held-out selected by category; one selected motion had no coherent sticking transitions and is excluded from speed/retention summaries','comparisons':comps,'fixed_path_nll_25_target':{split:{metric:boot(h[metric].to_numpy()) for metric in ['B0_fixed_B6_nll_nats','B1_coord25_fixed_B6_nll_nats','B2_ae_B0_fixed_B6_nll_nats','B3_ae_B1_fixed_B6_nll_nats']} for split,h in merged[merged.target_reduction_fraction==.25].groupby('split')},'fixed_B6_geometry':'one posterior geometry and sampled coherent support-state/height path from each original reference; held fixed for B0-B3','array_archive':str(a.source/'coordinate_transfer_arrays.npz')}
 (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
