#!/usr/bin/env python3
"""Reproduce RD position error-energy/cross-term decomposition from committed CSVs."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

CONDS=['t0_partial','t0_all','t24_partial','t24_all']

def load(root, checkpoint, cond):
    return pd.read_csv(root/f'reconstruction_{checkpoint}_{cond}_per_motion.csv')

def energy(frame):
    out=frame[['motion_id','motion_index','seed']].copy()
    out['root_mm2']=frame.root_position_rmse_m**2*1e6
    out['relative_foot_mm2']=frame.root_relative_foot_position_rmse_m**2*1e6
    out['world_foot_mm2']=frame.foot_position_rmse_m**2*1e6
    out['cross_mm2']=out.world_foot_mm2-out.root_mm2-out.relative_foot_mm2
    return out

def bootstrap(a,b,metric,reps=10000,seed=40621):
    x=a[['motion_id','motion_index',metric]].merge(b[['motion_id','motion_index',metric]],on=['motion_id','motion_index'],suffixes=('_rd','_init'),validate='one_to_one')
    d=x[f'{metric}_rd'].to_numpy()-x[f'{metric}_init'].to_numpy()
    ids=x.motion_id.to_numpy(); uniq=np.unique(ids); grouped={u:d[ids==u] for u in uniq}
    rng=np.random.default_rng(seed); boots=np.empty(reps)
    for i in range(reps):
        samp=rng.choice(uniq,len(uniq),replace=True)
        boots[i]=np.mean(np.concatenate([grouped[u] for u in samp]))
    return {'rd_minus_init_mean':float(d.mean()),'ci95':np.quantile(boots,[.025,.975]).tolist(),'n':len(d),'clusters':len(uniq)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('experiments/root_detached_physical_supervision/results/final_10000'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    records={}
    names={'init_ema':'init_ema','final_raw':'final_raw','final_ema':'final_ema'}
    for cond in CONDS:
        base=load(a.input,'init_ema',cond)
        records[cond]={}
        for arm in ['final_raw','final_ema']:
            rd=load(a.input,arm,cond)
            e0,er=energy(base),energy(rd)
            means={k:float(er[k].mean()) for k in ['root_mm2','relative_foot_mm2','cross_mm2','world_foot_mm2']}
            means_init={k:float(e0[k].mean()) for k in means}
            contrasts={k:bootstrap(er,e0,k) for k in means}
            foot_a=base.root_relative_foot_position_rmse_m.to_numpy();foot_b=rd.root_relative_foot_position_rmse_m.to_numpy()
            records[cond][arm]={
                'init_energy_means_mm2':means_init,'rd_energy_means_mm2':means,
                'energy_contrasts_mm2':contrasts,
                'root_relative_foot_rmse_worse_count':int(np.sum(foot_b>foot_a)),
                'root_relative_foot_rmse_equal_count':int(np.sum(foot_b==foot_a)),
                'root_relative_foot_rmse_better_count':int(np.sum(foot_b<foot_a)),
                'scalar_velocity_rmse_init_means_m_s':{
                    'root':float(base.root_velocity_rmse_m_s.mean()),'foot':float(base.foot_velocity_rmse_m_s.mean()),'joint':float(base.joint_velocity_rmse_m_s.mean())},
                'scalar_velocity_rmse_rd_means_m_s':{
                    'root':float(rd.root_velocity_rmse_m_s.mean()),'foot':float(rd.foot_velocity_rmse_m_s.mean()),'joint':float(rd.joint_velocity_rmse_m_s.mean())},
                'velocity_residual_decomposition_available':False,
                'n_motions':int(len(base)),
            }
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(records,indent=2)+'\n')
    print(a.output)
if __name__=='__main__':main()
