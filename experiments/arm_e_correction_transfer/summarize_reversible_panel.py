#!/usr/bin/env python3
"""Pair actual reversible AdamW responses against D0 for each source motion."""
import json,glob
from pathlib import Path
import numpy as np,pandas as pd

def boot(x,seed=503,reps=10000):
 x=np.asarray(x,float);r=np.random.default_rng(seed);b=x[r.integers(0,len(x),(reps,len(x)))].mean(1);return {'mean':float(x.mean()),'median':float(np.median(x)),'ci95_motion_bootstrap':np.quantile(b,[.025,.975]).tolist(),'n_motions':len(x)}
def main():
 root=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/reversible_panel');out=Path('experiments/arm_e_correction_transfer/results/reversible_panel');out.mkdir(parents=True,exist_ok=True);files=glob.glob(str(root/'*'/'reversible_parameter_update.json'))
 # Add the first calibration and held-out trials to the expanded panel.
 files += ['/disk4/jaehoon/MARDM/arm_e_correction_transfer/reversible_update/calibration_scale_1_verified/reversible_parameter_update.json','/disk4/jaehoon/MARDM/arm_e_correction_transfer/reversible_update/heldout_scale_1_verified/reversible_parameter_update.json']
 rows=[]
 for f in files:
  x=json.load(open(f));d={r['method']:r for r in x['results']};base=d['D0_native'];identity={'motion_id':base['motion_id'],'split':x.get('split','unknown'),'array_index':x.get('array_index',base['panel_index']),'panel_index':base['panel_index'],'update_scale':x['update_scale'],'restoration_verified':all(x['restoration_verified'].values()) if isinstance(x['restoration_verified'],dict) else bool(x['restoration_verified'])}
  for name,r in d.items():
   row=dict(identity,method=name,parameter_delta_rms=r['parameter_delta_rms'],fixed_nll_delta_vs_D0=r['post']['fixed_B6_nll']-base['post']['fixed_B6_nll'],target_foot_rmse_delta_vs_D0=r['post']['foot_position_error_vs_AE_target_m']-base['post']['foot_position_error_vs_AE_target_m'],incremental_root_rms_m=r.get('incremental_vs_D0_root_rms_m'),incremental_foot_rms_m=r.get('incremental_vs_D0_foot_rms_m'),weighted_gradient_ratio=r['grad_ratio_weighted']);rows.append(row)
 df=pd.DataFrame(rows).drop_duplicates(['motion_id','method']);df.to_csv(out/'reversible_panel_per_motion.csv',index=False)
 summary={}
 for split,g in df[df.method!='D0_native'].groupby('split'):
  summary[split]={}
  for method,h in g.groupby('method'):
   summary[split][method]={m:boot(h[m].dropna().to_numpy(),seed=503+i) for i,m in enumerate(['fixed_nll_delta_vs_D0','target_foot_rmse_delta_vs_D0','incremental_root_rms_m','incremental_foot_rms_m','parameter_delta_rms'])}
 summary['restoration_all_verified']=bool(df.restoration_verified.all());summary['scope']='single matched stochastic sample per motion, +10k RD raw checkpoint and saved AdamW moments; scale one; exploratory paired motion bootstrap'
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
