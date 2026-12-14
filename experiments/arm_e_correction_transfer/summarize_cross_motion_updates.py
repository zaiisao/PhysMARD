#!/usr/bin/env python3
"""Paired source-motion bootstrap summaries for H0-H5 cross-motion tests."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def ci(x,rng,n=5000):
 x=np.asarray(x,float);x=x[np.isfinite(x)]
 if not len(x):return [float('nan'),float('nan')]
 if len(x)==1:return [float(x[0]),float(x[0])]
 b=x[rng.integers(0,len(x),(n,len(x)))].mean(1)
 return [float(np.quantile(b,.025)),float(np.quantile(b,.975))]

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);a=p.parse_args();rows=list(csv.DictReader((a.input/'cross_motion_results.csv').open()));rng=np.random.default_rng(78661)
 out={'n_rows':len(rows),'bootstrap_unit':'paired source motion ID (seeds are common inputs within motion; each source appears once per condition)','paired_to':'H0_native','summaries':{}}
 metrics=['fixed_path_B6_nll_nats','contact_speed_m_s','native_epsilon_mse','root_position_rmse_m','heading_rmse_rad','foot_position_rmse_m','noncontact_position_rmse_m','root_travel_m','root_speed_rms_m_s','foot_speed_rms_m_s','incremental_root_response_rmse_m','incremental_heading_response_rmse_rad','incremental_foot_position_response_rmse_m','incremental_foot_velocity_response_rms_m_s','incremental_noncontact_response_rmse_m','incremental_root_to_foot_response_ratio']
 for split in ('calibration','heldout'):
  out['summaries'][split]={}
  for cond in sorted({r['condition'] for r in rows}):
   q=[r for r in rows if r['split']==split and r['condition']==cond];base={r['motion_id']:r for r in q if r['method']=='H0_native'}
   out['summaries'][split][cond]={}
   for method in sorted({r['method'] for r in q if r['method'] not in ('Hbase_no_update','H0_native')}):
    z=[r for r in q if r['method']==method];entry={'n_motion_clusters':len(z)}
    for metric in metrics:
     v=np.asarray([float(r[metric]) for r in z if r.get(metric,'') not in ('','nan')],float)
     entry[metric]={'mean':float(v.mean()) if len(v) else float('nan'),'median':float(np.median(v)) if len(v) else float('nan'),'ci95':ci(v,rng)}
     dv=[]
     for r in z:
      if r['motion_id'] in base and r.get(metric,'') not in ('','nan') and base[r['motion_id']].get(metric,'') not in ('','nan'):
       dv.append(float(r[metric])-float(base[r['motion_id']][metric]))
     entry['paired_delta_'+metric]={'mean':float(np.mean(dv)) if dv else float('nan'),'median':float(np.median(dv)) if dv else float('nan'),'ci95':ci(dv,rng),'n_motion_clusters':len(dv)}
    out['summaries'][split][cond][method]=entry
 out['manifest']=json.loads((a.input/'manifest.json').read_text())
 dest=a.input/'summary.json';dest.write_text(json.dumps(out,indent=2,allow_nan=True)+'\n');print(dest)
if __name__=='__main__':main()
