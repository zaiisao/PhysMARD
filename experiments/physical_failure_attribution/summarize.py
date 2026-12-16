#!/usr/bin/env python3
"""Source-motion bootstrap summaries and paired checkpoint contrasts."""
import argparse,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
METRICS=['fixed_stick_support_speed_mps','contact_episode_displacement_m','root_speed_mps','root_travel_m','relative_support_speed_mps','root_foot_cancellation_ratio','support_height_abs_m','support_ground_penetration_fraction','support_ground_penetration_max_m','foot_jitter_accel_mps2','swing_support_speed_mps','swing_clearance_m','whole_body_speed_mps','pose_rms_to_reference_m','root_rmse_to_reference_m','foot_rmse_to_reference_m','native_loss','B_scheme1_nll','contact_nll','contact_height_residual','contact_pitch_residual','contact_velocity_residual']
def finite(x):
    try:
        y=float(x);return y if np.isfinite(y) else None
    except (ValueError,TypeError):return None
def stats(v):
    a=np.sort(np.asarray(v,float));a=a[np.isfinite(a)]
    if not len(a):return (0,None,None,None)
    rng=np.random.default_rng(417);b=a[rng.integers(0,len(a),(4000,len(a)))].mean(axis=1)
    return len(a),float(a.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975))
def write(path,rr):
    if not rr:return
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=ROOT/'results/training_matched/per_case.csv');p.add_argument('--out',type=Path,default=ROOT/'results/training_matched');a=p.parse_args()
    rows=list(csv.DictReader(a.input.open()));d=defaultdict(dict)
    for r in rows:
        k=tuple(r.get(x,'') for x in ['arm','step','variant','split','estimator','physical_timestep'])
        d[k][r['id']]={m:finite(r.get(m)) for m in METRICS}
    names=['arm','step','variant','split','estimator','physical_timestep'];out=[];pairs=[]
    for k,by in sorted(d.items()):
        for m in METRICS:
            vals=[v[m] for v in by.values() if v[m] is not None]
            if vals:
                n,mu,lo,hi=stats(vals);out.append(dict(zip(names,k))|dict(metric=m,n=n,mean=mu,ci_low=lo,ci_high=hi))
        arm,*rest=k
        if arm not in ('J1','J3'):continue
        k0=(dict(J1='J0',J3='J2')[arm],*rest)
        if k0 not in d:continue
        b=d[k0]
        for m in METRICS:
            dif=[by[i][m]-b[i][m] for i in sorted(by.keys()&b.keys()) if by[i][m] is not None and b[i][m] is not None]
            if dif:
                n,mu,lo,hi=stats(dif);pairs.append(dict(zip(names,k))|dict(control=k0[0],metric=m,n=n,mean_delta=mu,ci_low=lo,ci_high=hi))
    a.out.mkdir(parents=True,exist_ok=True);write(a.out/'summary.csv',out);write(a.out/'paired_contrasts.csv',pairs)
if __name__=='__main__':main()
