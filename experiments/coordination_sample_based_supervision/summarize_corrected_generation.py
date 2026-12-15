#!/usr/bin/env python3
"""Paired motion-cluster summaries for corrected A/B/C generation screens."""
import argparse, csv
from collections import defaultdict
from pathlib import Path
import numpy as np

METRICS = (
    'fixed_stick_speed_mps', 'fixed_contact_height_abs_m', 'fixed_air_height_m',
    'fixed_air_speed_mps', 'root_path_m', 'pose_rms_m', 'pose_temporal_rms_m',
    'near_floor_speed_mps', 'near_floor_fraction', 'joint_penetration_gt1mm',
    'joint_penetration_max_m', 'airborne_fraction', 'interval_left_ball_speed_mps',
    'interval_left_clearance_m', 'clip_alignment', 'matching_distance')

def read(path):
    with Path(path).open(newline='') as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k,v in list(r.items()):
            if k in METRICS:
                r[k]=float(v) if v not in ('',None,'nan','NaN') else np.nan
        r['seed']=int(r['seed']);r['motion_id']=str(r['motion_id']);r['plan']=str(r['plan'])
    return rows

def ci_cluster(diffs, seed):
    by=defaultdict(list)
    for mid,val in diffs:
        if np.isfinite(val):by[mid].append(float(val))
    ids=sorted(by)
    vals=np.asarray([np.mean(by[i]) for i in ids],dtype=float)
    if not len(vals):return (np.nan,np.nan,np.nan,np.nan,0)
    rng=np.random.default_rng(seed); draws=rng.integers(0,len(vals),size=(5000,len(vals)))
    boots=vals[draws].mean(axis=1)
    return float(vals.mean()),float(np.quantile(boots,.025)),float(np.quantile(boots,.975)),float(np.mean(vals>0)),len(vals)

def compare(a,b,metric,plan='natural'):
    aa={(r['motion_id'],r['seed'],r['plan']):r for r in a if r['plan']==plan}
    bb={(r['motion_id'],r['seed'],r['plan']):r for r in b if r['plan']==plan}
    return [(k[0],bb[k][metric]-aa[k][metric]) for k in sorted(set(aa)&set(bb))
            if np.isfinite(aa[k][metric]) and np.isfinite(bb[k][metric])]

def plan_differences(rows,metric,positive,negative):
    d={(r['motion_id'],r['seed'],r['plan']):r for r in rows}
    ids={(m,s) for m,s,p in d}
    return [(m,d[(m,s,positive)][metric]-d[(m,s,negative)][metric])
            for m,s in sorted(ids) if (m,s,positive) in d and (m,s,negative) in d
            and np.isfinite(d[(m,s,positive)][metric]) and np.isfinite(d[(m,s,negative)][metric])]

def paired_plan_response_delta(control,candidate,metric,positive,negative):
    def response(rows):
        d={(r['motion_id'],r['seed'],r['plan']):r for r in rows}
        return {(m,s):d[(m,s,positive)][metric]-d[(m,s,negative)][metric]
                for m,s,p in d if p==positive and (m,s,negative) in d
                and np.isfinite(d[(m,s,positive)][metric]) and np.isfinite(d[(m,s,negative)][metric])}
    aa,bb=response(control),response(candidate)
    return [(m,bb[(m,s)]-aa[(m,s)]) for m,s in sorted(set(aa)&set(bb))]

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=a.results;a.out.mkdir(parents=True,exist_ok=True); rows=[];per=[]
    pairs=[('B-A_update1000','generation_1000/A_raw_per_case.csv','generation_1000/B_raw_per_case.csv','raw',1000),
           ('B-A_update1000','generation_1000/A_ema_per_case.csv','generation_1000/B_ema_per_case.csv','ema',1000),
           ('C-A_update0300','generation_0300/A_raw_per_case.csv','generation_0300/C_raw_per_case.csv','raw',300),
           ('C-A_update0300','generation_0300/A_ema_per_case.csv','generation_0300/C_ema_per_case.csv','ema',300)]
    for comp,ap,bp,var,milestone in pairs:
        aa,bb=read(r/ap),read(r/bp)
        for metric in METRICS:
            diffs=compare(aa,bb,metric)
            if not diffs:continue
            mean,lo,hi,win,n=ci_cluster(diffs,seed=20261215+len(rows))
            rows.append(dict(comparison=comp,variant=var,milestone=milestone,plan='natural',metric=metric,
                mean_candidate_minus_control=mean,cluster_bootstrap_95_low=lo,cluster_bootstrap_95_high=hi,
                motion_win_rate=win,motion_clusters=n))
            for mid,value in diffs:per.append(dict(comparison=comp,variant=var,milestone=milestone,metric=metric,motion_id=mid,difference=value))
    for label,files,var,milestone in [
        ('A_update0300','generation_0300/A_raw_per_case.csv','raw',300),
        ('A_update0300','generation_0300/A_ema_per_case.csv','ema',300),
        ('B_update1000','generation_1000/B_raw_per_case.csv','raw',1000),
        ('B_update1000','generation_1000/B_ema_per_case.csv','ema',1000),
        ('C_update0300','generation_0300/C_raw_per_case.csv','raw',300),
        ('C_update0300','generation_0300/C_ema_per_case.csv','ema',300)]:
        rr=read(r/files)
        for title,metric,pos,neg in [('slide_minus_stick_target_speed','interval_left_ball_speed_mps','slide','stick'),
                                     ('air_minus_stick_clearance','interval_left_clearance_m','air','stick')]:
            diffs=plan_differences(rr,metric,pos,neg)
            if not diffs:continue
            mean,lo,hi,win,n=ci_cluster(diffs,seed=20261215+len(rows))
            rows.append(dict(comparison=label,variant=var,milestone=milestone,plan=f'{pos}-{neg}',metric=title,
                mean_candidate_minus_control=mean,cluster_bootstrap_95_low=lo,cluster_bootstrap_95_high=hi,
                motion_win_rate=win,motion_clusters=n))
            for mid,value in diffs:per.append(dict(comparison=label,variant=var,milestone=milestone,metric=title,motion_id=mid,difference=value))
    for comp,ap,bp,var,milestone in pairs:
        aa,bb=read(r/ap),read(r/bp)
        for title,metric,pos,neg in [('slide_stick_response_delta','interval_left_ball_speed_mps','slide','stick'),
                                     ('air_stick_response_delta','interval_left_clearance_m','air','stick')]:
            diffs=paired_plan_response_delta(aa,bb,metric,pos,neg)
            if not diffs:continue
            mean,lo,hi,win,n=ci_cluster(diffs,seed=20261215+len(rows))
            rows.append(dict(comparison=comp,variant=var,milestone=milestone,plan=f'{pos}-{neg}',metric=title,
                mean_candidate_minus_control=mean,cluster_bootstrap_95_low=lo,cluster_bootstrap_95_high=hi,
                motion_win_rate=win,motion_clusters=n))
            for mid,value in diffs:per.append(dict(comparison=comp,variant=var,milestone=milestone,metric=title,motion_id=mid,difference=value))
    for name,data in [('paired_generation_summary.csv',rows),('per_motion_paired_differences.csv',per)]:
        if data:
            with (a.out/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print(f'Wrote {len(rows)} cluster summaries and {len(per)} per-motion paired values to {a.out}')

if __name__=='__main__':main()
