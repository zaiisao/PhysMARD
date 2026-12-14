#!/usr/bin/env python3
"""Paired motion-cluster summaries for the stepwise native generation screen."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path.cwd()))
import physmard_dropout_probe as assets

def read(path):
    with open(path,newline='') as f: rows=list(csv.DictReader(f))
    for r in rows:
        for k,v in list(r.items()):
            try:r[k]=int(v) if k in ('panel_index','seed','step') else float(v)
            except (ValueError,TypeError):pass
    return rows

def mean_ci(values): return assets.cluster_ci(np.asarray(values,dtype=float))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',nargs='+',required=True);ap.add_argument('--baseline');ap.add_argument('--output',required=True);a=ap.parse_args()
    rows=[]
    for p in a.inputs:rows.extend(read(p))
    grouped={}
    for r in rows:grouped[(r['arm'],r['variant'],r['panel_index'],r['seed'],r['plan'])]=r
    motions=sorted({r['panel_index'] for r in rows}); result={'status':'screening','n_motions':len(motions),'n_seeds':len({r['seed'] for r in rows}),
        'records':len(rows),'arm_summaries':[],'paired_L_minus_S':[],'within_arm_plan_contrasts':[]}
    for arm,var in sorted({(r['arm'],r['variant']) for r in rows}):
        cell={'arm':arm,'variant':var}
        for metric in ('fixed_stick_speed_mps','fixed_contact_height_abs_m','fixed_air_height_m',
                       'fixed_air_speed_mps','root_path_m','root_vertical_range_m','pose_rms_m',
                       'pose_temporal_rms_m','near_floor_speed_mps','near_floor_fraction',
                       'joint_penetration_gt1mm','joint_penetration_max_m','airborne_fraction',
                       'n_fixed_stick','clip_alignment','matching_distance'):
            rr=[r[metric] for r in rows if r['arm']==arm and r['variant']==var and r['plan']=='natural' and metric in r]
            if rr:cell[metric]=float(np.nanmean(rr))
        result['arm_summaries'].append(cell)
        for contrast,high_plan,metric in [('sliding_minus_sticking_speed','slide','interval_left_ball_speed_mps'),
            ('airborne_minus_sticking_clearance','air','interval_left_clearance_m')]:
            vals=[]
            for mi in motions:
                paired=[]
                for sd in sorted({r['seed'] for r in rows}):
                    lo=grouped.get((arm,var,mi,sd,high_plan)); stick=grouped.get((arm,var,mi,sd,'stick'))
                    if lo and stick:paired.append(lo[metric]-stick[metric])
                if paired:vals.append(float(np.mean(paired)))
            result['within_arm_plan_contrasts'].append(dict(arm=arm,variant=var,contrast=contrast,motion_cluster_ci=mean_ci(vals),
                positive_motion_fraction=float(np.mean(np.asarray(vals)>0)) if vals else None))
    if any(r['plan']=='shifted' for r in rows):
        result['shifted_vs_natural'] = []
        for arm,var in sorted({(r['arm'],r['variant']) for r in rows}):
            for metric in ('fixed_stick_speed_mps','fixed_contact_height_abs_m','root_path_m','pose_rms_m','clip_alignment','matching_distance'):
                vals=[]
                for mi in motions:
                    ds=[]
                    for sd in sorted({r['seed'] for r in rows}):
                        hi=grouped.get((arm,var,mi,sd,'shifted'));lo=grouped.get((arm,var,mi,sd,'natural'))
                        if hi and lo and metric in hi and metric in lo:ds.append(hi[metric]-lo[metric])
                    if ds:vals.append(float(np.mean(ds)))
                if vals:result['shifted_vs_natural'].append(dict(arm=arm,variant=var,metric=metric,
                    difference_shifted_minus_natural_motion_cluster_ci=mean_ci(vals)))
    for var in sorted({r['variant'] for r in rows}):
        for contrast,hi,metric in [('sliding_minus_sticking_speed','slide','interval_left_ball_speed_mps'),
            ('airborne_minus_sticking_clearance','air','interval_left_clearance_m')]:
            vals=[]
            for mi in motions:
                p=[]
                for sd in sorted({r['seed'] for r in rows}):
                    l=grouped.get(('L',var,mi,sd,hi)); ls=grouped.get(('L',var,mi,sd,'stick'))
                    s=grouped.get(('S',var,mi,sd,hi)); ss=grouped.get(('S',var,mi,sd,'stick'))
                    if l and ls and s and ss:p.append((l[metric]-ls[metric])-(s[metric]-ss[metric]))
                if p:vals.append(float(np.mean(p)))
            result['paired_L_minus_S'].append(dict(variant=var,contrast=contrast,motion_cluster_ci=mean_ci(vals),
                n_source_motions=len(vals),positive_motion_fraction=float(np.mean(np.asarray(vals)>0)) if vals else None))
            result.setdefault('paired_L_minus_S_by_seed',[])
            for sd in sorted({r['seed'] for r in rows}):
                seed_vals=[]
                for mi in motions:
                    l=grouped.get(('L',var,mi,sd,hi));ls=grouped.get(('L',var,mi,sd,'stick'))
                    s=grouped.get(('S',var,mi,sd,hi));ss=grouped.get(('S',var,mi,sd,'stick'))
                    if l and ls and s and ss:seed_vals.append((l[metric]-ls[metric])-(s[metric]-ss[metric]))
                if seed_vals:result['paired_L_minus_S_by_seed'].append(dict(variant=var,seed=sd,contrast=contrast,
                    motion_cluster_ci=mean_ci(seed_vals),positive_motion_fraction=float(np.mean(np.asarray(seed_vals)>0))))
        result.setdefault('paired_L_minus_S_natural_metrics',[])
        for metric in ('fixed_stick_speed_mps','fixed_contact_height_abs_m','fixed_air_height_m',
                       'fixed_air_speed_mps','root_path_m','root_vertical_range_m','pose_rms_m',
                       'pose_temporal_rms_m','near_floor_speed_mps','near_floor_fraction',
                       'joint_penetration_gt1mm','joint_penetration_max_m','airborne_fraction',
                       'n_fixed_stick','clip_alignment','matching_distance'):
            vals=[]
            for mi in motions:
                ds=[]
                for sd in sorted({r['seed'] for r in rows}):
                    l=grouped.get(('L',var,mi,sd,'natural'));s=grouped.get(('S',var,mi,sd,'natural'))
                    if l and s and metric in l and metric in s:ds.append(l[metric]-s[metric])
                if ds:vals.append(float(np.mean(ds)))
            if vals:result['paired_L_minus_S_natural_metrics'].append(dict(variant=var,metric=metric,
                difference_L_minus_S_motion_cluster_ci=mean_ci(vals),positive_motion_fraction=float(np.mean(np.asarray(vals)>0))))
    if a.baseline:
        base=[r for r in read(a.baseline) if r.get('hybrid')=='H2_ema_backbone_raw_conditioner' and r['plan']=='natural']
        b={(r['panel_index'],r['seed']):r for r in base}
        result['paired_H2_initializer']=[]
        metrics=('fixed_stick_speed_mps','fixed_contact_height_abs_m','fixed_air_height_m',
                 'fixed_air_speed_mps','root_path_m','root_vertical_range_m','pose_rms_m',
                 'pose_temporal_rms_m','near_floor_speed_mps','near_floor_fraction',
                 'joint_penetration_gt1mm','joint_penetration_max_m','airborne_fraction',
                 'n_fixed_stick','clip_alignment','matching_distance')
        for arm,var in sorted({(r['arm'],r['variant']) for r in rows}):
            for metric in metrics:
                vals=[]
                for mi in motions:
                    ds=[grouped[(arm,var,mi,sd,'natural')][metric]-b[(mi,sd)][metric]
                        for sd in sorted({r['seed'] for r in rows})
                        if (arm,var,mi,sd,'natural') in grouped and (mi,sd) in b and metric in grouped[(arm,var,mi,sd,'natural')] and metric in b[(mi,sd)]]
                    if ds:vals.append(float(np.mean(ds)))
                if vals:result['paired_H2_initializer'].append(dict(arm=arm,variant=var,metric=metric,
                    difference_minus_H2_motion_cluster_ci=mean_ci(vals),positive_motion_fraction=float(np.mean(np.asarray(vals)>0))))
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(f"Summarized {len(rows)} generation rows over {len(motions)} source motions.",flush=True)
if __name__=='__main__':main()
