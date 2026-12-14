#!/usr/bin/env python3
"""Paired per-motion native generation summaries with source-ID clustering."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
import physmard_dropout_probe as assets

def read(p):
    with open(p,newline='') as f: rows=list(csv.DictReader(f))
    for r in rows:
        for k,v in list(r.items()):
            try:r[k]=int(v) if k in ('panel_index','seed','step') else float(v)
            except (ValueError,TypeError):pass
    return rows

def ci(pairs):
    by={}
    for mid,value in pairs:by.setdefault(str(mid),[]).append(float(value))
    return assets.cluster_ci([float(np.mean(x)) for x in by.values()])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',nargs='+',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--pairs',default='P0:P1,P0:H2,P1:H2')
    a=ap.parse_args();rows=sum((read(p) for p in a.inputs),[])
    cell={(r['arm'],r['variant'],r['panel_index'],r['seed'],r['plan']):r for r in rows}
    panel_motion={r['panel_index']:(str(r['motion_id'])[1:] if str(r['motion_id']).startswith('M')
                                     else str(r['motion_id'])) for r in rows}
    indices=sorted(panel_motion);arms=sorted({(r['arm'],r['variant']) for r in rows})
    metrics=('fixed_stick_speed_mps','fixed_contact_height_abs_m','fixed_air_height_m','fixed_air_speed_mps',
        'root_path_m','root_vertical_range_m','pose_rms_m','pose_temporal_rms_m','near_floor_speed_mps',
        'near_floor_fraction','joint_penetration_gt1mm','joint_penetration_max_m','airborne_fraction',
        'n_fixed_stick','clip_alignment','matching_distance')
    contrasts=(('slide_minus_stick','slide','stick','interval_left_ball_speed_mps'),
        ('air_minus_stick','air','stick','interval_left_clearance_m'))
    result={'status':'screening','records':len(rows),'n_panel_indices':len(indices),
        'n_source_motion_clusters':len(set(panel_motion.values())),'n_seeds':len({r['seed'] for r in rows}),
        'arm_summaries':[],'within_arm_plan_contrasts':[],'shifted_minus_natural':[],
        'paired_arm_comparisons':[]}
    for arm,var in arms:
        ar=[r for r in rows if (r['arm'],r['variant'])==(arm,var)]
        summary={'arm':arm,'variant':var}
        for metric in metrics:
            per_index={}
            for r in ar:
                if r['plan']=='natural' and metric in r:per_index.setdefault(r['panel_index'],[]).append(r[metric])
            if per_index:summary[metric]=ci([(panel_motion[i],np.mean(v)) for i,v in per_index.items()])
        result['arm_summaries'].append(summary)
        for name,hi,lo,metric in contrasts:
            vals=[]
            for i in indices:
                ds=[]
                for sd in sorted({r['seed'] for r in ar}):
                    x=cell.get((arm,var,i,sd,hi));y=cell.get((arm,var,i,sd,lo))
                    if x and y:ds.append(x[metric]-y[metric])
                if ds:vals.append((panel_motion[i],np.mean(ds)))
            if vals:
                grouped={}
                for mid,v in vals:grouped.setdefault(mid,[]).append(v)
                cvals=[np.mean(v) for v in grouped.values()]
                result['within_arm_plan_contrasts'].append({'arm':arm,'variant':var,'contrast':name,
                    'motion_cluster_ci':assets.cluster_ci(cvals),'positive_motion_fraction':float(np.mean(np.asarray(cvals)>0))})
        for metric in ('fixed_stick_speed_mps','fixed_contact_height_abs_m','root_path_m','pose_rms_m',
                       'airborne_fraction','clip_alignment','matching_distance'):
            vals=[]
            for i in indices:
                ds=[]
                for sd in sorted({r['seed'] for r in ar}):
                    shifted=cell.get((arm,var,i,sd,'shifted'));natural=cell.get((arm,var,i,sd,'natural'))
                    if shifted and natural and metric in shifted and metric in natural:
                        ds.append(shifted[metric]-natural[metric])
                if ds:vals.append((panel_motion[i],np.mean(ds)))
            if vals:result['shifted_minus_natural'].append({'arm':arm,'variant':var,'metric':metric,
                'difference_CI':ci(vals)})
    for pair in a.pairs.split(','):
        aa,bb=pair.split(':')
        for va in sorted({v for x,v in arms if x==aa}):
            for vb in sorted({v for x,v in arms if x==bb}):
                for name,hi,lo,metric in contrasts:
                    vals=[]
                    for i in indices:
                        ds=[]
                        for sd in sorted({r['seed'] for r in rows}):
                            ah=cell.get((aa,va,i,sd,hi));al=cell.get((aa,va,i,sd,lo))
                            bh=cell.get((bb,vb,i,sd,hi));bl=cell.get((bb,vb,i,sd,lo))
                            if ah and al and bh and bl:ds.append((ah[metric]-al[metric])-(bh[metric]-bl[metric]))
                        if ds:vals.append((panel_motion[i],np.mean(ds)))
                    if vals:
                        grouped={}
                        for mid,v in vals:grouped.setdefault(mid,[]).append(v)
                        result['paired_arm_comparisons'].append({'first':aa,'first_variant':va,'second':bb,
                            'second_variant':vb,'contrast':name,'difference_of_plan_contrasts_CI':
                            assets.cluster_ci([np.mean(v) for v in grouped.values()])})
                for metric in metrics:
                    vals=[]
                    for i in indices:
                        ds=[]
                        for sd in sorted({r['seed'] for r in rows}):
                            x=cell.get((aa,va,i,sd,'natural'));y=cell.get((bb,vb,i,sd,'natural'))
                            if x and y and metric in x and metric in y:ds.append(x[metric]-y[metric])
                        if ds:vals.append((panel_motion[i],np.mean(ds)))
                    if vals:
                        grouped={}
                        for mid,v in vals:grouped.setdefault(mid,[]).append(v)
                        result['paired_arm_comparisons'].append({'first':aa,'first_variant':va,'second':bb,
                            'second_variant':vb,'metric':metric,
                            'difference_first_minus_second_CI':assets.cluster_ci([np.mean(v) for v in grouped.values()])})
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(f"Summarized {len(rows)} rows over {len(set(panel_motion.values()))} source-motion clusters; arms={arms}",flush=True)
if __name__=='__main__':main()
