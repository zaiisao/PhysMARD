#!/usr/bin/env python3
"""Motion-cluster paired summaries for the decoder/teacher transfer screen."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def boot_ci(x,rng,nboot=4000):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    if len(x)<2:return [float('nan'),float('nan')]
    b=np.mean(x[rng.integers(0,len(x),(nboot,len(x)))],axis=1)
    return [float(np.quantile(b,.025)),float(np.quantile(b,.975))]

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);a=p.parse_args()
    rows=list(csv.DictReader((a.input/'decoder_teacher_per_motion.csv').open()))
    rng=np.random.default_rng(532911);summary={'n_rows':len(rows),'methods':{},'paired_contrasts':{},'bootstrap_unit':'source motion ID, paired rows kept together; calibration and heldout reported separately'}
    metrics=['fixed_contact_speed_m_s','root_displacement_rmse_m','foot_displacement_rmse_m','other_displacement_rmse_m','root_to_foot_displacement_ratio','heading_change_rmse_rad','foot_velocity_change_rms_m_s','bone_length_change_max_m','foot_penetration_proxy_m','latent_delta_rms']
    methods=sorted({r['method'] for r in rows})
    for split in ('calibration','heldout'):
        summary['methods'][split]={}
        for frac in ('0.05','0.1','0.15','0.25'):
            summary['methods'][split][frac]={}
            for method in methods:
                q=[r for r in rows if r['split']==split and r['target_reduction_fraction']==frac and r['method']==method]
                if not q:continue
                d={'n_motions':len({r['motion_id'] for r in q}),'target_hit_count':sum(r['target_met']=='True' for r in q)}
                for metric in metrics:
                    vals=np.asarray([float(r.get(metric,'nan')) for r in q]);vals=vals[np.isfinite(vals)]
                    d[metric]={'mean':float(vals.mean()) if len(vals) else float('nan'),'median':float(np.median(vals)) if len(vals) else float('nan'),'motion_bootstrap_95ci':boot_ci(vals,rng)}
                red=[]
                for r in q:
                    b=float(r['base_contact_speed_m_s']);v=float(r['fixed_contact_speed_m_s'])
                    if np.isfinite(b) and np.isfinite(v) and b>1e-8:red.append((b-v)/b)
                d['actual_fixed_path_speed_reduction_fraction']={'mean':float(np.mean(red)) if red else float('nan'),'median':float(np.median(red)) if red else float('nan')}
                summary['methods'][split][frac][method]=d
        summary['paired_contrasts'][split]={}
        for frac in ('0.05','0.1','0.15','0.25'):
            arows={(r['motion_id']):r for r in rows if r['split']==split and r['target_reduction_fraction']==frac and r['method']=='G2_position_velocity'}
            brows={(r['motion_id']):r for r in rows if r['split']==split and r['target_reduction_fraction']==frac and r['method']=='G3_preserve'}
            common=sorted(arows.keys()&brows.keys());dd={}
            for metric in ('fixed_contact_speed_m_s','root_displacement_rmse_m','foot_displacement_rmse_m','other_displacement_rmse_m','root_to_foot_displacement_ratio','heading_change_rmse_rad','bone_length_change_max_m'):
                vals=np.asarray([float(brows[k][metric])-float(arows[k][metric]) for k in common]);vals=vals[np.isfinite(vals)]
                dd[metric+'_G3_minus_G2']={'mean':float(vals.mean()) if len(vals) else float('nan'),'motion_bootstrap_95ci':boot_ci(vals,rng),'n_motion_clusters':len(vals)}
            summary['paired_contrasts'][split][frac]=dd
    path=a.input/'summary.json';path.write_text(json.dumps(summary,indent=2,allow_nan=True)+'\n');print(path)
if __name__=='__main__':main()
