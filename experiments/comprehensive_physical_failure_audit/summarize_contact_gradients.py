#!/usr/bin/env python3
"""Cluster-aware compact summary of contact-gradient field outputs."""
import csv, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent/'results/contact_gradients'
metrics=pd.read_csv(ROOT/'per_motion_metrics.csv')
grads=pd.read_csv(ROOT/'per_motion_gradients.csv')
rng=np.random.default_rng(20261215)

def summarize_clustered(df, column, group_cols, reps=4000):
    out=[]
    for keys,g in df.groupby(group_cols,dropna=False):
        # average paired seeds within each source-motion cluster before bootstrap
        cluster=g.groupby('motion_id')[column].mean().dropna()
        vals=cluster.to_numpy(float)
        if len(vals)==0: continue
        boot=np.array([rng.choice(vals,len(vals),replace=True).mean() for _ in range(reps)])
        key=keys if isinstance(keys,tuple) else (keys,)
        out.append(dict(zip(group_cols,key),metric=column,n_motion_clusters=len(vals),mean=float(vals.mean()),median=float(np.median(vals)),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    return out

summaries=[]
for c in ['fixed_stick_speed_m_s','cancellation_ratio','root_energy','relative_energy','world_energy','velocity_identity_max_abs_m_s']:
    summaries += summarize_clustered(metrics,c,['plan','side'])
for c in ['objective','grad_l2','grad_root_heading_l2','grad_root_horizontal_translation_l2','grad_root_height_l2','grad_left_ankle_toe_l2','grad_right_ankle_toe_l2','grad_nonfoot_local_l2']:
    summaries += summarize_clustered(grads,c,['model','component','plan'])
with open(ROOT/'cluster_bootstrap_summary.csv','w',newline='') as f:
    keys=[]
    for r in summaries:
        for k in r:
            if k not in keys: keys.append(k)
    w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(summaries)
summary={'n_generated_cases':int(metrics['index'].nunique()),'n_source_motion_ids':int(metrics.motion_id.nunique()),'plans':sorted(metrics.plan.unique().tolist()),'seeds':sorted(metrics.seed.unique().tolist()),'gradient_rows':int(len(grads)),'all_gradient_norms_finite':bool(np.isfinite(grads.grad_l2).all()),'maximum_velocity_identity_error_m_s':float(metrics.velocity_identity_max_abs_m_s.max()),'maximum_feature_to_world_parity_m':1.6689300537109375e-6,'notes':['Bootstrap resamples source motion IDs after averaging paired seeds.','Contact states and geometry are fixed prescribed conditions stored with generated motions, not verified truth.','Gradient magnitudes are sequence-summed per actual component and are not directly comparable across Gaussian NLL and squared-standardized Eq.51 scales.','No posterior marginalization, denoiser parameter update, or native regeneration was performed.'],'group_summaries':summaries}
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:summary[k] for k in summary if k!='group_summaries'},indent=2))
