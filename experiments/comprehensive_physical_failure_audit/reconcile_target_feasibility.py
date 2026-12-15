#!/usr/bin/env python3
"""Merge/reconcile the already completed eight-shard GT feasibility audit."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/target_likelihood_feasibility_20261219')
OUT=Path('experiments/comprehensive_physical_failure_audit/results/target_feasibility_reconciled')
OUT.mkdir(parents=True,exist_ok=True)
files=[ROOT/f'worker_{i}'/'cases.csv' for i in range(8)]
mans=[json.loads((ROOT/f'worker_{i}'/'manifest.json').read_text()) for i in range(8)]
if not all(m.get('status')=='complete' and m.get('shards')==8 and m.get('shard')==i for i,m in enumerate(mans)):
    raise RuntimeError('Not all eight expected workers completed')
frames=[pd.read_csv(p) for p in files]; data=pd.concat(frames,ignore_index=True)
if data.source.nunique()!=128 or data.groupby('source').draw.nunique().min()!=2:
    raise RuntimeError(f'Panel coverage mismatch: {data.source.nunique()} source IDs')
if data.groupby(['source','draw','route','root_scale','foot_scale']).size().max()!=1:
    raise RuntimeError('Duplicate paired case rows')
# The workers wrote deterministic shards of one panel; ensure non-overlap.
sets=[set(m['source_ids']) for m in mans]
if any(sets[i]&sets[j] for i in range(8) for j in range(i)) or len(set.union(*sets))!=128:
    raise RuntimeError('Worker source manifests overlap or omit sources')

rng=np.random.default_rng(20261219)
metrics=['full_eq51','velocity_gated','constraint_only','stick_velocity','root_travel','joint_rmse_gt','feature_mse_gt','latent_mse_gt','knee_ankle_length_rmse_gt','root_energy_stick','relative_energy_stick','cancellation','swing_speed','stick_speed','contact_height_abs','penetration_depth_mean']

def paired_bootstrap(frame, a_filter, b_filter, metric, label, group_cols=('source',)):
    a=frame.loc[a_filter,['source','draw',metric]].rename(columns={metric:'a'})
    b=frame.loc[b_filter,['source','draw',metric]].rename(columns={metric:'b'})
    m=a.merge(b,on=['source','draw'],validate='one_to_one').dropna()
    m=m.assign(delta=m.a-m.b)
    by=m.groupby('source')['delta'].mean().to_numpy(float)
    if len(by)==0: return None
    boot=np.array([rng.choice(by,len(by),replace=True).mean() for _ in range(10000)])
    return {'contrast':label,'metric':metric,'n_source_clusters':int(len(by)),'mean_difference':float(by.mean()),'median_difference':float(np.median(by)),'ci_low':float(np.quantile(boot,.025)),'ci_high':float(np.quantile(boot,.975)),'fraction_negative':float((by<0).mean()),'fraction_positive':float((by>0).mean())}

rows=[]
for route in ('gt_direct','ae_direct','gt_encode_decode'):
    r=data.route.eq(route)
    base=r & data.root_scale.eq(1.) & data.foot_scale.eq(1.)
    for rs,fs,label in [(1.,1.,'baseline_1_1'),(.95,.95,'both_0.95'),(0.,0.,'both_zero'),(.95,1.,'root_only_0.95'),(1.,.95,'foot_only_0.95')]:
        if label=='baseline_1_1': continue
        targ=r & data.root_scale.eq(rs) & data.foot_scale.eq(fs)
        for metric in metrics:
            q=paired_bootstrap(data,targ,base,metric,f'{route}:{label}-baseline')
            if q: rows.append(q)
for metric in metrics+['stick_over_1sigma','stick_over_2sigma','stick_over_3sigma','stick_count']:
    ae=(data.route=='ae_direct') & data.root_scale.eq(1.) & data.foot_scale.eq(1.)
    gt=(data.route=='gt_direct') & data.root_scale.eq(1.) & data.foot_scale.eq(1.)
    q=paired_bootstrap(data,ae,gt,metric,'AE_direct-GT_direct')
    if q: rows.append(q)
    roundtrip=(data.route=='gt_encode_decode') & data.root_scale.eq(1.) & data.foot_scale.eq(1.)
    q=paired_bootstrap(data,roundtrip,gt,metric,'GT_encode_decode-GT_direct')
    if q: rows.append(q)

# Compact full merged per-case file for exact arithmetic review.
data.to_csv(OUT/'merged_128_motion_cases.csv',index=False)
pd.DataFrame(rows).to_csv(OUT/'paired_source_cluster_contrasts.csv',index=False)
# Cross-worker completeness and run provenance.
sha={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
manifest={'source_root':str(ROOT),'worker_count':8,'worker_seed':mans[0]['seed'],'shards':[m['shard'] for m in mans],'n_case_rows':len(data),'n_unique_sources':int(data.source.nunique()),'draws_per_source':int(data.groupby('source').draw.nunique().min()),'routes':sorted(data.route.unique().tolist()),'max_velocity_identity_error':float(data.velocity_identity_max_error.max()),'source_case_file_sha256':sha,'bootstrap':'10,000 source-ID cluster resamples after averaging two posterior draws; paired by source and draw','reanalysis_only':True,'no_motion_generation_or_training':True}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:v for k,v in manifest.items() if k not in ('source_case_file_sha256',)},indent=2))
