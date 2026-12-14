#!/usr/bin/env python3
import csv,json
from pathlib import Path
import numpy as np
from experiments.manuscript_reconciliation_offline.physmard_reconciliation_kernels import cluster_bootstrap
ROOT=Path(__file__).resolve().parent
rows=list(csv.DictReader((ROOT/'E1_per_case.csv').open()))
def num(r,k): return float(r[k])
def clustered_contrast(condition_fn, metric, seed):
 r=[x for x in rows if condition_fn(x)]
 by={}
 before=metric.replace('_after','_before')
 for x in r: by.setdefault(x['motion_id'],[]).append(num(x,metric)-num(x,before))
 ids=sorted(by); vals=np.array([np.mean(by[i]) for i in ids])
 return {'per_motion':dict(zip(ids,vals.tolist())),**cluster_bootstrap(vals,ids,5000,seed)}
summary={'status':'bounded_native_epsilon_clean_latent_gradient_probe','rows':len(rows),'n_motions':len(set(r['motion_id'] for r in rows)),
 'gradient_summary':{},'heldout_step_changes':{},'calibration_step_changes':{},
 'interpretation_limit':'Latent trust-region steps are per-example input optimization. Held-out source motions were not used to calibrate lambda, but this does not measure cross-example parameter-update generalization.'}
for split in ('calibration','heldout'):
 for t in ('0','9','24'):
  for mask in ('partial','all'):
   rr=[r for r in rows if r['split']==split and r['timestep']==t and r['mask']==mask and r['objective']=='b6' and r['trust_radius']=='0.005']
   if rr:
    summary['gradient_summary'][f'{split}_t{t}_{mask}']={
      'n_cases':len(rr),'mean_cosine_native_vs_b6':float(np.mean([num(r,'gradient_cosine') for r in rr])),
      'mean_raw_b6_to_native_norm_ratio':float(np.mean([num(r,'b6_to_native_ratio') for r in rr])),
      'mean_calibrated_b6_to_native_ratio':float(np.mean([num(r,'calibrated_b6_to_native_ratio') for r in rr]))}
for split in ('calibration','heldout'):
 for t in ('0','9','24'):
  for mask in ('partial','all'):
   for metric in ('fixed_b6_nll_after','fixed_b6_sticking_speed_after','local_feature_mse_after','world_position_mse_after'):
    # Per-motion post-minus-pre response at matched radius.
    for obj in ('native','b6','native_plus_b6'):
     key=f'{split}_t{t}_{mask}_r0.005_{obj}_{metric}_minus_before'
     summary['heldout_step_changes' if split=='heldout' else 'calibration_step_changes'][key]=clustered_contrast(
      lambda r,sp=split,tt=t,mm=mask,oo=obj: r['split']==sp and r['timestep']==tt and r['mask']==mm and r['objective']==oo and r['trust_radius']=='0.005',
      metric,20261215+int(t)+(mask=='all')+len(obj))
(ROOT/'E1_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'gradient_summary':summary['gradient_summary'],'heldout_t0_all_b6_speed':summary['heldout_step_changes']['heldout_t0_all_r0.005_b6_fixed_b6_sticking_speed_after_minus_before']},indent=2))
