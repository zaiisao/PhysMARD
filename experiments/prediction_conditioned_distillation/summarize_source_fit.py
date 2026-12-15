#!/usr/bin/env python3
"""Motion-cluster paired contrasts for the fixed-context source-fit gate."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def read(path):
 with Path(path).open(newline='') as f:return list(csv.DictReader(f))
def f(r,k):
 try:return float(r[k])
 except (KeyError,TypeError,ValueError):return float('nan')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',default='/disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216');ap.add_argument('--out',default='experiments/prediction_conditioned_distillation/results/fixed_context_source_fit');ap.add_argument('--bootstrap',type=int,default=20000);ap.add_argument('--seed',type=int,default=2026121702);a=ap.parse_args()
 root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 raw=read(root/'per_motion_recovery.csv')+read(root/'aux_only_access/per_motion_recovery.csv')
 by={(r['arm'],int(r['step']),r['weight_variant'],r['split'],r['id']):r for r in raw}
 contrasts=[];rng=np.random.default_rng(a.seed)
 metrics=('prediction_recovery','native_loss','support_speed_delta_mps','root_response_rmse_m','noncontact_response_rmse_m')
 pairs=[]
 for step in (0,100,300):
  for variant in ('raw','ema'):
   for split in ('fixed_seen_sources','disjoint_validation'):
    pairs.append(('C_minus_A','C','A',step,variant,split))
 for variant in ('raw','ema'):
  for split in ('fixed_seen_sources','disjoint_validation'):
   pairs.append(('aux_only_minus_C','aux_only','C',100,variant,split))
   pairs.append(('aux_only_step100_minus_step0','aux_only_step100','aux_only_step0',100,variant,split))
 for contrast,lhs,rhs,step,variant,split in pairs:
  if contrast=='aux_only_step100_minus_step0':
   left={r['id']:r for r in raw if r['arm']=='aux_only' and int(r['step'])==100 and r['weight_variant']==variant and r['split']==split}
   right={r['id']:r for r in raw if r['arm']=='aux_only' and int(r['step'])==0 and r['weight_variant']==variant and r['split']==split}
  else:
   left={k[4]:v for k,v in by.items() if k[0]==lhs and k[1]==step and k[2]==variant and k[3]==split}
   right={k[4]:v for k,v in by.items() if k[0]==rhs and k[1]==step and k[2]==variant and k[3]==split}
  ids=sorted(set(left)&set(right))
  for metric in metrics:
   diffs=[];used=[]
   for key in ids:
    x,y=f(left[key],metric),f(right[key],metric)
    if metric=='support_speed_delta_mps':x=f(left[key],'candidate_support_speed_mps')-f(left[key],'baseline_support_speed_mps');y=f(right[key],'candidate_support_speed_mps')-f(right[key],'baseline_support_speed_mps')
    if metric=='prediction_recovery' and (f(left[key],'target_latent_norm')<=1e-8 or f(right[key],'target_latent_norm')<=1e-8):continue
    if np.isfinite(x) and np.isfinite(y):diffs.append(x-y);used.append(key)
   d=np.asarray(diffs,dtype=float)
   if not len(d):continue
   boots=np.asarray([rng.choice(d,len(d),replace=True).mean() for _ in range(a.bootstrap)])
   contrasts.append(dict(contrast=contrast,arm_left=lhs,arm_right=rhs,step=step,weight_variant=variant,split=split,metric=metric,n_source_clusters=len(d),mean_difference=float(d.mean()),median_difference=float(np.median(d)),ci95_low=float(np.quantile(boots,.025)),ci95_high=float(np.quantile(boots,.975)),positive_clusters=int((d>0).sum()),bootstrap_replicates=a.bootstrap,bootstrap_seed=a.seed))
 with (out/'paired_contrasts.csv').open('w',newline='') as fobj:
  w=csv.DictWriter(fobj,fieldnames=list(contrasts[0]));w.writeheader();w.writerows(contrasts)
 descriptive=[]
 for arm,step in [('A',0),('A',100),('A',300),('C',0),('C',100),('C',300),('aux_only',0),('aux_only',10),('aux_only',50),('aux_only',100)]:
  for variant in ('raw','ema'):
   for split in ('fixed_seen_sources','disjoint_validation'):
    q=[r for r in raw if r['arm']==arm and int(r['step'])==step and r['weight_variant']==variant and r['split']==split]
    vals=[f(r,'prediction_recovery') for r in q if f(r,'target_latent_norm')>1e-8 and np.isfinite(f(r,'prediction_recovery'))]
    if not q:continue
    descriptive.append(dict(
     arm=arm,step=step,weight_variant=variant,split=split,n_rows=len(q),
     n_nonzero_targets=len(vals),
     recovery_mean=float(np.mean(vals)) if vals else float('nan'),
     recovery_median=float(np.median(vals)) if vals else float('nan'),
     positive_recovery_count=int(np.sum(np.asarray(vals)>0)) if vals else 0,
     native_loss_mean=float(np.mean([f(r,'native_loss') for r in q])),
     support_speed_delta_mean_mps=float(np.mean([f(r,'candidate_support_speed_mps')-f(r,'baseline_support_speed_mps') for r in q])),
     root_response_rmse_mean_m=float(np.mean([f(r,'root_response_rmse_m') for r in q])),
     noncontact_response_rmse_mean_m=float(np.mean([f(r,'noncontact_response_rmse_m') for r in q]))))
 with (out/'descriptive_summary.csv').open('w',newline='') as fobj:
  w=csv.DictWriter(fobj,fieldnames=list(descriptive[0]));w.writeheader();w.writerows(descriptive)
 manifest=dict(bootstrap_unit='source-motion cluster; pairs retained within source',replicates=a.bootstrap,seed=a.seed,test_partition_accessed=False,inputs=[str(root/'per_motion_recovery.csv'),str(root/'aux_only_access/per_motion_recovery.csv')],metrics='prediction target recovery excludes no-op denominators; speed delta is candidate minus baseline; displacement and native loss are per fixed context',limitations=['Only eight optimizer-history source IDs and eight canonical-disjoint validation IDs.','The frozen-context contexts are newly generated for this diagnostic, not original historical update contexts.','Auxiliary-only is solely an accessibility diagnostic and not a candidate for generation.'])
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 (out/'summary.json').write_text(json.dumps(dict(manifest=manifest,descriptive=descriptive,paired_contrasts=contrasts),indent=2)+'\n')
 print(json.dumps(dict(out=str(out),manifest=manifest,descriptive=descriptive,paired_contrasts=[r for r in contrasts if r['metric']=='prediction_recovery']),indent=2))
if __name__=='__main__':main()
