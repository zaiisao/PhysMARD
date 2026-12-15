#!/usr/bin/env python3
"""Source-cluster bootstrap summaries for context-dependent correction targets."""
import argparse,csv,json,random,math
from pathlib import Path
import numpy as np

def rows(path):
 with Path(path).open(newline='') as f:return list(csv.DictReader(f))
def cluster_ci(values,seed,reps=20000):
 vals=np.asarray(values,dtype=np.float64);vals=vals[np.isfinite(vals)]
 if not len(vals):return dict(n=0,mean=float('nan'),median=float('nan'),ci95=[float('nan'),float('nan')])
 rng=np.random.default_rng(seed);boot=np.empty(reps)
 for i in range(reps):boot[i]=rng.choice(vals,size=len(vals),replace=True).mean()
 return dict(n=int(len(vals)),mean=float(vals.mean()),median=float(np.median(vals)),ci95=[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--context',required=True);ap.add_argument('--loo',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 c=Path(a.context);l=Path(a.loo);out=Path(a.out)
 motion=rows(c/'per_motion_consistency.csv');pairs=rows(c/'pairwise_context_cosines.csv');loo=rows(l/'per_motion_summary.csv')
 result={'bootstrap_unit':'source motion cluster; 20,000 resamples; equal source weighting','pairwise_cosine_overlap_threshold_tokens':4,'by_split':{}}
 for si,split in enumerate(('train','validation')):
  q=[x for x in motion if x['split']==split]
  qq=[x for x in pairs if x['split']==split and int(x['common_selected_tokens'])>=4 and math.isfinite(float(x['cosine']))]
  by={}
  for x in qq:by.setdefault(x['motion_id'],[]).append(float(x['cosine']))
  cos_source=[float(np.mean(v)) for v in by.values()]
  lq=[x for x in loo if x['split']==split]
  fields=['mean_coverage','mean_own_speed_reduction_mps','mean_loo_speed_reduction_mps','mean_own_root_response_m','mean_loo_root_response_m','mean_own_noncontact_response_m','mean_loo_noncontact_response_m']
  out_split={'motion_count':len(q),'pairwise_pairs_with_overlap_ge4':len(qq),'source_cosine_clusters':cluster_ci(cos_source,1300+si)}
  for fi,key in enumerate(fields):out_split[key]=cluster_ci([float(x[key]) for x in lq],1400+si*20+fi)
  diff=[float(x['mean_loo_speed_reduction_mps'])-float(x['mean_own_speed_reduction_mps']) for x in lq]
  out_split['loo_minus_own_speed_reduction_mps']=cluster_ci(diff,1500+si)
  result['by_split'][split]=out_split
 out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(out.read_text())
if __name__=='__main__':main()
