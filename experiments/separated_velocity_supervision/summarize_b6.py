#!/usr/bin/env python3
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--budget',type=float,default=.025);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--seed',type=int,default=69431);a=p.parse_args()
 rows=list(csv.DictReader(a.input.open()));rng=np.random.default_rng(a.seed);comparisons=[]
 for split in sorted({x['split'] for x in rows}):
  for mask in sorted({x['mask_mode'] for x in rows}):
   for t in sorted({int(x['timestep']) for x in rows}):
    for rep in sorted({int(x['replication']) for x in rows}):
     subset=[x for x in rows if x['split']==split and x['mask_mode']==mask and int(x['timestep'])==t and int(x['replication'])==rep]
     base={int(x['motion_index']):x for x in subset if x['objective']=='A_uncorrected'}
     for obj,ref in [('B_world_foot','A_uncorrected'),('E_root_plus_relative_foot','B_world_foot'),('F_hybrid_foot','B_world_foot'),('B_gaussian','A_uncorrected'),('E_gaussian','B_gaussian'),('F_gaussian','B_gaussian')]:
      cand=[x for x in subset if x['objective']==obj and abs(float(x['budget_fraction'])-a.budget)<1e-8]
      refmap=base if ref=='A_uncorrected' else {int(x['motion_index']):x for x in subset if x['objective']==ref and abs(float(x['budget_fraction'])-a.budget)<1e-8}
      per=defaultdict(list)
      for x in cand:
       y=refmap.get(int(x['motion_index']))
       if y is not None:per[x['source_cluster']].append(float(x['b6_fixed_reference_sticking_nll_nats'])-float(y['b6_fixed_reference_sticking_nll_nats']))
      vals=np.array([np.mean(v) for v in per.values()]);
      if len(vals):
       idx=rng.integers(0,len(vals),size=(a.bootstrap,len(vals)));boot=vals[idx].mean(1);stat={'mean':float(vals.mean()),'ci95':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],'clusters':len(vals)}
      else:stat={'mean':None,'ci95':[None,None],'clusters':0}
      comparisons.append({'split':split,'mask':mask,'timestep':t,'replication':rep,'objective':obj,'reference':ref,'budget_fraction':a.budget,'b6_nll_difference_nats':stat})
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'input':str(a.input),'bootstrap_replicates':a.bootstrap,'seed':a.seed,'comparisons':comparisons},indent=2)+'\n')
 print(json.dumps({'comparisons':len(comparisons),'out':str(a.out)},indent=2))
if __name__=='__main__':main()
