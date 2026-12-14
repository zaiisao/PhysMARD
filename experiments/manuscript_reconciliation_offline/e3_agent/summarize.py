#!/usr/bin/env python3
import csv,json,sys
from pathlib import Path
import numpy as np
from physmard_reconciliation_kernels import cluster_bootstrap
ROOT=Path(__file__).resolve().parent; rows=list(csv.DictReader((ROOT/'results/E3_per_case.csv').open()))
def vals(model,out,metric):
 return {r['motion_id']:float(r[metric]) for r in rows if r['model']==model and r['output_condition']==out}
report={'status':'complete_saved_artifact_rescore','n_unique_motion_ids':4,'models':{},'contrasts':{},'note':'Four hand-selected representative validation items; descriptive only, not population evidence.'}
for model in sorted({r['model'] for r in rows}):
 report['models'][model]={}
 for cond in ('flat_stick','flat_slide','airborne'):
  subset=[r for r in rows if r['model']==model and r['output_condition']==cond and r['scoring_plan']=='natural']
  report['models'][model][cond]={'n':len(subset),'left_pad_speed_mean_mps':float(np.mean([float(r['left_pad_speed_fixed_interval_mps']) for r in subset])),
    'left_pad_height_mean_m':float(np.mean([float(r['left_pad_height_fixed_interval_m']) for r in subset])),
    'root_speed_mean_mps':float(np.mean([float(r['root_speed_common_interval_mps']) for r in subset])),
    'root_path_mean_m':float(np.mean([float(r['root_path_common_interval_m']) for r in subset])),
    'nonfoot_rms_vs_natural_mean_m':float(np.mean([float(r['nonfoot_joint_rms_vs_natural_m']) for r in subset])),
    'right_pad_speed_mean_mps':float(np.mean([float(r['right_pad_speed_fixed_interval_mps']) for r in subset]))}
 for metric in ('left_pad_speed_fixed_interval_mps','left_pad_height_fixed_interval_m','root_speed_common_interval_mps','nonfoot_joint_rms_vs_natural_m'):
  a=vals(model,'flat_slide',metric); b=vals(model,'flat_stick',metric); keys=sorted(set(a)&set(b)); d=np.array([a[k]-b[k] for k in keys]);
  report['contrasts'].setdefault(model,{})[metric+'_slide_minus_stick']={'per_motion':dict(zip(keys,d.tolist())),**cluster_bootstrap(d,keys,5000,20261215)}
  if metric=='left_pad_height_fixed_interval_m':
   air=vals(model,'airborne',metric); nat=vals(model,'natural',metric); kk=sorted(set(air)&set(nat)); dd=np.array([air[k]-nat[k] for k in kk]);
   report['contrasts'][model]['left_pad_height_airborne_minus_natural']={'per_motion':dict(zip(kk,dd.tolist())),**cluster_bootstrap(dd,kk,5000,20261216)}
report['cross_score']={'rows':len(rows),'fixed_plans':sorted({r['scoring_plan'] for r in rows}),
 'artifact':'E3_per_case.csv','criterion':'the same saved contact plan was applied to each output; no contact re-inference'}
(ROOT/'results/E3_summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({m:report['contrasts'][m] for m in report['contrasts']},indent=2))
