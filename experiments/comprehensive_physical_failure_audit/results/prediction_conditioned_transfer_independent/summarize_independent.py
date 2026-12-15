import numpy as np
import csv, json, math, random, statistics as st
from pathlib import Path
# Run from the repository root with the MARDM Python environment.
p=Path('experiments/comprehensive_physical_failure_audit/results/prediction_conditioned_transfer_independent')
def read(n):return list(csv.DictReader((p/n).open()))
f=read('fit_per_record.csv');t=read('target_diagnostics.csv');h=read('fit_history.csv')
def stat(v):
 v=[float(x) for x in v if math.isfinite(float(x))]
 if not v:return None
 rng=np.random.default_rng(20261219); b=np.sort(np.asarray(v)[rng.integers(len(v),size=(4000,len(v)))].mean(1))
 return dict(n=len(v),mean=st.mean(v),lo=b[99],hi=b[3899])
def select(rows,**kw):return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
def feasible(rows,k='oracle_alpha'):return [r for r in rows if float(r[k])>0]
metrics=['recovery','alignment','speed_gain','oracle_speed_gain','root_rmse','other_rmse','max_bone_delta','free_speed_delta','root_travel_delta']
out={}
for split in ['train','holdout']:
 for dom in ['native','q_archive']:
  for mar in [0,8]:
   key=f'{split}/{dom}/{mar}'
   a=select(t,split=split,domain=dom,mar=mar);q=feasible(a,'alpha')
   out['targets/'+key]=dict(n=len(a),feasible=len(q),noop=len(a)-len(q),stats={k:stat([r[k] for r in q]) for k in ['speed_gain','root_rmse','other_rmse','max_bone_delta','free_speed_delta','root_travel_delta','archive_absolute_to_oracle_cos','archive_residual_to_oracle_cos']})
   for arm in sorted(set(r['arm'] for r in f if not r['arm'].startswith('individual'))):
    q=feasible(select(f,arm=arm,split=split,domain=dom,mar=mar))
    out[arm+'/'+key]=dict(n=len(q),stats={k:stat([r[k] for r in q]) for k in metrics})
def pair(a,b,split,domain,mar):
 aa={r['ix']:r for r in feasible(select(f,arm=a,split=split,domain=domain,mar=mar))}
 bb={r['ix']:r for r in feasible(select(f,arm=b,split=split,domain=domain,mar=mar))}
 return {k:stat([float(aa[i][k])-float(bb[i][k]) for i in aa.keys()&bb.keys() if math.isfinite(float(aa[i][k])) and math.isfinite(float(bb[i][k]))]) for k in metrics}
for split in ['train','holdout']:
 for domain,mar in [('q_archive',0),('native',0),('native',8)]:
  for a,b in [('restricted_target_q_archive','restricted_archive_delta_q_archive'),('expanded_target_q_archive','restricted_target_q_archive'),('expanded_target_native','restricted_target_native'),('restricted_target_native','restricted_target_q_archive'),('expanded_target_native','expanded_target_q_archive')]:
   out[f'paired/{split}/{domain}/{mar}/{a}-{b}']=pair(a,b,split,domain,mar)
for sub in ['restricted','expanded']:
 rr=select(f,arm='restricted_target_q_archive',split='train',domain='q_archive',mar=0) if sub=='restricted' else select(f,arm='expanded_target_q_archive',split='train',domain='q_archive',mar=0)
 shared={r['ix']:r for r in rr}
 ind=select(f,domain='q_archive',mar=0)
 ind=[r for r in ind if r['arm'].startswith('individual_'+sub+'_')]
 out['individual/'+sub]=dict(records=[dict(ix=r['ix'],**{k:float(r[k]) for k in metrics}) for r in ind],paired={k:stat([float(r[k])-float(shared[r['ix']][k]) for r in ind]) for k in metrics})
out['budgets']={a:dict(max_delta=max(float(r['parameter_delta']) for r in select(h,arm=a)),steps=len(select(h,arm=a)),parameter_count=int(select(h,arm=a)[0]['parameter_count'])) for a in sorted(set(r['arm'] for r in h))}
out['native_parity_max']=max(float(r['parity']) for r in t if r['domain']=='native')
(p/'derived_statistics.json').write_text(json.dumps(out,indent=2)+'\n')
