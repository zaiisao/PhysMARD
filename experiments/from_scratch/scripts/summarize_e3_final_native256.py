#!/usr/bin/env python3
"""Join saved E3 native metrics and bootstrap paired motion/seed contrasts."""
import argparse,json
from pathlib import Path
import numpy as np

def cluster(mid):
 return mid[1:] if len(mid)==7 and mid.startswith('M') and mid[1:].isdigit() else mid

def ci(rows_l,rows_r,key,seed,nboot=10000,duration=None):
 rm={(int(x['seed']),x['motion_id']):x for x in rows_r};groups={};pairs=0
 for x in rows_l:
  if duration and not duration(x):continue
  y=rm.get((int(x['seed']),x['motion_id']))
  if y is None:continue
  a=x.get(key);b=y.get(key)
  if not isinstance(a,(int,float)) or not isinstance(b,(int,float)) or not np.isfinite(a) or not np.isfinite(b):continue
  groups.setdefault(cluster(x['motion_id']),[]).append(float(a)-float(b));pairs+=1
 ids=sorted(groups)
 if not ids:return {'n_source_clusters':0,'n_seed_motion_pairs':0}
 ds=np.asarray([np.mean(groups[i]) for i in ids]);rng=np.random.default_rng(seed)
 boots=ds[rng.integers(0,len(ds),(nboot,len(ds)))].mean(1)
 return {'mean_delta':float(ds.mean()),'ci95':np.percentile(boots,[2.5,97.5]).tolist(),'n_source_clusters':len(ids),'n_seed_motion_pairs':pairs,
  'cluster_rule':'pair motion within seed; average paired deltas by source motion; group mirrored M######/###### IDs; bootstrap source clusters, retaining both matched seeds'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--physics',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--semantics',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 phys=json.loads(a.physics.read_text());geo=json.loads(a.geometry.read_text());sem=json.loads(a.semantics.read_text())
 combined={}
 for source in (phys.get('per_motion',{}),):
  for tag,rows in source.items():combined.setdefault(tag,{})
  for tag,rows in source.items():
   for r in rows:combined[tag].setdefault((int(r['seed']),r['motion_id']),{}).update(r)
 for r in geo.get('per_motion',[]):combined.setdefault(r['tag'],{}).setdefault((int(r['seed']),r['motion_id']),{}).update(r)
 for tag,rows in sem.get('per_motion',{}).items():
  for r in rows:combined.setdefault(tag,{}) .setdefault((int(r['seed']),r['motion_id']),{}).update(r)
 per={tag:sorted(rows.values(),key=lambda r:(int(r['seed']),r['panel_index'])) for tag,rows in combined.items()}
 tags=sorted(per);numeric=set.union(*(set(k for r in rr for k,v in r.items() if isinstance(v,(int,float))) for rr in per.values()))-{'seed','panel_index','length_frames','length','duration_seconds'}
 contrasts={};pairs=[('B_minus_A','B_plus10000','A_plus10000'),('C_minus_A','C_plus10000','A_plus10000'),('B_minus_C','B_plus10000','C_plus10000')]
 for weight in ('mardm','ema_mardm'):
  allpairs=list(pairs)
  allpairs += [(f'{arm}_minus_initializer',f'{arm}_plus10000','shared_initializer_101000') for arm in 'ABC']
  allpairs += [(f'{arm}_minus_original',f'{arm}_plus10000','original_pretrained') for arm in 'ABC']
  for label,left,right in allpairs:
   lt=f'{left}_{weight}';rt=f'{right}_{weight}'
   if lt not in per or rt not in per:continue
   c={k:ci(per[lt],per[rt],k,seed=901+sum(map(ord,label+weight+k))) for k in sorted(numeric)}
   c['duration_strata']={}
   for name,pred in [('short_lt3s',lambda r:r.get('duration_seconds',r.get('length_frames',0)/20)<3),('medium_3to6s',lambda r:3<=r.get('duration_seconds',r.get('length_frames',0)/20)<6),('long_ge6s',lambda r:r.get('duration_seconds',r.get('length_frames',0)/20)>=6)]:
    c['duration_strata'][name]={k:ci(per[lt],per[rt],k,seed=1701+sum(map(ord,label+weight+k+name)),duration=pred) for k in sorted(numeric)}
   contrasts[f'{label}_{weight}']=c
 # Panel-level semantic/FID/quality stats are per-seed estimates, not per-motion FID.
 quality={}
 for tag,byseed in sem.get('quality_by_tag_and_seed',{}).items():quality[tag]=byseed
 out={'protocol':{'panel_count':256,'seeds':[712046,712047],'sampler':'MAR18/DDPM50/CFG1/temperature1','weights':['raw','EMA'],
   'paired_bootstrap':'10,000 source-motion cluster resamples; pair by exact seed and motion before source clustering; mirrored IDs and repeated caption clips grouped',
   'B6':'Frozen auxiliary Phase-7 evaluator; geometric file is B6-independent.'},
  'sources':[str(a.physics),str(a.geometry),str(a.semantics)],
  'geometric_metric_source':geo.get('metric_source'),'coordinate_convention':geo.get('coordinate_convention'),
  'ground_proximity_interpretation':geo.get('ground_proximity_interpretation'),
  'geometric_reference_metrics':geo.get('reference_metrics'),'geometric_per_condition_summary':geo.get('summary'),
  'models':tags,'metric_keys':sorted(numeric),'quality_by_tag_and_seed':quality,'per_motion':per,'paired_source_cluster_contrasts':contrasts,
  'note':'Per-motion contrasts are recomputed from joined saved per-motion records. FID and diversity are panel-level estimates and are reported per seed without fabricated motion-level CIs.'}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'out':str(a.out),'models':tags,'rows':sum(map(len,per.values())),'contrasts':len(contrasts),'metrics':len(numeric)}))
if __name__=='__main__':main()
