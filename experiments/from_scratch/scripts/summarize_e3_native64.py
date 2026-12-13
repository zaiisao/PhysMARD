#!/usr/bin/env python3
"""Recompute exact per-motion, paired source-cluster contrasts for E3 64-panel runs."""
import argparse,json
from pathlib import Path
import numpy as np

NONMETRIC={'panel_index','in_subset64','motion_id','category','length','length_frames'}

def cluster(mid):
    return mid[1:] if len(mid)==7 and mid.startswith('M') and mid[1:].isdigit() else mid

def paired(a,b,key,seed,nboot=10000):
    bm={(r.get('seed',712046),r['motion_id']):r for r in b}; groups={}
    for x in a:
      y=bm.get((x.get('seed',712046),x['motion_id']));vx=x.get(key);vy=y.get(key) if y else None
      if vx is None or vy is None or not np.isfinite(vx) or not np.isfinite(vy):continue
      groups.setdefault(cluster(x['motion_id']),[]).append(float(vx)-float(vy))
    ids=sorted(groups)
    if not ids:return {'n_source_clusters':0}
    ds=np.asarray([np.mean(groups[i]) for i in ids]);rng=np.random.default_rng(seed)
    bs=ds[rng.integers(0,len(ds),(nboot,len(ds)))].mean(1)
    return {'mean_delta':float(ds.mean()),'ci95':np.percentile(bs,[2.5,97.5]).tolist(),
      'n_source_clusters':len(ids),'n_paired_motion_rows':sum(map(len,groups.values())),
      'cluster_rule':'paired by exact motion ID before source-cluster aggregation; mirrored M######/###### grouped; source clusters bootstrap-resampled'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--eval-dir',type=Path,action='append',required=True)
 p.add_argument('--quality-file',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 per={}; summaries_by_seed={}; seeds=[]; updates=[]
 global_quality=json.loads(a.quality_file.read_text()).get('per_motion',{}) if a.quality_file else {}
 for ed in a.eval_dir:
  md=json.loads((ed/'e3_screen_metadata.json').read_text());seed=int(md['seed']);seeds.append(seed);updates.append(int(md['relative_update']))
  pp=json.loads((ed/'phase6_per_motion.json').read_text());ss=json.loads((ed/'phase6_eval_summary.json').read_text())
  summaries_by_seed[str(seed)]=ss['summaries']
  quality=global_quality
  qp=ed/'quality_per_motion.json'
  if not a.quality_file and qp.exists():quality=json.loads(qp.read_text()).get('per_motion',{})
  for tag,rows in pp.items():
   qmap={(int(r.get('seed',seed)),r['motion_id']):r for r in quality.get(tag,[])}
   per.setdefault(tag,[]).extend([{**r,**qmap.get((seed,r['motion_id']),{}),'seed':seed} for r in rows])
 tags=sorted(per); metric_keys=sorted(set.intersection(*(set(r)-NONMETRIC-{'seed'} for t in tags for r in per[t])))
 update=updates[0] if len(set(updates))==1 else updates
 arms={x:f'{x}_plus{update}' for x in 'ABC'};contrasts={}
 for suffix in ('mardm','ema_mardm'):
  base=next((t for t in per if t in (f'baseline_101000_{suffix}',f'shared_initializer_101000_{suffix}')),None)
  for arm in 'ABC':
   tag=f'{arms[arm]}_{suffix}'
   if tag in per and base is not None:
    contrasts[f'{arm}-initializer_{suffix}']={k:paired(per[tag],per[base],k,seed=712046+sum(map(ord,arm+suffix+k))) for k in metric_keys}
  for name,l,r in [('B-A','B','A'),('C-A','C','A'),('B-C','B','C')]:
   lt=f'{arms[l]}_{suffix}';rt=f'{arms[r]}_{suffix}'
   if lt in per and rt in per:contrasts[f'{name}_{suffix}']={k:paired(per[lt],per[rt],k,seed=712046+sum(map(ord,name+suffix+k))) for k in metric_keys}
 out={'protocol':{'panel_size':64,'relative_update':update,'native':'MAR18/DDPM50/CFG1/temperature1',
   'seeds':sorted(set(seeds)),'models':tags,'CI':'paired source-cluster bootstrap recomputed from exact per-motion values'},
   'summaries_by_seed':summaries_by_seed,'paired_contrasts':contrasts,'per_motion':per,
   'note':'FID and embedding metrics are model-level finite-panel estimates; paired geometric/physical contrasts are recomputed directly from per-motion values.'}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'out':str(a.out),'models':tags,'seeds':sorted(set(seeds)),'paired_contrasts':len(contrasts)},indent=2))
if __name__=='__main__':main()
