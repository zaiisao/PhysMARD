#!/usr/bin/env python3
"""Compute paired source-motion-cluster contrasts from E3 reconstruction rows."""
import argparse,json
from pathlib import Path
import numpy as np

META={'motion_id','category','context','timestep','length_frames','selected_tokens','valid_tokens'}

def cluster(mid):
    return mid[1:] if len(mid)==7 and mid.startswith('M') and mid[1:].isdigit() else mid

def paired(rows_a,rows_b,key,seed,n_boot=10000):
    b={(r['motion_id'],r['context'],r['timestep']):r for r in rows_b}
    d={}
    for ra in rows_a:
      rb=b.get((ra['motion_id'],ra['context'],ra['timestep']))
      if rb is None:continue
      va,vb=ra.get(key),rb.get(key)
      if va is None or vb is None or not np.isfinite(va) or not np.isfinite(vb):continue
      d.setdefault(cluster(ra['motion_id']),[]).append(float(va)-float(vb))
    ids=sorted(d)
    if not ids:return {'n_source_clusters':0}
    means=np.asarray([np.mean(d[i]) for i in ids]);rng=np.random.default_rng(seed)
    boot=means[rng.integers(0,len(ids),(n_boot,len(ids)))].mean(1)
    return {'mean_delta':float(means.mean()),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),
      'n_source_clusters':len(ids),'n_paired_motion_context_rows':sum(len(d[i]) for i in ids),
      'cluster_rule':'same motion/context/timestep paired first; then mirrored M######/###### IDs grouped; source clusters resampled'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 src=json.loads(a.input.read_text()); rows=src['per_motion'];tags=sorted(rows)
 contexts=[('partial',0),('all_mask',0),('all_mask',24)]
 metrics=sorted(set.intersection(*(set(r)-META for tag in tags for r in rows[tag])))
 pairs=[]
 for suffix in ('raw','ema'):
  for arm in 'ABC':
   for update in (1000,3000):
    tag=f'{arm}_u{update}_{suffix}'
    if tag in rows:pairs.append((f'{arm}_u{update}_{suffix}_minus_initializer_{suffix}',tag,f'initializer_{suffix}'))
  for update in (1000,3000):
   for name,left,right in [('B_minus_A','B','A'),('C_minus_A','C','A'),('B_minus_C','B','C')]:
    l=f'{left}_u{update}_{suffix}';r=f'{right}_u{update}_{suffix}'
    if l in rows and r in rows:pairs.append((f'{name}_u{update}_{suffix}',l,r))
 contrasts={}
 for name,l,r in pairs:
   contrasts[name]={}
   for ctx,t in contexts:
    la=[x for x in rows[l] if x['context']==ctx and x['timestep']==t]
    ra=[x for x in rows[r] if x['context']==ctx and x['timestep']==t]
    contrasts[name][f'{ctx}_t{t}']={m:paired(la,ra,m,seed=721+update_seed(name,ctx,t,m)) for m in metrics}
 out={'source_evaluation':str(a.input),'heldout_ids':src['heldout_motion_ids'],
  'calibration_ids':src['calibration_motion_ids'],'metrics':metrics,
  'paired_source_cluster_contrasts':contrasts,
  'raw_summary':src['summary'],'device':src['device'],
  'note':'All raw per-motion rows and checkpoint hashes are preserved in the source evaluation JSON.'}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'out':str(a.out),'contrasts':len(contrasts),'metrics':len(metrics)},indent=2))

def update_seed(*parts):return sum(map(ord,''.join(map(str,parts))))

if __name__=='__main__':main()
