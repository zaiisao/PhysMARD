#!/usr/bin/env python3
"""Merge E3 reconstruction milestones and recompute paired source-cluster CIs."""
import argparse, json
from pathlib import Path
import numpy as np

META={'motion_id','category','context','timestep','length_frames','selected_tokens','valid_tokens'}

def cluster(mid):
    return mid[1:] if len(mid)==7 and mid.startswith('M') and mid[1:].isdigit() else mid

def paired(rows_a,rows_b,key,seed,n_boot=10000):
    b={(r['motion_id'],r['context'],r['timestep']):r for r in rows_b}; groups={}
    for ra in rows_a:
        rb=b.get((ra['motion_id'],ra['context'],ra['timestep']))
        if rb is None: continue
        va,vb=ra.get(key),rb.get(key)
        if va is None or vb is None or not np.isfinite(va) or not np.isfinite(vb): continue
        groups.setdefault(cluster(ra['motion_id']),[]).append(float(va)-float(vb))
    ids=sorted(groups)
    if not ids:return {'n_source_clusters':0}
    means=np.asarray([np.mean(groups[i]) for i in ids]);rng=np.random.default_rng(seed)
    boot=means[rng.integers(0,len(ids),(n_boot,len(ids)))].mean(1)
    return {'mean_delta':float(means.mean()),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),
      'n_source_clusters':len(ids),'n_paired_motion_context_rows':sum(map(len,groups.values())),
      'cluster_rule':'pair exact motion/context/timestep; group mirrored M###### IDs; bootstrap source clusters'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--intermediate',type=Path,required=True);p.add_argument('--final',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    x=json.loads(a.intermediate.read_text());y=json.loads(a.final.read_text())
    rows={**x['per_motion'],**y['per_motion']};tags=list(rows)
    metrics=sorted(set.intersection(*(set(r)-META for rs in rows.values() for r in rs)))
    contexts=[('partial',0),('all_mask',0),('all_mask',24)];contrasts={}
    for suffix in ('raw','ema'):
      for update in (1000,3000,10000):
        for arm in 'ABC':
          left=f'{arm}_u{update}_{suffix}';right=f'initializer_{suffix}'
          if left in rows:
            contrasts[f'{arm}_u{update}_minus_initializer_{suffix}']={ctx+f'_t{t}':{m:paired([r for r in rows[left] if r['context']==ctx and r['timestep']==t],[r for r in rows[right] if r['context']==ctx and r['timestep']==t],m,1000+update+sum(map(ord,arm+suffix+ctx+m))) for m in metrics} for ctx,t in contexts}
        for label,la,ra in [('B_minus_A','B','A'),('C_minus_A','C','A'),('B_minus_C','B','C')]:
          left=f'{la}_u{update}_{suffix}';right=f'{ra}_u{update}_{suffix}'
          if left in rows and right in rows:
            contrasts[f'{label}_u{update}_{suffix}']={ctx+f'_t{t}':{m:paired([r for r in rows[left] if r['context']==ctx and r['timestep']==t],[r for r in rows[right] if r['context']==ctx and r['timestep']==t],m,1000+update+sum(map(ord,label+suffix+ctx+m))) for m in metrics} for ctx,t in contexts}
    out={'source_evaluations':[str(a.intermediate),str(a.final)],'heldout_ids':x['heldout_motion_ids'],'calibration_ids':x['calibration_motion_ids'],
      'contexts':x['contexts'],'metrics':metrics,'checkpoints':{**x['checkpoints'],**y['checkpoints']},'device':y['device'],
      'per_motion':rows,'paired_source_cluster_contrasts':contrasts,
      'note':'All milestone deltas recomputed from saved per-motion records, paired by motion, context and timestep. See inputs for normalization, fixed-noise provenance and checkpoint details.'}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'out':str(a.out),'tags':len(rows),'contrasts':len(contrasts),'metrics':len(metrics)}))
if __name__=='__main__':main()
