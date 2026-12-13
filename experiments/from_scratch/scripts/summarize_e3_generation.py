#!/usr/bin/env python3
"""Paired across-seed and source-cluster summaries for E3 native generation."""
import argparse, json, re
from pathlib import Path
import numpy as np

METRICS=['coverage_fraction','contact_motion_speed_cm_s','ep_duration_s','ep_net_disp_cm',
 'ep_slow_speed_cm_s','ep_fast_jitter_rms_cm','ep_accel_cm_s2','root_speed_cm_s',
 'swing_speed_cm_s','flat_floating_mm','sole_pen_gt1mm','sole_pen_gt5mm',
 'sole_pen_mean_mm','joint_all_pen_gt1mm','joint_foot_pen_gt1mm','joint_foot_pen_mean_mm']

def cluster(mid):
    return mid[1:] if len(mid)==7 and mid.startswith('M') and mid[1:].isdigit() else mid

def load_eval(path):
    p=path/'phase7_per_motion.json'
    if not p.exists(): return None
    return json.loads(p.read_text())

def rows_by_seed(root,mode,seeds):
    out={}
    for seed in seeds:
        data=load_eval(root/f'{mode}_seed{seed}')
        if data is not None: out[seed]=data
    return out

def make_pairs(left,right,tag_l,tag_r,key):
    paired=[]
    for seed in sorted(set(left)&set(right)):
      if tag_l not in left[seed] or tag_r not in right[seed]:continue
      lrows=left[seed][tag_l]; rrows=right[seed][tag_r]
      rmap={r['motion_id']:r for r in rrows}
      for l in lrows:
        r=rmap.get(l['motion_id']); a=l.get(key);b=r.get(key) if r else None
        if a is None or b is None or not np.isfinite(a) or not np.isfinite(b):continue
        paired.append({'seed':seed,'motion_id':l['motion_id'],'cluster':cluster(l['motion_id']),
          'left':float(a),'right':float(b),'delta':float(a)-float(b)})
    if not paired:return {'n_seed_motion_pairs':0,'n_source_clusters':0}
    groups={}
    for r in paired:groups.setdefault(r['cluster'],[]).append(r)
    ids=sorted(groups);delta=np.asarray([np.mean([x['delta'] for x in groups[i]]) for i in ids])
    rng=np.random.default_rng(712046+sum(map(ord,tag_l+tag_r+key)))
    bs=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
    return {'mean_left':float(np.mean([r['left'] for r in paired])),
      'mean_right':float(np.mean([r['right'] for r in paired])),
      'mean_delta_left_minus_right':float(delta.mean()),
      'ci95':np.percentile(bs,[2.5,97.5]).tolist(),
      'n_seed_motion_pairs':len(paired),'n_source_clusters':len(ids),
      'n_seeds':len({r['seed'] for r in paired}),
      'cluster_rule':'pair same motion and seed first; then cluster mirrored M######/###### source IDs; bootstrap source clusters with seed pairing retained'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[712046,712047]);a=p.parse_args()
    direct=rows_by_seed(a.run_root,'direct_z0',a.seeds); original=rows_by_seed(a.run_root,'original_pretrained',a.seeds)
    tags=['shared_initializer_101000_mardm','shared_initializer_101000_ema_mardm']
    tags += [f'{arm}_plus10000_{weight}' for arm in 'ABC' for weight in ('mardm','ema_mardm')]
    contrasts={}
    wanted=[('B_minus_A','B_plus10000','A_plus10000'),('C_minus_A','C_plus10000','A_plus10000'),('B_minus_C','B_plus10000','C_plus10000')]
    for weight in ('mardm','ema_mardm'):
      for name,lbase,rbase in wanted:
        lk=f'{lbase}_{weight}';rk=f'{rbase}_{weight}'
        contrasts[f'{name}_{weight}']={m:make_pairs(direct,direct,lk,rk,m) for m in METRICS}
      for arm in 'ABC':
        lk=f'{arm}_plus10000_{weight}';rk=f'shared_initializer_101000_{weight}'
        contrasts[f'{arm}_minus_initializer_{weight}']={m:make_pairs(direct,direct,lk,rk,m) for m in METRICS}
    for weight in ('mardm','ema_mardm'):
      lk=f'shared_initializer_101000_{weight}';rk=f'original_pretrained_{weight}'
      contrasts[f'initializer_minus_original_{weight}']={m:make_pairs(direct,original,lk,rk,m) for m in METRICS}
    quality={}
    for mode,src in [('direct_z0',direct),('original_pretrained',original)]:
      for seed in sorted(src):
        q=load_eval(a.run_root/f'{mode}_seed{seed}')
        sm=json.loads((a.run_root/f'{mode}_seed{seed}'/'phase7_eval_summary.json').read_text())['summaries']
        quality[str(seed)]={tag:sm.get(tag,{}) for tag in sm}
    out={'protocol':{'native':'MAR=18 DDPM=50 CFG=1 temperature=1','seeds':a.seeds,
      'panel':'stratified 256 motion development panel','raw_and_ema':True,
      'bootstrap':'10,000 paired source-cluster resamples; pair seed and motion before grouping mirrored IDs'},
      'metrics':METRICS,'paired_contrasts':contrasts,'quality_by_seed':quality}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'out':str(a.out),'direct_seeds':sorted(direct),'original_seeds':sorted(original)},indent=2))
if __name__=='__main__':main()
