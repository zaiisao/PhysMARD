#!/usr/bin/env python3
"""Align per-motion evaluator rows and summarize paired native generations."""
import argparse,csv,json,re,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np

METRICS=('r_precision_top1','r_precision_top2','r_precision_top3','matching_distance','clip_cosine',
 'fixed_plan_sticking_speed_mps','fixed_plan_nonsticking_speed_mps','independent_near_ground_speed_mps',
 'root_travel_m','root_speed_rms_mps','swing_foot_speed_mps','pose_amplitude_m',
 'ground_penetration_fraction','maximum_penetration_m','bone_length_temporal_sd_m')

def source_cluster(motion_id):
 m=re.search(r'(\d+)$',motion_id)
 return m.group(1) if m else motion_id

def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--bootstrap',type=int,default=4000);a=p.parse_args()
 root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 rows=[];semantic=[];summaries={}
 for arm in 'ABC':
  d=root/f'generation_arm_{arm}'
  with (d/'per_motion.csv').open(newline='') as f: block=list(csv.DictReader(f))
  if not block:raise RuntimeError(f'empty rows for arm {arm}')
  groups=defaultdict(list)
  for r in block:groups[(r['weight_variant'],r['condition_mode'],r['seed'])].append(r)
  for key,rr in groups.items():
   lengths=np.array([int(q['length_frames']) for q in rr]);order=np.argsort(lengths)[::-1];rank=np.argsort(order)
   for col in ('r_precision_top1','r_precision_top2','r_precision_top3','matching_distance'):
    old=[q[col] for q in rr]
    for i,q in enumerate(rr):q[col]=old[int(rank[i])]
  rows.extend(block)
  summaries[arm]=json.loads((d/'summary.json').read_text())
  semantic.extend(summaries[arm]['semantic'])
 # Verify panel, seed and condition matching across arms.
 base={(r['motion_id'],r['condition_mode'],r['seed'],r['weight_variant']) for r in rows if r['arm']=='A'}
 for arm in 'BC':
  found={(r['motion_id'],r['condition_mode'],r['seed'],r['weight_variant']) for r in rows if r['arm']==arm}
  if found!=base:raise RuntimeError(f'unmatched evaluation keys for arm {arm}')
 with (out/'per_motion.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 with (out/'panel_semantics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(semantic[0]),lineterminator='\n');w.writeheader();w.writerows(semantic)
 aggregate=[]
 for key in sorted({(r['arm'],r['weight_variant'],r['condition_mode']) for r in rows}):
  rr=[r for r in rows if (r['arm'],r['weight_variant'],r['condition_mode'])==key]
  for metric in METRICS:
   v=np.asarray([float(r[metric]) for r in rr if r[metric] not in ('','nan','NaN')],float)
   if len(v):aggregate.append(dict(arm=key[0],weight_variant=key[1],condition_mode=key[2],metric=metric,n_values=len(v),mean=float(v.mean()),median=float(np.median(v))))
 with (out/'metric_summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(aggregate[0]),lineterminator='\n');w.writeheader();w.writerows(aggregate)
 # Average the two seed-paired differences within source cluster, then bootstrap clusters.
 index={(r['arm'],r['weight_variant'],r['condition_mode'],r['motion_id'],r['seed']):r for r in rows}
 rng=np.random.default_rng(20261218);contrasts=[]
 for variant in ('raw','ema'):
  for mode in ('posterior_conditioned','text_only'):
   for metric in METRICS:
    for label,xa,ya in (('B-A','B','A'),('C-A','C','A'),('C-B','C','B')):
     cluster_values=defaultdict(list)
     for (aa,vv,mm,motion_id,seed),x in index.items():
      if (aa,vv,mm)!=(xa,variant,mode):continue
      y=index.get((ya,variant,mode,motion_id,seed))
      if y is None or x[metric] in ('','nan','NaN') or y[metric] in ('','nan','NaN'):continue
      cluster_values[source_cluster(motion_id)].append(float(x[metric])-float(y[metric]))
     clusters=sorted(cluster_values)
     if not clusters:continue
     vals=np.asarray([np.mean(cluster_values[c]) for c in clusters],float)
     boot=vals[rng.integers(len(vals),size=(a.bootstrap,len(vals)))].mean(axis=1)
     contrasts.append(dict(weight_variant=variant,condition_mode=mode,metric=metric,contrast=label,n_source_clusters=len(vals),mean_difference=float(vals.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
 with (out/'paired_contrasts.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(contrasts[0]),lineterminator='\n');w.writeheader();w.writerows(contrasts)
 refs={'p0':'/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt','ae':'/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar','p3':'/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt','text_motion_evaluator':'/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match/model/finest.tar','clip_evaluator':'/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar','validation_split':'/disk4/jaehoon/HumanML3D/val.txt','motion_mean':'/disk4/jaehoon/HumanML3D/Mean.npy','motion_std':'/disk4/jaehoon/HumanML3D/Std.npy','evaluator_mean':'/home/sogang/.codex/worktrees/prediction-conditioned-transfer/MARDM/utils/eval_mean_std/t2m/eval_mean.npy','evaluator_std':'/home/sogang/.codex/worktrees/prediction-conditioned-transfer/MARDM/utils/eval_mean_std/t2m/eval_std.npy'}
 refs={k:dict(path=v,sha256=sha256(v)) for k,v in refs.items()}
 artifacts={arm:dict(generated_motions=dict(path=str(root/f'generation_arm_{arm}'/'generated_motions.npz'),bytes=(root/f'generation_arm_{arm}'/'generated_motions.npz').stat().st_size,sha256=sha256(root/f'generation_arm_{arm}'/'generated_motions.npz')),checkpoint=summaries[arm]['checkpoint'],checkpoint_sha256=summaries[arm]['checkpoint_sha256']) for arm in 'ABC'}
 (out/'manifest.json').write_text(json.dumps(dict(arms=['A','B','C'],artifacts=artifacts,reference_checkpoints=refs,panel_ids=sorted({r['motion_id'] for r in rows if r['arm']=='A'}),seeds=sorted({int(r['seed']) for r in rows}),conditions=['posterior_conditioned','text_only'],weight_variants=['raw','ema'],settings=dict(mar=18,cfg=4.5,temperature=1.,physical_correction=False),paired_keys_verified=True,source_cluster_rule='trailing numeric motion identifier, stripping caption/mirror prefixes',bootstrap=a.bootstrap,seed=20261218,per_motion_alignment='R-precision and matching distance were emitted in motion-length-sorted order by the evaluator; rows are remapped to the saved validation panel order before per-motion contrasts. Panel means are invariant to this remapping.',generated_arrays_not_copied_to_git=True,small_panel_fid='32-motion FID is exploratory only'),indent=2)+'\n')
if __name__=='__main__':main()
