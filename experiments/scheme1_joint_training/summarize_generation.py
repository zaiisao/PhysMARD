#!/usr/bin/env python3
"""Paired motion-cluster summaries for the Scheme 1 +1k native screen."""
import argparse,csv,json,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np

METRICS=['fixed_stick_speed_mps','fixed_contact_height_abs_m','fixed_air_height_m','fixed_air_speed_mps','root_path_m','root_vertical_range_m','pose_rms_m','pose_temporal_rms_m','near_floor_speed_mps','near_floor_fraction','joint_penetration_gt1mm','joint_penetration_max_m','airborne_fraction','interval_left_ball_speed_mps','interval_left_clearance_m','outside_left_ball_speed_mps','clip_alignment','matching_distance']

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def cluster_ci(values,seed=240616,nboot=4000):
 x=np.asarray(values,dtype=float);x=x[np.isfinite(x)]
 if not len(x):return [float('nan')]*3
 rng=np.random.default_rng(seed);boot=np.empty(nboot)
 for i in range(nboot):boot[i]=rng.choice(x,size=len(x),replace=True).mean()
 return [float(x.mean()),float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 rows=[];archives=[];run_manifests=[]
 for arm in ('J0','J1','J2','J3'):
  d=root/'generation'/arm
  for variant in ('raw','ema'):
   p=d/f'{arm}_{variant}_step1000_per_case.csv'
   if not p.exists():raise FileNotFoundError(p)
   with p.open(newline='') as f: rr=list(csv.DictReader(f))
   for r in rr:
    for k in ('step','panel_index','seed'):r[k]=int(r[k])
    for k,v in list(r.items()):
     if k not in ('arm','variant','motion_id','plan','category','caption'):
      try:r[k]=float(v)
      except (ValueError,TypeError):pass
    rows.append(r)
   archive=p.with_name(p.stem.replace('_per_case','_generated')+'.npz')
   archives.append({'path':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive)})
   manifest_path=p.with_name(p.stem.replace('_per_case','_manifest')+'.json')
   run_manifests.append({'path':str(manifest_path),'sha256':sha(manifest_path),'manifest':json.loads(manifest_path.read_text())})
 # Per-case data are compact and retain exact paired values.
 with (out/'per_case.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 key=lambda r:(r['arm'],r['variant'],r['motion_id'],r['seed'],r['plan'])
 grouped={key(r):r for r in rows};motions=sorted({r['motion_id'] for r in rows})
 arms={'J0':'frozen posterior, native','J1':'frozen posterior, native + physics','J2':'joint posterior, no physics','J3':'joint posterior, native + physics'}
 arm_summary=[]
 for arm in arms:
  for variant in ('raw','ema'):
   for plan in ('natural','stick','slide','air'):
    z=[r for r in rows if r['arm']==arm and r['variant']==variant and r['plan']==plan]
    if z: arm_summary.append({'arm':arm,'arm_description':arms[arm],'variant':variant,'plan':plan,'n':len(z),**{m:float(np.nanmean([r[m] for r in z if m in r])) for m in METRICS if any(m in r for r in z)}})
 with (out/'arm_summary.csv').open('w',newline='') as f:
  fields=[]
  for r in arm_summary:
   for k in r:
    if k not in fields:fields.append(k)
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(arm_summary)
 # Each seed is retained within a source-motion cluster. Bootstrap resamples motions only.
 def motion_diffs(arm_a,arm_b,variant,metric,plan=None,kind='level'):
  outv=[]
  for motion in motions:
   seed_values=[]
   for seed in (2026121501,2026121502):
    if kind=='level':
     ra=grouped.get((arm_a,variant,motion,seed,plan));rb=grouped.get((arm_b,variant,motion,seed,plan))
     if ra and rb:seed_values.append(float(ra[metric]-rb[metric]))
    else:
     # Interaction in requested-plan contrast: (slide-stick) or (air-stick).
     high='slide' if kind=='slide_stick' else 'air'
     ha=grouped.get((arm_a,variant,motion,seed,high));sa=grouped.get((arm_a,variant,motion,seed,'stick'))
     hb=grouped.get((arm_b,variant,motion,seed,high));sb=grouped.get((arm_b,variant,motion,seed,'stick'))
     if ha and sa and hb and sb:seed_values.append((float(ha[metric]-sa[metric]))-(float(hb[metric]-sb[metric])))
   if seed_values:outv.append((motion,float(np.mean(seed_values))))
  return outv
 contrasts=[];per_motion=[]
 responsiveness=[]
 arm_pairs=[('J1','J0'),('J2','J0'),('J3','J0'),('J3','J1')]
 for arm in arms:
  for va in ('raw','ema'):
   for kind,high,metric in [('slide_minus_stick','slide','interval_left_ball_speed_mps'),('air_minus_stick','air','interval_left_clearance_m')]:
    vals=[]
    for motion in motions:
     seedvals=[]
     for seed in (2026121501,2026121502):
      hi=grouped.get((arm,va,motion,seed,high));st=grouped.get((arm,va,motion,seed,'stick'))
      if hi and st:seedvals.append(float(hi[metric]-st[metric]))
     if seedvals:vals.append((motion,float(np.mean(seedvals))))
    est=cluster_ci([x[1] for x in vals],seed=2026121590+len(responsiveness))
    responsiveness.append({'arm':arm,'variant':va,'contrast':kind,'metric':metric,'mean_difference':est[0],'ci95_low':est[1],'ci95_high':est[2],'n_source_motions':len(vals),'positive_motion_fraction':float(np.mean([x[1]>0 for x in vals]))})
    for motion,value in vals:per_motion.append({'variant':va,'contrast':arm,'kind':kind,'plan':'within-arm requested-plan contrast','metric':metric,'motion_id':motion,'difference':value})
 for va in ('raw','ema'):
  for hi,lo in arm_pairs:
   for metric in ('fixed_stick_speed_mps','fixed_contact_height_abs_m','root_path_m','pose_rms_m','near_floor_speed_mps','joint_penetration_gt1mm','airborne_fraction','clip_alignment','matching_distance'):
    for plan in ('natural','stick','slide','air'):
     vals=motion_diffs(hi,lo,va,metric,plan=plan)
     if not vals:continue
     est=cluster_ci([x[1] for x in vals],seed=2026121600+len(contrasts))
     contrasts.append({'variant':va,'contrast':f'{hi}-{lo}','kind':'plan_level','plan':plan,'metric':metric,'mean_difference':est[0],'ci95_low':est[1],'ci95_high':est[2],'n_source_motions':len(vals),'positive_motion_fraction':float(np.mean([x[1]>0 for x in vals]))})
     for motion,value in vals:per_motion.append({'variant':va,'contrast':f'{hi}-{lo}','kind':'plan_level','plan':plan,'metric':metric,'motion_id':motion,'difference':value})
   for kind,metric in [('slide_stick','interval_left_ball_speed_mps'),('air_stick','interval_left_clearance_m')]:
    vals=motion_diffs(hi,lo,va,metric,kind=kind)
    est=cluster_ci([x[1] for x in vals],seed=2026121650+len(contrasts))
    contrasts.append({'variant':va,'contrast':f'{hi}-{lo}','kind':kind,'plan':'paired requested-plan contrast','metric':metric,'mean_difference':est[0],'ci95_low':est[1],'ci95_high':est[2],'n_source_motions':len(vals),'positive_motion_fraction':float(np.mean([x[1]>0 for x in vals]))})
    for motion,value in vals:per_motion.append({'variant':va,'contrast':f'{hi}-{lo}','kind':kind,'plan':'paired requested-plan contrast','metric':metric,'motion_id':motion,'difference':value})
 for name,data in [('paired_contrasts.csv',contrasts),('plan_responsiveness.csv',responsiveness),('per_motion_differences.csv',per_motion)]:
  with (out/name).open('w',newline='') as f:
   fields=[]
   for r in data:
    for k in r:
     if k not in fields:fields.append(k)
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
 manifest={'panel_motions':motions,'seed_values':[2026121501,2026121502],'plans':['natural','shifted','stick','slide','air'],'sampler':'native p_sample_loop; MAR=18; CFG=4.5; temperature=1','raw_ema':'separate evaluation; the checkpoint delta and EMA/raw weights are read from the saved +1000 artifacts','bootstrap':'4,000 source-motion-cluster bootstrap draws; seed pair averaged within each source motion before resampling','input_archives':archives,'evaluation_manifests':run_manifests,'input_per_case_files':[str(root/'generation'/arm/f'{arm}_{v}_step1000_per_case.csv') for arm in arms for v in ('raw','ema')],'semantic_scoring':'existing HumanML3D evaluator CLIP alignment and matching distance'}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps({'records':len(rows),'motions':len(motions),'contrasts':len(contrasts),'out':str(out)},indent=2))

if __name__=='__main__':main()
