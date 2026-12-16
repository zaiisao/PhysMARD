#!/usr/bin/env python3
"""Build matched source level attribution tables from completed phases."""
import csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from summarize import ROOT,finite,stats,write
R=ROOT/'results'
def load(p):
    with p.open() as f:return list(csv.DictReader(f))
def mean_by(rows,metric):
    d=defaultdict(list)
    for r in rows:
        v=finite(r.get(metric))
        if v is not None:d[r['id']].append(v)
    return {k:float(np.mean(v)) for k,v in d.items()}
def main():
    tr=load(R/'training_matched/per_case.csv');rv=load(R/'reverse_decoder/reverse_per_case.csv')
    roll=load(R/'rollout/per_case.csv');cfg=load(R/'cfg/per_case.csv')
    stages={}
    for arm in ('J0','J1','J2','J3'):
      base=[r for r in tr if r['arm']==arm and r['step']=='1000' and r['variant']=='ema' and r['split']=='validation']
      for label,est,t in [('GT','GT',''),('AE','AE_reconstruction',''),('S0 physical estimator t25','S0_scheme1_ddim_x1_x0','25'),('S1 direct t25','S1_direct_xstart','25')]:
        stages[arm,label]=[r for r in base if r['estimator']==est and r['physical_timestep']==t]
      for label,ctx,init in [('S2 all mask reverse q','all_mask','q_reference'),('S3 half oracle reverse Gaussian','half_oracle','gaussian')]:
        stages[arm,label]=[r for r in rv if r['arm']==arm and r['context']==ctx and r['initialization']==init and r['reverse_step']=='0']
      for label,cond in [('S4 fixed P3 MAR18','fixed_P3'),('S5 text prior MAR18','text_prior')]:
        stages[arm,label]=[r for r in roll if r['arm']==arm and r['condition']==cond and r['inner']=='DDPM' and r['outer']=='18' and r['mar_pass']=='17']
      for scale in ('1.0','2.0','3.0','4.5'):
        stages[arm,'CFG '+scale+' fixed P3']=[r for r in cfg if r['arm']==arm and r['cfg']==scale]
    metrics=['fixed_stick_support_speed_mps','root_travel_m','whole_body_speed_mps','root_foot_cancellation_ratio','support_height_abs_m','support_ground_penetration_fraction','swing_support_speed_mps','pose_rms_to_reference_m']
    levels=[];diff=[]
    for (arm,stage),rr in stages.items():
      for m in metrics:
        by=mean_by(rr,m);n,mu,lo,hi=stats(list(by.values()))
        levels.append(dict(arm=arm,stage=stage,metric=m,n=n,mean=mu,ci_low=lo,ci_high=hi))
        control={'J1':'J0','J3':'J2'}.get(arm)
        if control:
          other=mean_by(stages[control,stage],m);ds=[by[i]-other[i] for i in by.keys()&other.keys()]
          n,mu,lo,hi=stats(ds);diff.append(dict(arm=arm,control=control,stage=stage,metric=m,n=n,mean_delta=mu,ci_low=lo,ci_high=hi))
    write(R/'attribution_levels.csv',levels);write(R/'attribution_contrasts.csv',diff)
    budget=[]
    for arm in ('J0','J1','J2','J3'):
      m=metrics[0];d={label:mean_by(stages[arm,label],m) for label in ('GT','AE','CFG 1.0 fixed P3','CFG 4.5 fixed P3')}
      ids=set.intersection(*(set(v) for v in d.values()));ids=sorted(ids)
      a=np.array([[d[k][i] for k in d] for i in ids]);g,ae,c1,c45=a.T
      rng=np.random.default_rng(417);boot=a[rng.integers(0,len(a),(4000,len(a)))].mean(1)
      def add(name,v,b):
        budget.append(dict(arm=arm,metric=name,n=len(ids),mean=float(np.mean(v)),ci_low=float(np.quantile(b,.025)),ci_high=float(np.quantile(b,.975))))
      bg,ba,b1,b45=boot.T
      for name,v,b in [('AE minus GT',ae-g,ba-bg),('CFG1 minus AE',c1-ae,b1-ba),('CFG4.5 minus CFG1',c45-c1,b45-b1),('CFG4.5 minus GT',c45-g,b45-bg)]:add(name,v,b)
      den=float(np.mean(c45-g));bd=b45-bg
      for name,num,bnum,denom,bden in [('excess fraction remaining CFG1',np.mean(c1-g),b1-bg,den,bd),('total fraction remaining CFG1',np.mean(c1),b1,np.mean(c45),b45)]:
        if abs(denom)>1e-5 and np.all(np.abs(bden)>1e-5):
          budget.append(dict(arm=arm,metric=name,n=len(ids),mean=float(num/denom),ci_low=float(np.quantile(bnum/bden,.025)),ci_high=float(np.quantile(bnum/bden,.975))))
    write(R/'failure_budget.csv',budget)
    # Fixed source-level paired edit effects.
    ed=load(R/'contact_edits/per_case.csv');groups=defaultdict(dict)
    for r in ed:groups[(r['arm'],r['estimator'],r['edit'])][r['id']]=r
    er=[]
    for (arm,est,edit),by in groups.items():
      ctl={'J1':'J0','J3':'J2'}.get(arm)
      for metric in ('left_pad_speed_delta','left_pad_height_delta','left_pad_inside_rms','left_pad_outside_rms','right_pad_inside_rms','root_inside_rms','upper_body_inside_rms'):
        vals=[float(r[metric]) for r in by.values()];n,mu,lo,hi=stats(vals)
        er.append(dict(arm=arm,control='',estimator=est,edit=edit,metric=metric,n=n,mean_delta=mu,ci_low=lo,ci_high=hi))
        if ctl:
          other=groups[ctl,est,edit];vals=[float(by[i][metric])-float(other[i][metric]) for i in by.keys()&other.keys()]
          n,mu,lo,hi=stats(vals);er.append(dict(arm=arm,control=ctl,estimator=est,edit=edit,metric=metric,n=n,mean_delta=mu,ci_low=lo,ci_high=hi))
    write(R/'contact_edits/summary.csv',er)
    # Short report tables; negative speed differences favor physical training.
    lines=['## Matched quantitative tables','', 'All values use the eight shared validation source motions. Generation seeds are averaged within source. Speed is m/s, travel is m. Intervals are paired 95% source bootstrap intervals.','',
      '| Stage | J0 speed | J1 speed | J2 speed | J3 speed | J1−J0 [CI] | J3−J2 [CI] | J3 travel |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for stage in dict.fromkeys(s for _,s in stages):
      def level(arm,m):return next(x['mean'] for x in levels if x['arm']==arm and x['stage']==stage and x['metric']==m)
      def delta(arm):
        x=next(x for x in diff if x['arm']==arm and x['stage']==stage and x['metric']==metrics[0])
        return f"{x['mean_delta']:+.3f} [{x['ci_low']:+.3f}, {x['ci_high']:+.3f}]"
      lines.append('| '+stage+' | '+' | '.join(f'{level(arm,metrics[0]):.3f}' for arm in ('J0','J1','J2','J3'))+' | '+delta('J1')+' | '+delta('J3')+' | '+f"{level('J3','root_travel_m'):.3f} |")
    lines+=['','### Descriptive sliding budget','', '| Arm | Quantity | Estimate [95% CI] |','|---|---|---:|']
    for r in budget:
      lines.append(f"| {r['arm']} | {r['metric']} | {r['mean']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] |")
    (ROOT/'QUANTITATIVE_TABLES.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
