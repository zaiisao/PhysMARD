#!/usr/bin/env python3
"""Paired source-cluster summaries for the inference-only schedule screen."""
import argparse, csv, json, re
from pathlib import Path
from datetime import datetime
import numpy as np

METRICS = [
    'fixed_stick_support_speed_mps','contact_episode_displacement_m',
    'contact_episode_displacement_max_m','root_speed_mps','root_travel_m',
    'relative_support_speed_mps','root_foot_cancellation_ratio',
    'support_height_abs_m','support_ground_penetration_fraction',
    'support_ground_penetration_max_m','foot_jitter_accel_mps2',
    'swing_support_speed_mps','swing_clearance_m','whole_body_speed_mps',
    'pose_rms_to_reference_m','root_rmse_to_reference_m','foot_rmse_to_reference_m'
]

def read_csv(path):
    with open(path,newline='') as f: return list(csv.DictReader(f))
def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
def fnum(v):
    try:
        x=float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError,ValueError): return np.nan
def cluster_ci(values_by_source, rng, reps=5000):
    keys=[k for k,v in values_by_source.items() if np.isfinite(v)]
    vals=np.asarray([values_by_source[k] for k in keys],dtype=float)
    if not len(vals):return np.nan,np.nan,np.nan,0
    boots=vals[rng.integers(0,len(vals),size=(reps,len(vals)))].mean(axis=1)
    return float(vals.mean()),float(np.quantile(boots,.025)),float(np.quantile(boots,.975)),len(vals)
def summarize_abs(rows,metric,rng):
    grouped={}
    for r in rows:
        v=fnum(r[metric])
        if np.isfinite(v): grouped.setdefault(r['id'],[]).append(v)
    source={k:float(np.mean(v)) for k,v in grouped.items()}
    return cluster_ci(source,rng)
def summarize_delta(rows,base,metric,rng):
    # Preserve matched seed pairing first, then bootstrap source motions as clusters.
    key=lambda r:(r['id'],r['seed'])
    base_map={key(r):fnum(r[metric]) for r in base}
    grouped={}
    for r in rows:
        k=key(r);v=fnum(r[metric]);b=base_map.get(k,np.nan)
        if np.isfinite(v) and np.isfinite(b): grouped.setdefault(r['id'],[]).append(v-b)
    source={k:float(np.mean(v)) for k,v in grouped.items()}
    return cluster_ci(source,rng)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--primary',type=Path,required=True);ap.add_argument('--original',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=read_csv(a.primary/'per_case.csv')+read_csv(a.original/'per_case.csv')
    write_csv(a.out/'per_case.csv',rows)
    rng=np.random.default_rng(20261216)
    arms=sorted(set(r['arm'] for r in rows));conditions=sorted(set((r['arm'],int(r['steps']),r['mode']) for r in rows),key=lambda q:(q[0],q[1],q[2]))
    absolute=[];paired=[];controls=[]
    for arm,n,mode in conditions:
        cur=[r for r in rows if r['arm']==arm and int(r['steps'])==n and r['mode']==mode]
        base=[r for r in rows if r['arm']==arm and int(r['steps'])==50 and r['mode']=='fractional']
        for metric in METRICS:
            mean,lo,hi,nid=summarize_abs(cur,metric,rng)
            absolute.append(dict(arm=arm,steps=n,mode=mode,metric=metric,mean=mean,ci95_low=lo,ci95_high=hi,n_sources=nid,n_rows=len(cur)))
            if not (n==50 and mode=='fractional'):
                d,dl,dh,nd=summarize_delta(cur,base,metric,rng)
                paired.append(dict(arm=arm,steps=n,mode=mode,reference='same_arm_50_fractional',metric=metric,paired_difference=d,ci95_low=dl,ci95_high=dh,n_sources=nd))
        if n==250 and mode=='nearest':
            frac=[r for r in rows if r['arm']==arm and int(r['steps'])==250 and r['mode']=='fractional']
            for metric in METRICS:
                d,dl,dh,nd=summarize_delta(cur,frac,metric,rng)
                controls.append(dict(arm=arm,steps=250,mode='nearest_minus_fractional',metric=metric,paired_difference=d,ci95_low=dl,ci95_high=dh,n_sources=nd))
    write_csv(a.out/'condition_summary.csv',absolute);write_csv(a.out/'paired_differences.csv',paired);write_csv(a.out/'nearest_control_contrasts.csv',controls)
    runtime=[]
    for folder,pattern in [(a.primary,re.compile(r'^(J[023])_(\d+)_(fractional|nearest)_(\d+)\.npz$')),(a.original,re.compile(r'^(MARDM_EPS)_(\d+)_(fractional|nearest)_(\d+)\.npz$'))]:
        by={}
        for p in folder.glob('*.npz'):
            m=pattern.match(p.name)
            if m: by.setdefault((m.group(1),int(m.group(2)),m.group(3)),[]).append((int(m.group(4)),p.stat().st_mtime))
        for (arm,n,mode),items in sorted(by.items()):
            items.sort();delta=(items[-1][1]-items[0][1]) if len(items)>=2 else np.nan
            runtime.append(dict(arm=arm,steps=n,mode=mode,seed_archive_gap_seconds_approx=delta,n_archives=len(items),note='mtime gap between two seed archives; includes scoring/I/O and is approximate sampler wall time'))
    write_csv(a.out/'runtime_estimates.csv',runtime)
    # Combined parity, preserved as supplied numerical tests.
    parity=[]
    for folder in (a.primary,a.original):
        for x in json.loads((folder/'parity.json').read_text()): parity.append(x)
    write_csv(a.out/'parity.csv',parity)
    manifest=dict(primary_input=str(a.primary),original_input=str(a.original),n_motion_sources=len(set(r['id'] for r in rows)),seeds=sorted(set(int(r['seed']) for r in rows)),arms=arms,paired_unit='motion identifier; both seeds averaged within source before source-cluster bootstrap',bootstrap_replicates=5000,bootstrap_seed=20261216,metrics=METRICS,generated_arrays='retained separately on server; not copied here',runtime='archive mtime gaps are approximate and include post-generation scoring and writes')
    (a.out/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('rows',len(rows),'conditions',len(conditions),'arms',arms)
    for arm in arms:
        for n in (50,100,250,500,1000):
            m=next((r for r in absolute if r['arm']==arm and r['steps']==n and r['mode']=='fractional' and r['metric']=='fixed_stick_support_speed_mps'),None)
            if m: print(arm,n,'support_speed',round(m['mean'],4),'CI',round(m['ci95_low'],4),round(m['ci95_high'],4))
if __name__=='__main__':main()
