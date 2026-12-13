#!/usr/bin/env python3
"""Score E3 generated motions with B6-independent geometric/temporal metrics."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.from_scratch.scripts.score_stage6_geometric_metrics import score_motion
from utils.motion_process import recover_from_ric

def boot(rows_a,rows_b,key,seed=3407,n=5000):
    def by_motion(rows):
        d={}
        for r in rows:
          mid=r['motion_id'];cluster=mid[1:] if len(mid)==7 and mid.startswith('M') and mid[1:].isdigit() else mid
          value=r.get(key); value=value.get('median') if isinstance(value,dict) else value
          if value is not None and np.isfinite(float(value)):
            d.setdefault(cluster,[]).append(float(value))
        return {k:float(np.mean(v)) for k,v in d.items()}
    a=by_motion(rows_a);b=by_motion(rows_b);ids=sorted(set(a)&set(b))
    if not ids:return {'n_motion_clusters':0}
    delta=np.asarray([a[i]-b[i] for i in ids]);rng=np.random.default_rng(seed)
    draws=delta[rng.integers(0,len(ids),(n,len(ids)))].mean(1)
    return {'mean_delta':float(delta.mean()),'ci95':np.percentile(draws,[2.5,97.5]).tolist(),'n_motion_clusters':len(ids)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--generation-dir',action='append',type=Path,default=[])
    p.add_argument('--generation-file',action='append',type=Path,default=[])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:2');a=p.parse_args()
    data=Path('/disk4/jaehoon/HumanML3D');ref=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
    train_mean=np.load(data/'Mean.npy');train_std=np.load(data/'Std.npy')
    ev_mean=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy');ev_std=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
    refz=np.load(ref,allow_pickle=False);lengths=refz['lengths'].astype(int);ids=refz['motion_ids'].tolist();cats=refz['categories'].tolist()
    recorded=(refz['normalized_motions']*ev_std+ev_mean).astype(np.float32)
    # Frozen AE reconstruction reference on the exact same recorded panel.
    from models.AE import AE_models
    device=torch.device(a.device); ae=AE_models['AE_Model'](input_width=67).to(device).eval().requires_grad_(False)
    ae.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False)['ae'])
    nrm=((recorded-train_mean)/train_std).astype(np.float32)
    for i,L in enumerate(lengths):nrm[i,L:]=0
    with torch.no_grad():
      rec=ae.decode(ae.encode(torch.as_tensor(nrm,device=device))).cpu().numpy()*train_std+train_mean
    refs={}
    for name,features in [('recorded',recorded),('frozen_AE_reconstruction',rec)]:
      refs[name]=[]
      for i,L in enumerate(lengths): refs[name].append({'motion_id':ids[i],'category':cats[i],**score_motion(features[i],int(L))})
    if not a.generation_dir and not a.generation_file: p.error('provide --generation-dir or --generation-file')
    all_rows=[]
    sources=[(p,re.search(r'seed(\d+)',str(p)).group(1) if re.search(r'seed(\d+)',str(p)) else '-1') for p in a.generation_file]
    for gd in a.generation_dir:
      sources.extend((p,re.search(r'seed(\d+)',str(gd)).group(1) if re.search(r'seed(\d+)',str(gd)) else '-1') for p in sorted(gd.rglob('*.npz')))
    for path,seed_str in sources:
      seed=int(seed_str)
      if path.name.endswith('_latents.npz'):continue
      z=np.load(path,allow_pickle=False)
      if 'train_normalized_motions' not in z:continue
      feats=z['train_normalized_motions']*train_std+train_mean;ll=z['lengths'].astype(int)
      mids=z['motion_ids'].tolist();tag=path.stem.replace('_256','')
      for i,mid in enumerate(mids):
        try: ri=ids.index(mid)
        except ValueError: continue
        scored=score_motion(feats[i],int(ll[i])); extra={}
        with torch.no_grad():
          joints=recover_from_ric(torch.as_tensor(feats[i:i+1,:int(ll[i])],dtype=torch.float32),22)[0].numpy()
        joint_v=np.linalg.norm(np.diff(joints,axis=0)*20.0,axis=-1)
        joint_a=np.linalg.norm(np.diff(joints,n=2,axis=0)*400.0,axis=-1)
        for name,arr in [('joint_speed_m_s',joint_v),('joint_acceleration_m_s2',joint_a)]:
          extra[f'{name}_mean']=float(np.mean(arr));extra[f'{name}_p90']=float(np.percentile(arr,90));extra[f'{name}_p95']=float(np.percentile(arr,95))
        for th in ['5mm','10mm','20mm','40mm','60mm']:
          gp=scored['ground_proximity_sensitivity'][th]
          extra[f'near_{th}_horizontal_speed_cm_s']=gp['near_plane_horizontal_speed_cm_s']['median']
          extra[f'near_{th}_episode_displacement_cm']=gp['episode_net_displacement_cm']['median']
          extra[f'near_{th}_episode_duration_s']=gp['episode_duration_s']['median']
          extra[f'near_{th}_episode_count']=gp['episode_count']
        all_rows.append({'tag':tag,'seed':seed,'motion_id':mid,'category':cats[ri],
          'length_frames':int(ll[i]),'duration_seconds':float(ll[i])/20.0,**scored,**extra})
    metric_keys=['penetration_fraction','penetration_fraction_gt_5mm','root_horizontal_speed_cm_s',
      'foot_horizontal_speed_cm_s','foot_vertical_speed_cm_s','high_frequency_foot_position_rms_cm',
      'root_foot_cancellation_efficiency','root_net_displacement_cm','root_relative_pose_amplitude_rms_cm',
      'joint_acceleration_rms_m_s2','joint_speed_m_s_mean','joint_speed_m_s_p90','joint_speed_m_s_p95',
      'joint_acceleration_m_s2_mean','joint_acceleration_m_s2_p90','joint_acceleration_m_s2_p95']+[f'near_{th}_{suffix}' for th in ['5mm','10mm','20mm','40mm','60mm']
        for suffix in ['horizontal_speed_cm_s','episode_displacement_cm','episode_duration_s','episode_count']]
    summary={}
    for tag in sorted({r['tag'] for r in all_rows}):
      rows=[r for r in all_rows if r['tag']==tag]; summary[tag]={}
      for key in metric_keys:
        vals=[]
        for r in rows:
          x=r.get(key); x=x.get('median') if isinstance(x,dict) else x
          if x is not None and np.isfinite(float(x)): vals.append(float(x))
        summary[tag][key]={'mean_motion_median':float(np.mean(vals)) if vals else None,'n_motion_seed_rows':len(vals)}
      summary[tag]['ground_proximity']={}
      for th in ['5mm','10mm','20mm','40mm','60mm']:
        episode_durations=[r['ground_proximity_sensitivity'][th]['episode_duration_s']['median'] for r in rows
          if r['ground_proximity_sensitivity'][th]['episode_duration_s']['median'] is not None]
        summary[tag]['ground_proximity'][th]={
          'transition_coverage_mean':float(np.mean([r['ground_proximity_sensitivity'][th]['frame_transition_coverage'] for r in rows])),
          'near_plane_speed_cm_s_mean_motion_median':summary[tag][f'near_{th}_horizontal_speed_cm_s']['mean_motion_median'],
          'episodes_per_motion_mean':float(np.mean([r['ground_proximity_sensitivity'][th]['episode_count'] for r in rows])),
          'episode_duration_s_mean_motion_median':float(np.mean(episode_durations)) if episode_durations else None,
          'episode_net_displacement_cm_mean_motion_median':summary[tag][f'near_{th}_episode_displacement_cm']['mean_motion_median']}
      summary[tag]['duration_strata']={}
      for stratum,pred in [('short_lt3s',lambda r:r['duration_seconds']<3),
        ('medium_3to6s',lambda r:3<=r['duration_seconds']<6),('long_ge6s',lambda r:r['duration_seconds']>=6)]:
        sr=[r for r in rows if pred(r)]; sm={}
        for key in metric_keys:
          vals=[]
          for r in sr:
            x=r.get(key); x=x.get('median') if isinstance(x,dict) else x
            if x is not None and np.isfinite(float(x)): vals.append(float(x))
          sm[key]={'mean_motion_median':float(np.mean(vals)) if vals else None,'n_motion_seed_rows':len(vals)}
        summary[tag]['duration_strata'][stratum]={'n_motion_seed_rows':len(sr),'metrics':sm}
    contrasts={}; bytag={t:[r for r in all_rows if r['tag']==t] for t in summary}
    for update in sorted({int(m.group(1)) for tag in summary for m in [re.fullmatch(r'A_plus(\d+)_(?:ema_)?mardm',tag)] if m}):
      arms={a:f'{a}_plus{update}' for a in 'ABC'}
      for suffix in ('mardm','ema_mardm'):
        for left,right in [('B','A'),('C','A'),('B','C')]:
          la=f'{arms[left]}_{suffix}';ra=f'{arms[right]}_{suffix}'
          if la not in bytag or ra not in bytag:continue
          contrast={k:boot(bytag[la],bytag[ra],k,seed=3407+sum(map(ord,left+right+suffix+k))) for k in metric_keys}
          contrast['duration_strata']={}
          for stratum,pred in [('short_lt3s',lambda r:r['duration_seconds']<3),
            ('medium_3to6s',lambda r:3<=r['duration_seconds']<6),('long_ge6s',lambda r:r['duration_seconds']>=6)]:
            aa=[r for r in bytag[la] if pred(r)];bb=[r for r in bytag[ra] if pred(r)]
            contrast['duration_strata'][stratum]={k:boot(aa,bb,k,seed=731+sum(map(ord,left+right+suffix+k+stratum))) for k in metric_keys}
          contrasts[f'{left}-{right}_u{update}_{suffix}']=contrast
        base=next((t for t in bytag if t in (f'baseline_101000_{suffix}',f'shared_initializer_101000_{suffix}')),None)
        for arm in 'ABC':
          tag=f'{arms[arm]}_{suffix}'
          if tag in bytag and base is not None:
            contrast={k:boot(bytag[tag],bytag[base],k,seed=3407+sum(map(ord,arm+suffix+k))) for k in metric_keys}
            contrast['duration_strata']={}
            for stratum,pred in [('short_lt3s',lambda r:r['duration_seconds']<3),
              ('medium_3to6s',lambda r:3<=r['duration_seconds']<6),('long_ge6s',lambda r:r['duration_seconds']>=6)]:
              aa=[r for r in bytag[tag] if pred(r)];bb=[r for r in bytag[base] if pred(r)]
              contrast['duration_strata'][stratum]={k:boot(aa,bb,k,seed=731+sum(map(ord,arm+suffix+k+stratum))) for k in metric_keys}
            contrasts[f'{arm}-initializer_u{update}_{suffix}']=contrast
    out={'coordinate_convention':'HumanML3D RIC world coordinates, metres; Y-up; support plane y=0; 20 FPS',
      'metric_source':'score_stage6_geometric_metrics.score_motion; no B6 state, contact label, or framewise reference mask is used for generated motions',
      'ground_proximity_interpretation':'Thresholded geometric proxy only; proximity does not establish load-bearing contact.',
      'bootstrap_cluster_rule':'Remove a leading M from six-digit HumanML3D IDs to group mirrored variants; repeated source motion IDs/caption subclips share a cluster.',
      'reference_motion_ids':ids,'reference_metrics':refs,'per_motion':all_rows,'summary':summary,
      'paired_source_motion_cluster_bootstrap':contrasts}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'output':str(a.out),'generation_tags':sorted(summary)},indent=2))
if __name__=='__main__':main()
