#!/usr/bin/env python3
"""Score E3 generated motions with B6-independent geometric/temporal metrics."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.from_scratch.scripts.score_stage6_geometric_metrics import score_motion

def boot(rows_a,rows_b,key,seed=3407,n=5000):
    def by_motion(rows):
        d={}
        for r in rows:
          mid=r['motion_id'];cluster=mid[1:] if len(mid)==7 and mid.startswith('M') and mid[1:].isdigit() else mid
          d.setdefault(cluster,[]).append(float(r[key]))
        return {k:float(np.mean(v)) for k,v in d.items()}
    a=by_motion(rows_a);b=by_motion(rows_b);ids=sorted(set(a)&set(b))
    if not ids:return {'n_motion_clusters':0}
    delta=np.asarray([a[i]-b[i] for i in ids]);rng=np.random.default_rng(seed)
    draws=delta[rng.integers(0,len(ids),(n,len(ids)))].mean(1)
    return {'mean_delta':float(delta.mean()),'ci95':np.percentile(draws,[2.5,97.5]).tolist(),'n_motion_clusters':len(ids)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--generation-dir',action='append',type=Path,required=True)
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
    all_rows=[]
    for gd in a.generation_dir:
      m=re.search(r'seed(\d+)',str(gd));seed=int(m.group(1)) if m else -1
      for path in sorted(gd.rglob('*.npz')):
        if path.name.endswith('_latents.npz'):continue
        z=np.load(path,allow_pickle=False)
        if 'train_normalized_motions' not in z:continue
        feats=z['train_normalized_motions']*train_std+train_mean;ll=z['lengths'].astype(int)
        mids=z['motion_ids'].tolist();tag=path.stem.replace('_256','')
        for i,mid in enumerate(mids):
          try: ri=ids.index(mid)
          except ValueError: continue
          all_rows.append({'tag':tag,'seed':seed,'motion_id':mid,'category':cats[ri],**score_motion(feats[i],int(ll[i]))})
    metric_keys=['penetration_fraction','penetration_fraction_gt_5mm','root_horizontal_speed_cm_s',
      'foot_horizontal_speed_cm_s','foot_vertical_speed_cm_s','high_frequency_foot_position_rms_cm',
      'root_foot_cancellation_efficiency','root_net_displacement_cm','root_relative_pose_amplitude_rms_cm',
      'joint_acceleration_rms_m_s2']
    summary={}
    for tag in sorted({r['tag'] for r in all_rows}):
      rows=[r for r in all_rows if r['tag']==tag]; summary[tag]={}
      for key in metric_keys:
        vals=[]
        for r in rows:
          x=r[key]; vals.append(float(x['median']) if isinstance(x,dict) else float(x))
        summary[tag][key]={'mean_motion_median':float(np.mean(vals)),'n_motion_seed_rows':len(vals)}
      summary[tag]['ground_proximity']={}
      for th in ['5mm','10mm','20mm','40mm','60mm']:
        episode_durations=[r['ground_proximity_sensitivity'][th]['episode_duration_s']['median'] for r in rows
          if r['ground_proximity_sensitivity'][th]['episode_duration_s']['median'] is not None]
        summary[tag]['ground_proximity'][th]={
          'transition_coverage_mean':float(np.mean([r['ground_proximity_sensitivity'][th]['frame_transition_coverage'] for r in rows])),
          'near_plane_speed_cm_s_mean_motion_median':float(np.mean([r['ground_proximity_sensitivity'][th]['near_plane_horizontal_speed_cm_s']['median'] for r in rows])),
          'episodes_per_motion_mean':float(np.mean([r['ground_proximity_sensitivity'][th]['episode_count'] for r in rows])),
          'episode_duration_s_mean_motion_median':float(np.mean(episode_durations)) if episode_durations else None,
          'episode_net_displacement_cm_mean_motion_median':float(np.nanmean([r['ground_proximity_sensitivity'][th]['episode_net_displacement_cm']['median'] for r in rows]))}
    contrasts={}; bytag={t:[r for r in all_rows if r['tag']==t] for t in summary}
    arms={'A':'A_plus10000','B':'B_plus10000','C':'C_plus10000'}
    for suffix in ('mardm','ema_mardm'):
      for left,right in [('B','A'),('C','A'),('B','C')]:
        la=f'{arms[left]}_{suffix}';ra=f'{arms[right]}_{suffix}'
        if la not in bytag or ra not in bytag:continue
        contrasts[f'{left}-{right}_{suffix}']={k:boot(bytag[la],bytag[ra],k,seed=3407+sum(map(ord,left+right+suffix+k))) for k in metric_keys}
    out={'coordinate_convention':'HumanML3D RIC world coordinates, metres; Y-up; support plane y=0; 20 FPS',
      'metric_source':'score_stage6_geometric_metrics.score_motion; no B6 state, contact label, or framewise reference mask is used for generated motions',
      'ground_proximity_interpretation':'Thresholded geometric proxy only; proximity does not establish load-bearing contact.',
      'bootstrap_cluster_rule':'Remove a leading M from six-digit HumanML3D IDs to group mirrored variants; repeated source motion IDs/caption subclips share a cluster.',
      'reference_motion_ids':ids,'reference_metrics':refs,'per_motion':all_rows,'summary':summary,
      'paired_source_motion_cluster_bootstrap':contrasts}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'output':str(a.out),'generation_tags':sorted(summary)},indent=2))
if __name__=='__main__':main()
