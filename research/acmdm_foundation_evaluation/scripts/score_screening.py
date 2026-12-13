#!/usr/bin/env python3
"""Score generated/reconstructed XYZ trajectories with common geometric metrics.

All distances are metres; derivatives are per frame unless explicitly noted.
Ground proximity is only a joint-centre proxy, not a contact classifier.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'third_party/ACMDM'))
import torch
if not hasattr(np,'float'): np.float=float
from utils.motion_process import recover_from_ric

OUT=ROOT/'research/acmdm_foundation_evaluation'
PANEL=json.loads((OUT/'manifests/screening_panel_128.json').read_text())['items']
E3=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/final256')
AC=OUT/'artifacts/generated/acmdm_s'
FEET=[7,8,10,11]
EDGES=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),(9,12),(9,13),(9,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]

def robust(a):
    x=np.asarray(a,float);x=x[np.isfinite(x)]
    if not len(x):return {'n':0,'mean':None,'median':None,'p90':None,'p95':None}
    return {'n':len(x),'mean':float(x.mean()),'median':float(np.median(x)),'p90':float(np.percentile(x,90)),'p95':float(np.percentile(x,95))}

def smooth5(x):
    # Reflect-free edge replication keeps the filter defined at sequence ends.
    p=np.pad(x,((2,2),(0,0),(0,0)),mode='edge')
    return sum(p[k:k+len(x)] for k in range(5))/5

def score(x,L):
    x=np.asarray(x[:L],np.float64)
    if x.shape!=(L,22,3):raise ValueError(x.shape)
    vel=np.diff(x,axis=0)*20;acc=np.diff(x,n=2,axis=0)*400
    root=x[:,0];rv=np.diff(root,axis=0)*20;feet=x[:,FEET]
    fv=np.diff(feet,axis=0)*20;facc=np.diff(feet,n=2,axis=0)*400
    rel=feet-root[:,None,:];relv=np.diff(rel,axis=0)*20
    wh=fv[...,[0,2]];rh=rv[:,None,[0,2]];relh=relv[...,[0,2]]
    world_energy=float(np.mean(np.sum(wh**2,-1)));root_energy=float(np.mean(np.sum(rh**2,-1)));rel_energy=float(np.mean(np.sum(relh**2,-1)))
    clear=feet[:,:,1];near=(clear[1:]+clear[:-1])/2 <= .05
    foot_speed=np.linalg.norm(wh,axis=-1)*100
    bones=np.stack([np.linalg.norm(x[:,a]-x[:,b],axis=-1) for a,b in EDGES],axis=-1)
    hp=(x-smooth5(x))*100
    # Residual after linear endpoint interpolation is a coarse low-frequency drift measure.
    alpha=np.linspace(0,1,L)[:,None,None];linear=x[0:1]*(1-alpha)+x[-1:]*alpha
    return {
      'root_speed_cm_s':robust(np.linalg.norm(rv[:,[0,2]],axis=-1)*100),
      'root_net_travel_cm':float(np.linalg.norm(root[-1,[0,2]]-root[0,[0,2]])*100),
      'root_path_length_cm':float(np.linalg.norm(np.diff(root[:,[0,2]],axis=0),axis=-1).sum()*100),
      'pose_amplitude_rms_cm':float(np.sqrt(np.mean((x[:,1:]-x[:,1:].mean(0,keepdims=True))**2))*100),
      'joint_speed_m_s':robust(np.linalg.norm(vel,axis=-1).ravel()),
      'joint_acceleration_rms_m_s2':float(np.sqrt(np.mean(acc**2))),
      'foot_speed_cm_s':robust(foot_speed.ravel()),
      'foot_vertical_speed_cm_s':robust(np.abs(fv[...,1]).ravel()*100),
      'foot_horizontal_acceleration_rms_m_s2':float(np.sqrt(np.mean(facc[...,[0,2]]**2))),
      'high_frequency_joint_rms_cm':float(np.sqrt(np.mean(hp**2))),
      'high_frequency_foot_horizontal_rms_cm':float(np.sqrt(np.mean((feet[:, :, [0,2]]-smooth5(feet)[:,:, [0,2]])**2))*100),
      'low_frequency_endpoint_residual_rms_cm':float(np.sqrt(np.mean((x-linear)**2))*100),
      'foot_joint_clearance_mm':robust(clear.ravel()*1000),
      'foot_joint_penetration_fraction':float(np.mean(clear<0)),
      'foot_joint_penetration_depth_mm':robust(np.maximum(-clear,0).ravel()*1000),
      'near_ground_50mm_coverage':float(np.mean(near)),
      'near_ground_50mm_horizontal_speed_cm_s':robust(foot_speed[near].ravel()) if near.any() else robust([]),
      'root_foot_cancellation_efficiency':float(1-world_energy/max(root_energy+rel_energy,1e-12)),
      'root_velocity_energy_m2_s2':root_energy,'relative_foot_velocity_energy_m2_s2':rel_energy,
      'world_foot_velocity_energy_m2_s2':world_energy,
      'bone_length_mean_cm':float(np.mean(bones)*100),
      'bone_length_deviation_rms_cm':float(np.sqrt(np.mean((bones-bones.mean(axis=0,keepdims=True))**2))*100),
      'bone_temporal_variation_rms_cm':float(np.sqrt(np.mean((bones-bones.mean(axis=0,keepdims=True))**2))*100),
      'frames':L
    }

def load_xyz_file(path,mode):
    d=np.load(path,allow_pickle=False)
    if mode=='xyz':return d['joints'],d['lengths']
    if mode=='reconstruction':return d['reconstructed_xyz'],d['lengths']
    if mode=='ric':
        # Recover from exact AE evaluation-normalized 67D features.
        em=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy');es=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
        a=d['normalized_motions']*es+em
        out=np.zeros((len(a),a.shape[1],22,3),np.float32)
        for i,L in enumerate(d['lengths']):
            t=torch.from_numpy(a[i:i+1,:int(L)]).float()
            out[i,:int(L)]=recover_from_ric(t,22)[0].numpy()
        return out,d['lengths']
    raise ValueError(mode)

def bootstrap_delta(a,b,key,nboot=4000):
    # Cluster is underlying motion ID, so caption subclips share one draw.
    get=lambda r: r[key]['median'] if isinstance(r[key],dict) else r[key]
    ids=list(a);clusters=sorted({r['source_cluster'] for r in a.values()});by={c:[i for i in ids if a[i]['source_cluster']==c] for c in clusters}
    dif=np.asarray([get(a[i])-get(b[i]) for i in ids],float)
    cluster_vals={c:np.mean([get(a[i])-get(b[i]) for i in by[c]]) for c in clusters}
    vals=np.asarray(list(cluster_vals.values()));rng=np.random.RandomState(20261213)
    boots=np.asarray([rng.choice(vals,len(vals),replace=True).mean() for _ in range(nboot)])
    return {'paired_mean_delta':float(dif.mean()),'cluster_bootstrap_95ci':[float(x) for x in np.percentile(boots,[2.5,97.5])],'per_motion_win_fraction':float(np.mean(dif<0)),'lower_is_better':True,'n_motions':len(ids),'n_source_clusters':len(clusters)}

def paired_system_contrast(left_tags,right_tags,allruns,metrics):
    left={};right={}
    for i in range(len(PANEL)):
        l=[allruns[tag][i] for tag in left_tags];r=[allruns[tag][i] for tag in right_tags]
        left[i]={'source_cluster':PANEL[i]['motion_id']};right[i]={'source_cluster':PANEL[i]['motion_id']}
        for k in metrics:
            scalar=lambda row:row[k]['median'] if isinstance(row[k],dict) else row[k]
            left[i][k]=float(np.mean([scalar(q) for q in l]));right[i][k]=float(np.mean([scalar(q) for q in r]))
    return {k:bootstrap_delta(left,right,k) for k in metrics}

def main():
    allruns={};
    for path in sorted(AC.glob('ACMDM_S_cfg*_seed*.npz')):
        joints,L=load_xyz_file(path,'xyz');d=np.load(path,allow_pickle=False);rows=[]
        for i,row in enumerate(PANEL):
            v=score(joints[i],int(L[i]));v.update({'panel_index':i,'motion_id':row['motion_id'],'motion_key':row['motion_key'],'caption':row['caption'],'category':row['category'],'source_cluster':row['motion_id']})
            rows.append(v)
        allruns[path.stem]=rows
    # Reuse E3's exactly aligned MARDM generations for original pretrained, plus E3 arms as strong-PhysMARD reference.
    eval_mean=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy');eval_std=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
    for seed in [712046,712047]:
      gen=E3/f'original_pretrained_seed{seed}'/'generations'/f'original_pretrained_mardm_256.npz';d=np.load(gen,allow_pickle=False)
      feat=d['normalized_motions'][:128]*eval_std+eval_mean
      xyz=np.zeros((128,196,22,3),np.float32)
      for i,row in enumerate(PANEL):xyz[i,:row['frames']]=recover_from_ric(torch.from_numpy(feat[i:i+1,:row['frames']]).float(),22)[0].numpy()
      rows=[]
      for i,row in enumerate(PANEL):
        v=score(xyz[i],int(row['frames']));v.update({'panel_index':i,'motion_id':row['motion_id'],'motion_key':row['motion_key'],'caption':row['caption'],'category':row['category'],'source_cluster':row['motion_id']})
        rows.append(v)
      allruns[f'MARDM_original_seed{seed}']=rows
    # Matched E3 +10k EMA B/C provide extant best PhysMARD and ablation references.
    for arm in ['B','C']:
      for seed in [712046,712047]:
        gen=E3/f'direct_z0_seed{seed}'/'generations'/f'{arm}_plus10000_ema_mardm_256.npz';d=np.load(gen,allow_pickle=False)
        feat=d['normalized_motions'][:128]*eval_std+eval_mean;xyz=np.zeros((128,196,22,3),np.float32)
        for i,row in enumerate(PANEL):xyz[i,:row['frames']]=recover_from_ric(torch.from_numpy(feat[i:i+1,:row['frames']]).float(),22)[0].numpy()
        rows=[]
        for i,row in enumerate(PANEL):
          v=score(xyz[i],int(row['frames']));v.update({'panel_index':i,'motion_id':row['motion_id'],'motion_key':row['motion_key'],'caption':row['caption'],'category':row['category'],'source_cluster':row['motion_id']})
          rows.append(v)
        allruns[f'E3_{arm}_ema_seed{seed}']=rows
    metrics=['root_speed_cm_s','root_net_travel_cm','pose_amplitude_rms_cm','joint_acceleration_rms_m_s2','foot_speed_cm_s','foot_vertical_speed_cm_s','high_frequency_joint_rms_cm','low_frequency_endpoint_residual_rms_cm','foot_joint_penetration_fraction','near_ground_50mm_coverage','near_ground_50mm_horizontal_speed_cm_s','root_foot_cancellation_efficiency','bone_temporal_variation_rms_cm']
    summaries={tag:{m:robust([r[m]['median'] if isinstance(r[m],dict) else r[m] for r in rows]) for m in metrics} for tag,rows in allruns.items()}
    # Paired CFG deltas for each seed vs ACMDM native conditional (CFG=1).
    contrasts={}
    for seed in [712046,712047]:
      base=f'ACMDM_S_cfg1_seed{seed}'
      if base not in allruns:continue
      b={r['panel_index']:r for r in allruns[base]}
      for cfg in [2,3,4.5]:
        tag=f'ACMDM_S_cfg{cfg:g}_seed{seed}'
        if tag not in allruns:continue
        a={r['panel_index']:r for r in allruns[tag]};contrasts[f'{tag}-cfg1']={m:bootstrap_delta(a,b,m) for m in metrics if m!='near_ground_50mm_horizontal_speed_cm_s'}
    pairs={
      'ACMDM_CFG1_minus_MARDM_original':(['ACMDM_S_cfg1_seed712046','ACMDM_S_cfg1_seed712047'],['MARDM_original_seed712046','MARDM_original_seed712047']),
      'ACMDM_CFG3_minus_MARDM_original':(['ACMDM_S_cfg3_seed712046','ACMDM_S_cfg3_seed712047'],['MARDM_original_seed712046','MARDM_original_seed712047']),
      'ACMDM_CFG3_minus_E3_velocity_EMA':(['ACMDM_S_cfg3_seed712046','ACMDM_S_cfg3_seed712047'],['E3_B_ema_seed712046','E3_B_ema_seed712047']),
      'ACMDM_CFG3_minus_E3_acceleration_EMA':(['ACMDM_S_cfg3_seed712046','ACMDM_S_cfg3_seed712047'],['E3_C_ema_seed712046','E3_C_ema_seed712047'])}
    cross_model={name:paired_system_contrast(a,b,allruns,metrics) for name,(a,b) in pairs.items()}
    out={'scope':'128-motion HumanML3D screening panel; exact caption/duration order; two matched seeds for generated conditions','units':'m, m/s and m/s^2 internally; labelled cm/mm metrics in keys; 20 fps','caveats':['50 mm proximity is a joint-centre geometric proxy, not inferred ground contact or B6 posterior.','Penetration uses foot joint-centre y below the canonical floor plane and does not model sole geometry.','FID/R-Precision/CLIP are reported separately in text_motion_metrics_screen.json; screening only.','MARDM and ACMDM remain distinct pretrained systems, so contrasts do not isolate representation causally.','Bootstrap clusters are underlying motion IDs; if multiple captions map to one source ID they remain together.'],'per_motion':allruns,'summary_of_motion_level_medians':summaries,'paired_CFG_bootstrap':contrasts,'paired_cross_model_cluster_bootstrap':cross_model}
    dest=OUT/'results/screening_geometric_metrics.json';dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'output':str(dest),'conditions':list(allruns),'metric_keys':metrics},indent=2))
if __name__=='__main__':main()
