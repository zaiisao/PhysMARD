#!/usr/bin/env python3
"""Strictly paired HumanML3D autoencoder reconstruction comparison."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'third_party/ACMDM'))
from utils.motion_process import recover_from_ric
if not hasattr(np,'float'):np.float=float
OUT=ROOT/'research/acmdm_foundation_evaluation';PANEL=json.loads((OUT/'manifests/screening_panel_128.json').read_text())['items']
DATA=Path('/disk4/jaehoon/HumanML3D');E3=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/final256/reference_conditions/seed0')
FEET=[7,8,10,11];UPPER=list(range(12,22))

def align_frame(raw,target):
    a=raw[:,:, [0,2]].reshape(-1,2);b=target[:,:, [0,2]].reshape(-1,2);ac=a-a.mean(0);bc=b-b.mean(0)
    aa=(ac[:,0]*bc[:,0]+ac[:,1]*bc[:,1]).sum();bb=(ac[:,0]*bc[:,1]-ac[:,1]*bc[:,0]).sum();theta=np.arctan2(bb,aa)
    c,s=np.cos(theta),np.sin(theta);R=np.array([[c,s],[-s,c]]);rot=a@R;shift=b.mean(0)-rot.mean(0)
    return float(theta),shift
def transform(x,theta,shift):
    y=x.copy();a=x[:,:, [0,2]].reshape(-1,2);c,s=np.cos(theta),np.sin(theta);R=np.array([[c,s],[-s,c]])
    a=a@R+shift;y[:,:,0]=a[:,0].reshape(x.shape[:2]);y[:,:,2]=a[:,1].reshape(x.shape[:2]);return y
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,float)**2)))
def main():
    ref=np.load(E3/'recorded_256.npz',allow_pickle=False);mardm=np.load(E3/'frozen_AE_reconstruction_256.npz',allow_pickle=False)
    ac=np.load(OUT/'artifacts/reconstructions/acmdm_ae_reconstruction_panel128.npz',allow_pickle=False)
    em=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy');es=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
    rows=[];all_metrics={}
    for i,item in enumerate(PANEL):
        L=int(item['frames']);mid=item['motion_id'];segment=0
        for line in (DATA/'texts'/f'{mid}.txt').read_text().splitlines():
            f=line.strip().split('#')
            if f[0]==item['caption']:
                v=float(f[2]);segment=0 if not np.isfinite(v) else int(round(v*20));break
        start=segment+int(item.get('reference_crop_start',0))
        # MARDM representation output and GT are inverted with evaluation stats.
        gtfeat=(ref['normalized_motions'][i,:L]*es+em).astype(np.float32)
        mgfeat=(mardm['normalized_motions'][i,:L]*es+em).astype(np.float32)
        gt_ric=recover_from_ric(torch.from_numpy(gtfeat[None]),22)[0].numpy().astype(np.float64)
        mardm_xyz=recover_from_ric(torch.from_numpy(mgfeat[None]),22)[0].numpy().astype(np.float64)
        raw=np.load(DATA/'new_joints'/f'{mid}.npy',mmap_mode='r')[start:start+L].astype(np.float64)
        if raw.shape!=(L,22,3):raise ValueError((mid,start,raw.shape,L))
        theta,shift=align_frame(raw,gt_ric);aligned_raw=transform(raw,theta,shift)
        ac_rec=transform(ac['reconstructed_xyz'][i,:L].astype(np.float64),theta,shift)
        # Dataset 263D features append four binary joint-contact labels: left 7/10, right 8/11.
        full=np.load(DATA/'new_joint_vecs'/f'{mid}.npy',mmap_mode='r')[start:start+L]
        contact=full[:,259:263]>.5
        contact_joint=np.stack([contact[:,0],contact[:,2],contact[:,1],contact[:,3]],axis=1)
        metrics={}
        for name,pred,target in [('MARDM_AE',mardm_xyz,gt_ric),('ACMDM_AE',ac_rec,aligned_raw)]:
            vel=np.diff(pred,axis=0)*20;gtv=np.diff(target,axis=0)*20;acc=np.diff(pred,n=2,axis=0)*400;gta=np.diff(target,n=2,axis=0)*400
            rel=pred[:,1:]-pred[:,:1];gtrel=target[:,1:]-target[:,:1]
            root_err=pred[:,:1]-target[:,:1];relative_err=rel-gtrel;world_limb_err=pred[:,1:]-target[:,1:]
            root_broadcast=np.broadcast_to(root_err,relative_err.shape)
            root_energy=float(np.sum(root_broadcast**2));relative_energy=float(np.sum(relative_err**2));world_error_energy=float(np.sum(world_limb_err**2))
            root_relative_dot=float(np.sum(root_broadcast*relative_err));root_relative_cos=root_relative_dot/max(np.sqrt(root_energy*relative_energy),1e-18)
            feet=pred[:,FEET];gtfeet=target[:,FEET]
            pred_contact_vel=np.diff(feet,axis=0)*20;gt_contact_vel=np.diff(gtfeet,axis=0)*20
            mask=contact_joint[1:]|contact_joint[:-1]
            # broad movement partitions from HumanML3D canonical joint order
            metrics[name]={
              'world_joint_position_rmse_m':rms(pred-target),
              'root_position_rmse_m':rms(pred[:,0]-target[:,0]),
              'root_velocity_rmse_m_s':rms(np.diff(pred[:,0],axis=0)*20-np.diff(target[:,0],axis=0)*20),
              'all_joint_velocity_rmse_m_s':rms(vel-gtv),
              'all_joint_acceleration_rmse_m_s2':rms(acc-gta),
              'root_relative_limb_position_rmse_m':rms(rel-gtrel),
              'root_relative_error_cosine':root_relative_cos,
              'root_limb_error_cancellation_efficiency':float(1-world_error_energy/max(root_energy+relative_energy,1e-18)),
              'root_relative_limb_velocity_rmse_m_s':rms(np.diff(rel,axis=0)*20-np.diff(gtrel,axis=0)*20),
              'sticking_contact_foot_velocity_rmse_m_s':rms((pred_contact_vel-gt_contact_vel)[mask]) if mask.any() else None,
              'sticking_contact_foot_velocity_gt_mean_m_s':rms(gt_contact_vel[mask]) if mask.any() else None,
              'swing_foot_position_rmse_m':rms((feet-gtfeet)[~contact_joint]) if (~contact_joint).any() else None,
              'upper_body_position_rmse_m':rms(pred[:,UPPER]-target[:,UPPER]),
              'joint_bone_length_rmse_m':rms(np.stack([np.linalg.norm(pred[:,a]-pred[:,b],axis=-1)-np.linalg.norm(target[:,a]-target[:,b],axis=-1) for a,b in [(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),(9,12),(9,13),(9,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]],axis=-1)),
              'floor_penetration_fraction_delta':float(np.mean(pred[:,FEET,1]<0)-np.mean(target[:,FEET,1]<0)),
              'length_frames':L
            }
        rows.append({'panel_index':i,'motion_id':mid,'motion_key':item['motion_key'],'category':item['category'],'caption':item['caption'],'caption_segment_start':segment,'crop_start':int(item.get('reference_crop_start',0)),'effective_start_frame':start,'source_alignment_yaw_rad':theta,'metrics':metrics})
    names=['MARDM_AE','ACMDM_AE'];summary={}
    for name in names:
        summary[name]={}
        for key in rows[0]['metrics'][name]:
            vals=[r['metrics'][name][key] for r in rows if isinstance(r['metrics'][name][key],(int,float)) and r['metrics'][name][key] is not None]
            if vals:summary[name][key]={'mean':float(np.mean(vals)),'median':float(np.median(vals)),'p90':float(np.percentile(vals,90)),'n':len(vals)}
    paired={}
    keys=[k for k in rows[0]['metrics']['MARDM_AE'] if k!='length_frames']
    rng=np.random.RandomState(20261213);clusters=sorted({r['motion_id'] for r in rows})
    for key in keys:
        dif=[]
        for r in rows:
            a=r['metrics']['ACMDM_AE'][key];b=r['metrics']['MARDM_AE'][key]
            if a is not None and b is not None:dif.append((r['motion_id'],float(a)-float(b)))
        vals=np.asarray([v for _,v in dif]);by={c:[v for cid,v in dif if cid==c] for c in clusters};cvals=np.asarray([np.mean(by[c]) for c in clusters if by[c]])
        boots=np.asarray([rng.choice(cvals,len(cvals),replace=True).mean() for _ in range(4000)])
        paired[key]={'ACMDM_minus_MARDM_mean':float(vals.mean()),'cluster_bootstrap_95ci':[float(x) for x in np.percentile(boots,[2.5,97.5])],'ACMDM_win_fraction_lower_is_better':float(np.mean(vals<0)),'n_pairs':len(vals),'n_source_clusters':len(cvals)}
    out={'panel_count':len(rows),'panel':'ordered prefix of pinned HumanML3D dev panel','contact_labels':'raw 263D HumanML3D columns 259:263; order mapped to joints [7,10,8,11], binary ground-truth preprocessing labels; transition mask uses either neighboring contact frame','alignment':'ACMDM raw-axis references are aligned to the MARDM RIC canonical frame using a single GT-derived horizontal yaw and translation; no vertical adjustment. MARDM AE output is already in its recovered canonical frame.','summary':summary,'paired_source_motion_bootstrap':paired,'per_motion':rows,'limitations':['Ground-contact labels are preprocessing binary proxies and do not encode force.','This reports deterministic AE reconstruction only, not generation quality.','Joint/segment metrics use HumanML3D joint centers, not surface meshes.']}
    p=OUT/'results/reconstruction_comparison.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
