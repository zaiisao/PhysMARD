#!/usr/bin/env python3
"""Paired quality/physical evaluation of saved latent trust-region outputs."""
import argparse,csv,json,hashlib,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'experiments/comprehensive_physical_failure_audit'))
from models.AE import AE_models
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric
from latent_support_projection import world_to_ric,bone_lengths
from smooth_support_projection import speed_free

ARCHIVE=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/generated/posterior_conditioned/P0_ema_step5000_generated.npz')
P0=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt')
DATA=Path('/disk4/jaehoon/HumanML3D'); AE=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
PANEL=ROOT/'private/experiments/recovery_closeout_20261203/dev_panel_256.json'

def support_metrics(j,st,g,n):
 ank=torch.as_tensor(j[:,[7,8]],dtype=torch.float64).permute(1,0,2)
 toe=torch.as_tensor(j[:,[10,11]],dtype=torch.float64).permute(1,0,2)
 geo=torch.as_tensor(g,dtype=torch.float64).reshape(2,6)
 pts=support_point_positions(ank,toe,geo).numpy()
 stick=np.isin(st[:,:n],[1,3,5]);sup=np.where(st[:,:n]>=5,2,1)
 speeds=[];contact_y=[];acc=[]
 for side in range(2):
  valid=stick[side,:-1]&stick[side,1:]&(sup[side,:-1]==sup[side,1:]);ii=np.flatnonzero(valid);ss=sup[side,1:][ii]
  if len(ii):
   vv=(pts[side,ii+1,ss][:,[0,2]]-pts[side,ii,ss][:,[0,2]])*20
   speeds.extend(np.linalg.norm(vv,axis=-1))
   contact_y.extend(pts[side,ii+1,ss,1])
   if len(vv)>1:acc.extend(np.linalg.norm(np.diff(vv,axis=0)*20,axis=-1))
 free=speed_free(j,st,g,n)
 allheights=pts[:,:n,:,1]
 return dict(support_speed_mps=float(np.mean(speeds)) if speeds else np.nan,
   support_accel_rms_mps2=float(np.sqrt(np.mean(np.square(acc)))) if acc else np.nan,
   support_accel_p95_mps2=float(np.quantile(acc,.95)) if acc else np.nan,
   free_support_speed_mps=float(free),
   sticking_support_height_abs_m=float(np.mean(np.abs(contact_y))) if contact_y else np.nan,
   penetration_frequency=float(np.mean(allheights<0)),
   penetration_depth_m=float(np.mean(np.maximum(-allheights,0))),
   penetration_p95_m=float(np.quantile(np.maximum(-allheights,0),.95)))

def root_travel(j,n):return float(np.linalg.norm(np.diff(j[:n,0][:,[0,2]],axis=0),axis=-1).sum())
def swing_speed(j,st,n):
 vals=[]
 for side,(a,t) in enumerate(((7,10),(8,11))):
  airborne=(st[side,1:n]==0)&(st[side,:n-1]==0)
  ii=np.flatnonzero(airborne)
  if len(ii):
   v=np.diff(j[:,[a,t]],axis=0)[ii]*20
   vals.extend(np.linalg.norm(v,axis=-1).mean(axis=-1))
 return float(np.mean(vals)) if vals else np.nan
def pose_amplitude(j,n):
 q=j[:n,1:]-j[:n,0:1]
 return float(np.sqrt(np.mean((q-q.mean(axis=0,keepdims=True))**2)))
def bone_delta(j0,j1,n):
 a=bone_lengths(j0[:n]);b=bone_lengths(j1[:n]);d=np.abs(b-a)
 return float(np.max(d)),float(np.sqrt(np.mean(d*d)))
def ci_cluster(rows,metric,plan='all',seed=2026121616,nboot=10000):
 subset=[r for r in rows if plan=='all' or r['plan']==plan]
 ids=sorted(set(r['motion_id'] for r in subset));by={i:[r for r in subset if r['motion_id']==i] for i in ids}
 deltas=np.array([np.mean([r[metric] for r in by[i]]) for i in ids],float);rng=np.random.default_rng(seed)
 boot=np.array([rng.choice(deltas,len(deltas),replace=True).mean() for _ in range(nboot)])
 return dict(metric=metric,plan=plan,n_source_clusters=len(ids),mean=float(np.nanmean(deltas)),
     ci95_low=float(np.nanquantile(boot,.025)),ci95_high=float(np.nanquantile(boot,.975)))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--input',default='experiments/comprehensive_physical_failure_audit/results/oracle_support_ik/latent_trust_region_panel320');ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/oracle_support_ik/latent_trust_region_panel320');ap.add_argument('--semantic-batch',type=int,default=32);a=ap.parse_args()
 dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(4)
 root=ROOT/a.input;out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
 src=np.load(ARCHIVE,allow_pickle=False)
 corrected_path=root/'selected_world_joints.npz'
 if not corrected_path.exists():
  provenance=json.loads((root/'manifest.json').read_text())
  corrected_path=Path(provenance['corrected_world_joints_path'])
 corr=np.load(corrected_path,allow_pickle=False)
 idx=corr['archive_indices'].astype(int);assert len(idx)==320 and len(set(src['motion_ids'][idx].tolist()))==32
 panel=json.loads(PANEL.read_text())['items'];tm=np.load(DATA/'Mean.npy').astype('f');ts=np.load(DATA/'Std.npy').astype('f')
 mean=torch.as_tensor(tm,device=dev);std=torch.as_tensor(ts,device=dev)
 ae=AE_models['AE_Model'](input_width=67).to(dev);ack=torch.load(AE,map_location='cpu',weights_only=False);ae.load_state_dict(ack['ae'],strict=True);ae.eval().requires_grad_(False)
 base_feats=[];corr_feats=[];base_world=[];rows=[];lengths=[];sem_items=[]
 with torch.no_grad():
  for start in range(0,len(idx),32):
   sl=idx[start:start+32];n=len(sl);physical=torch.as_tensor(src['generated_physical'][sl],device=dev,dtype=torch.float32)
   xnorm=(physical-mean[None,None])/std[None,None]
   lens=src['lengths'][sl].astype(int)
   for b,ln in enumerate(lens):xnorm[b,int(ln):]=0
   z=ae.encode(xnorm);dec=ae.decode(z).float()
   if dec.shape[-1]!=67 and dec.shape[1]==67:dec=dec.transpose(1,2)
   bp=dec*std[None,None]+mean[None,None];bj=recover_from_ric(bp,22).cpu().numpy()
   base_feats.extend(bp.cpu().numpy());base_world.extend(bj)
   for q,archive_i in enumerate(sl):
    local=start+q;n=int(src['lengths'][archive_i]);target=corr['world_joints'][local,:n].astype('f')
    cf=world_to_ric(torch.as_tensor(target,device=dev),bp[q,:n]).squeeze(0)
    # Pad features through the last valid decoded frame for semantic evaluator alignment.
    cpad=bp[q].clone();cpad[:n]=cf
    corr_feats.append(cpad.cpu().numpy())
    ident=str(src['motion_ids'][archive_i]);plan=str(src['plan'][archive_i]);seed=int(src['seed'][archive_i]);st=src['contact_states'][archive_i];g=src['geometry'][archive_i].reshape(2,6)
    bjoint=bj[q,:n];cjoint=target
    bm=support_metrics(bjoint,st,g,n);cm=support_metrics(cjoint,st,g,n);bdmax,bdrms=bone_delta(bjoint,cjoint,n)
    item=panel[int(src['panel_index'][archive_i])]
    if item['caption']!=str(src['captions'][archive_i]):raise RuntimeError(f'caption mismatch at archive {archive_i}')
    sem_items.append(item);lengths.append(n)
    row=dict(archive_index=int(archive_i),panel_index=int(src['panel_index'][archive_i]),motion_id=ident,category=str(src['categories'][archive_i]),plan=plan,seed=seed,length=n,
      alpha=float(corr['selected_alpha'][local]),feasible=True,
      support_speed_before_mps=bm['support_speed_mps'],support_speed_after_mps=cm['support_speed_mps'],
      support_speed_delta_mps=cm['support_speed_mps']-bm['support_speed_mps'],
      support_speed_reduction_fraction=1-cm['support_speed_mps']/(bm['support_speed_mps']+1e-12),
      support_accel_rms_before_mps2=bm['support_accel_rms_mps2'],support_accel_rms_after_mps2=cm['support_accel_rms_mps2'],
      support_accel_p95_before_mps2=bm['support_accel_p95_mps2'],support_accel_p95_after_mps2=cm['support_accel_p95_mps2'],
      free_support_speed_before_mps=bm['free_support_speed_mps'],free_support_speed_after_mps=cm['free_support_speed_mps'],
      root_travel_before_m=root_travel(bjoint,n),root_travel_after_m=root_travel(cjoint,n),
      swing_speed_before_mps=swing_speed(bjoint,st,n),swing_speed_after_mps=swing_speed(cjoint,st,n),
      pose_amplitude_before_m=pose_amplitude(bjoint,n),pose_amplitude_after_m=pose_amplitude(cjoint,n),
      penetration_frequency_before=bm['penetration_frequency'],penetration_frequency_after=cm['penetration_frequency'],
      penetration_depth_before_m=bm['penetration_depth_m'],penetration_depth_after_m=cm['penetration_depth_m'],
      penetration_p95_before_m=bm['penetration_p95_m'],penetration_p95_after_m=cm['penetration_p95_m'],
      sticking_height_abs_before_m=bm['sticking_support_height_abs_m'],sticking_height_abs_after_m=cm['sticking_support_height_abs_m'],
      root_rmse_m=float(np.sqrt(np.mean((cjoint[:,0]-bjoint[:,0])**2))),
      noncontact_rmse_m=float(np.sqrt(np.mean((cjoint[:,[j for j in range(22) if j not in (4,5,7,8,10,11)]]-bjoint[:,[j for j in range(22) if j not in (4,5,7,8,10,11)]])**2))),
      max_bone_change_m=bdmax,rms_bone_change_m=bdrms)
    cv=np.linalg.norm(np.diff(cjoint-bjoint,axis=0)*20,axis=-1)
    row['correction_velocity_p95_mps']=float(np.quantile(cv,.95)) if cv.size else 0.
    row['correction_velocity_max_mps']=float(np.max(cv)) if cv.size else 0.
    rows.append(row)
 # Exact repository text-motion evaluator, paired on identical captions/lengths.
 import physmard_attention_generation_probe as probe
 em=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy').astype('f');es=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy').astype('f')
 base_scores=probe.semantic_scores(base_feats,sem_items,lengths,em,es,dev,a.semantic_batch)
 corr_scores=probe.semantic_scores(corr_feats,sem_items,lengths,em,es,dev,a.semantic_batch)
 for r,b,c in zip(rows,base_scores,corr_scores):r.update(clip_before=float(b[0]),clip_after=float(c[0]),clip_delta=float(c[0]-b[0]),matching_distance_before=float(b[1]),matching_distance_after=float(c[1]),matching_distance_delta=float(c[1]-b[1]))
 with (out/'per_motion_metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 metrics=[k for k in rows[0] if k.endswith('_delta_mps') or k.endswith('_delta') or (k.endswith('_after_m') and k.replace('_after_m','_before_m') in rows[0])]
 stats=[]
 for plan in ['all','natural','shifted','stick','slide','air']:
  for key in ['support_speed_delta_mps','support_speed_reduction_fraction','support_accel_rms_after_mps2','free_support_speed_after_mps','root_travel_after_m','swing_speed_after_mps','pose_amplitude_after_m','penetration_depth_after_m','sticking_height_abs_after_m','max_bone_change_m','correction_velocity_p95_mps','correction_velocity_max_mps','clip_delta','matching_distance_delta']:
   if key in ('support_accel_rms_after_mps2','free_support_speed_after_mps','root_travel_after_m','swing_speed_after_mps','pose_amplitude_after_m','penetration_depth_after_m','sticking_height_abs_after_m'):
    # Report paired change for after/before metrics.
    bef=key.replace('_after_','_before_'); label=key.replace('_after_','_delta_'); values=[dict(r,**{label:r[key]-r[bef]}) for r in rows]
    stats.append(ci_cluster(values,label,plan))
   elif key in rows[0]:stats.append(ci_cluster(rows,key,plan))
 with (out/'paired_source_bootstrap.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
 def agg(k):
  x=np.array([r[k] for r in rows],float);return dict(mean=float(np.nanmean(x)),median=float(np.nanmedian(x)),p05=float(np.nanquantile(x,.05)),p95=float(np.nanquantile(x,.95)))
 summary=dict(status='complete',n_outputs=len(rows),n_source_motions=len(set(r['motion_id'] for r in rows)),n_conditions=len(set(r['plan'] for r in rows)),seeds=sorted(set(r['seed'] for r in rows)),feasible_by_output_constraints=sum(bool(r['feasible']) for r in rows),nonzero_alpha_count=sum(float(r['alpha'])>0 for r in rows),support_reduction_over_5pct_count=sum(float(r['support_speed_reduction_fraction'])>.05 for r in rows),nonimproving_support_count=sum(float(r['support_speed_reduction_fraction'])<=0 for r in rows),fixed_g_s=True,contact_reassignment='none',metrics={k:agg(k) for k in ('alpha','support_speed_reduction_fraction','support_speed_delta_mps','root_travel_before_m','root_travel_after_m','swing_speed_before_mps','swing_speed_after_mps','penetration_depth_before_m','penetration_depth_after_m','max_bone_change_m','correction_velocity_p95_mps','correction_velocity_max_mps','clip_delta','matching_distance_delta')},limits='Per-motion CSV contains all metrics; bootstrap rows resample source motion IDs and average paired seeds within ID. Plan-specific summaries preserve matched output pairs. Feasibility includes alpha=0 no-op points; nonzero corrections are reported separately.')
 (out/'summary_quality.json').write_text(json.dumps(summary,indent=2)+'\n')
 mani=dict(source_archive=str(ARCHIVE),corrected_world_joints=str(corrected_path),corrected_world_joints_sha256=hashlib.sha256(corrected_path.read_bytes()).hexdigest(),corrected_world_joints_bytes=corrected_path.stat().st_size,ae_checkpoint=str(AE),ae_sha256=hashlib.sha256(AE.read_bytes()).hexdigest(),p0_checkpoint=str(P0),p0_sha256=hashlib.sha256(P0.read_bytes()).hexdigest(),panel=str(PANEL),archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),n_outputs=len(rows),n_unique_sources=len(set(r['motion_id'] for r in rows)),metrics='support-point speed/acceleration, free-phase support speed, root travel, airborne swing speed, pose amplitude, support-point penetration and height, bone changes, exact existing CLIP/matching-distance evaluator',contact_handling='fixed saved plan g,s; no re-inference or posthoc contact reclassification',base='same frozen AE encode/decode of original generated_physical inputs used by the latent trust-region search',correction='saved decoded outputs selected by root/noncontact <=5mm and max bone-length change <=10mm',bootstrap='10,000 source-ID cluster resamples, pairing the two saved generation seeds and retaining plan strata')
 (out/'evaluation_manifest.json').write_text(json.dumps(mani,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
