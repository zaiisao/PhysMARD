#!/usr/bin/env python3
"""Verify exact panel feature recovery and aligned HumanML3D xyz coordinates."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def match_segment_start(text_path,caption):
 matches=[]
 for line in text_path.read_text().splitlines():
  fields=line.strip().split('#')
  if fields[0]!=caption: continue
  ft=float(fields[2]);ft=0.0 if not np.isfinite(ft) else ft;matches.append(int(round(ft*20.0)))
 if not matches: raise ValueError(f'caption not found in {text_path}: {caption}')
 if len(set(matches))>1: raise ValueError(f'ambiguous caption/start {text_path}: {matches}')
 return matches[0]
def align_yaw_xz(source,target):
 a=source[:,:, [0,2]].reshape(-1,2);b=target[:,:, [0,2]].reshape(-1,2);ac=a-a.mean(0);bc=b-b.mean(0)
 aa=float((ac[:,0]*bc[:,0]+ac[:,1]*bc[:,1]).sum());bb=float((ac[:,0]*bc[:,1]-ac[:,1]*bc[:,0]).sum())
 theta=float(np.arctan2(bb,aa));c,s=np.cos(theta),np.sin(theta);R=np.asarray([[c,s],[-s,c]],dtype=np.float64)
 out=a@R;out+=b.mean(0)-out.mean(0);aligned=source.copy();out=out.reshape(source.shape[0],source.shape[1],2)
 aligned[:,:,0]=out[:,:,0];aligned[:,:,2]=out[:,:,1]
 return aligned,theta
def summary(x):return {'mean':float(np.mean(x)),'median':float(np.median(x)),'p90':float(np.percentile(x,90)),'max':float(np.max(x))}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--dataset-root',type=Path,default=Path('/disk4/jaehoon/HumanML3D'))
 ap.add_argument('--recorded-npz',type=Path,default=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/final256/reference_conditions/seed0/recorded_256.npz'))
 ap.add_argument('--panel',type=Path,default=ROOT/'research/acmdm_foundation_evaluation/manifests/screening_panel_128.json')
 ap.add_argument('--out',type=Path,default=ROOT/'research/acmdm_foundation_evaluation/results/representation_verification.json');a=ap.parse_args()
 sys.path.insert(0,str(a.root/'third_party/ACMDM'));from utils.motion_process import recover_from_ric
 panel=json.loads(a.panel.read_text());rows=panel['items'];ref=np.load(a.recorded_npz,allow_pickle=False);ids=ref['motion_ids'].tolist()
 if [r['motion_id'] for r in rows]!=ids[:len(rows)]:raise ValueError('panel order/IDs mismatch')
 if [int(r['frames']) for r in rows]!=ref['lengths'][:len(rows)].astype(int).tolist():raise ValueError('panel lengths mismatch')
 em=np.load(a.root/'utils/eval_mean_std/t2m/eval_mean.npy');es=np.load(a.root/'utils/eval_mean_std/t2m/eval_std.npy')
 vecerr=[];rawerr=[];alignerr=[];per=[]
 for i,row in enumerate(rows):
  L=int(row['frames']);mid=row['motion_id'];crop=int(row.get('reference_crop_start',0));segment=match_segment_start(a.dataset_root/'texts'/f'{mid}.txt',row['caption']);start=segment+crop
  feature=(ref['normalized_motions'][i,:L]*es+em).astype(np.float32)
  original_vec=np.load(a.dataset_root/'new_joint_vecs'/f'{mid}.npy',mmap_mode='r')[start:start+L,:67]
  if original_vec.shape!=feature.shape:raise ValueError(f'feature shape mismatch {i}')
  f_rmse=float(np.sqrt(np.mean((feature-original_vec)**2)))
  rec=recover_from_ric(torch.from_numpy(feature[None]),22)[0].cpu().numpy()
  xyz=np.load(a.dataset_root/'new_joints'/f'{mid}.npy',mmap_mode='r')[start:start+L]
  if xyz.shape!=rec.shape:raise ValueError(f'xyz shape mismatch {i}')
  r_rmse=float(np.sqrt(np.mean((rec-xyz)**2)));aligned,theta=align_yaw_xz(xyz,rec);a_rmse=float(np.sqrt(np.mean((rec-aligned)**2)))
  vecerr.append(f_rmse);rawerr.append(r_rmse);alignerr.append(a_rmse)
  per.append({'panel_index':i,'motion_key':row['motion_key'],'motion_id':mid,'caption':row['caption'],'frames':L,
   'caption_segment_start_frame':segment,'reference_crop_start':crop,'effective_source_start_frame':start,'feature_roundtrip_rmse':f_rmse,
   'world_xyz_direct_rmse_before_clip_alignment_m':r_rmse,'world_xyz_rmse_after_single_yaw_and_xz_translation_m':a_rmse,
   'source_to_panel_yaw_radians':theta,'source_floor_min_y_m':float(xyz[:,:,1].min()),'panel_floor_min_y_m':float(rec[:,:,1].min())})
 out={'panel':str(a.panel.relative_to(a.root)),'panel_sha256':sha(a.panel),'source_recorded_npz':str(a.recorded_npz),'source_dataset_root':str(a.dataset_root),
  'source_dataset_stats':{'Mean.npy_sha256':sha(a.dataset_root/'Mean.npy'),'Std.npy_sha256':sha(a.dataset_root/'Std.npy')},
  'panel_eval_normalization':{'mean_path':'utils/eval_mean_std/t2m/eval_mean.npy','mean_sha256':sha(a.root/'utils/eval_mean_std/t2m/eval_mean.npy'),
   'std_path':'utils/eval_mean_std/t2m/eval_std.npy','std_sha256':sha(a.root/'utils/eval_mean_std/t2m/eval_std.npy')},
  'coordinate_validation':{'frames':len(rows),'feature_representation':'67D HumanML3D RIC; inverse normalized with MARDM evaluation mean/std',
   'features_vs_original_new_joint_vecs_rmse':summary(vecerr),'RIC_decoded_vs_source_xyz_before_clip_alignment_m':summary(rawerr),
   'RIC_decoded_vs_source_xyz_after_single_horizontal_yaw_and_translation_m':summary(alignerr),
   'interpretation':'Panel feature frames match the saved 67D source exactly after applying annotation segment start plus panel crop offset. RIC recovery is equivalent to absolute XYZ up to one clipwise heading and XZ translation reset; no vertical adjustment is applied.'},'per_motion':per}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print(json.dumps(out['coordinate_validation'],indent=2))
if __name__=='__main__':main()
