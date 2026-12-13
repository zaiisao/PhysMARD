#!/usr/bin/env python3
"""Paired ground-truth reconstruction through the official frozen ACMDM 2D AE."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[3];VENDOR=ROOT/'third_party/ACMDM'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--device',type=int,default=0);p.add_argument('--panel',type=Path,default=ROOT/'research/acmdm_foundation_evaluation/manifests/screening_panel_128.json');p.add_argument('--recorded-npz',type=Path,default=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/final256/reference_conditions/seed0/recorded_256.npz'));p.add_argument('--dataset-root',type=Path,default=Path('/disk4/jaehoon/HumanML3D'));p.add_argument('--out-dir',type=Path,default=ROOT/'research/acmdm_foundation_evaluation/artifacts/reconstructions');a=p.parse_args()
 sys.path.insert(0,str(VENDOR));torch.cuda.set_device(a.device);device=torch.device(f'cuda:{a.device}');torch.set_num_threads(4)
 from models.AE_2D_Causal import AE_models
 panel=json.loads(a.panel.read_text());rows=panel['items'];ref=np.load(a.recorded_npz,allow_pickle=False);croot=VENDOR/'checkpoints/t2m';cp=croot/'AE_2D_Causal/model/latest.tar';ck=torch.load(cp,map_location='cpu',weights_only=False)
 ae=AE_models['AE_Model'](input_width=3).to(device).eval();ae.load_state_dict(ck['ae']);ae.requires_grad_(False)
 mean=np.load(VENDOR/'utils/22x3_mean_std/t2m/22x3_mean.npy').astype(np.float32);std=np.load(VENDOR/'utils/22x3_mean_std/t2m/22x3_std.npy').astype(np.float32)
 rec=np.zeros((len(rows),196,22,3),np.float32);gt=np.zeros_like(rec);lengths=np.asarray([r['frames'] for r in rows],np.int32)
 timings=[]
 with torch.inference_mode():
  for i,r in enumerate(rows):
   mid=r['motion_id'];lines=(a.dataset_root/'texts'/f'{mid}.txt').read_text().splitlines();ft=None
   for line in lines:
    f=line.strip().split('#')
    if f[0]==r['caption']:
     v=float(f[2]);ft=0 if not np.isfinite(v) else int(round(v*20));break
   if ft is None:raise ValueError('caption segment not found '+mid)
   start=ft+int(r.get('reference_crop_start',0));L=int(r['frames']);x=np.load(a.dataset_root/'new_joints'/f'{mid}.npy',mmap_mode='r')[start:start+L].astype(np.float32)
   if x.shape!=(L,22,3):raise ValueError((mid,start,x.shape,L))
   gt[i,:L]=x;xn=(x-mean)/std;tx=torch.from_numpy(xn[None]).to(device)
   t=time.time();z=ae.encode(tx);y=ae.decode(z);torch.cuda.synchronize(device);timings.append(time.time()-t)
   rec[i,:L]=y[0,:L].cpu().numpy()*std+mean
 a.out_dir.mkdir(parents=True,exist_ok=True);out=a.out_dir/'acmdm_ae_reconstruction_panel128.npz'
 np.savez_compressed(out,recorded_xyz=gt,reconstructed_xyz=rec,lengths=lengths,motion_ids=np.asarray([r['motion_id'] for r in rows]),motion_keys=np.asarray([r['motion_key'] for r in rows]),captions=np.asarray([r['caption'] for r in rows]),categories=np.asarray([r['category'] for r in rows]),panel_indices=np.arange(len(rows),dtype=np.int32),units=np.asarray('metres'),fps=np.int32(20))
 dif=rec-gt;metrics=[]
 for i,L in enumerate(lengths):metrics.append({'motion_id':rows[i]['motion_id'],'motion_key':rows[i]['motion_key'],'category':rows[i]['category'],'length':int(L),'xyz_rmse_m':float(np.sqrt(np.mean(dif[i,:L]**2))),'xyz_mae_m':float(np.mean(np.abs(dif[i,:L]))),'max_abs_m':float(np.max(np.abs(dif[i,:L])))})
 manifest={'model':'AE_2D_Causal','checkpoint':str(cp),'checkpoint_sha256':sha(cp),'source_coordinate_stats_sha256':{'mean':sha(VENDOR/'utils/22x3_mean_std/t2m/22x3_mean.npy'),'std':sha(VENDOR/'utils/22x3_mean_std/t2m/22x3_std.npy')},'panel_count':len(rows),'output':str(out.relative_to(ROOT)),'output_sha256':sha(out),'device':torch.cuda.get_device_name(device),'gpu_index':a.device,'latency_seconds_per_motion_mean':float(np.mean(timings)),'metrics':metrics}
 (a.out_dir/'acmdm_ae_reconstruction_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps({'mean_rmse_m':float(np.mean([m['xyz_rmse_m'] for m in metrics])),'median_rmse_m':float(np.median([m['xyz_rmse_m'] for m in metrics])),'p90_rmse_m':float(np.percentile([m['xyz_rmse_m'] for m in metrics],90)),'max_rmse_m':float(max(m['xyz_rmse_m'] for m in metrics)),'runtime_s_per_motion':float(np.mean(timings)),'output':str(out)},indent=2))
if __name__=='__main__':main()
