#!/usr/bin/env python3
"""Official ACMDM-S paired CFG screening on the pinned 128 HumanML3D panel."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
# Compatibility for the pinned upstream ACMDM code, which references the
# removed NumPy alias during import. Keep the vendor checkout pristine.
if not hasattr(np, 'float'):
    np.float = float
ROOT=Path(__file__).resolve().parents[3]
VENDOR=ROOT/'third_party/ACMDM'
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''): h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--device',type=int,default=0);p.add_argument('--cfg',type=float,nargs='+',required=True);p.add_argument('--seeds',type=int,nargs='+',default=[712046,712047]);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--panel',type=Path,default=ROOT/'research/acmdm_foundation_evaluation/manifests/screening_panel_128.json');p.add_argument('--out-dir',type=Path,default=ROOT/'research/acmdm_foundation_evaluation/artifacts/generated/acmdm_s');a=p.parse_args()
 sys.path.insert(0,str(VENDOR));os.chdir(VENDOR);torch.cuda.set_device(a.device);device=torch.device(f'cuda:{a.device}');torch.set_num_threads(4)
 torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 from models.AE_2D_Causal import AE_models
 from models.ACMDM import ACMDM_models
 panel=json.loads(a.panel.read_text());rows=panel['items'];lengths=np.asarray([r['frames'] for r in rows],np.int32)
 if np.any(lengths%4):raise ValueError('Official ACMDM-S causal AE requires lengths divisible by four; panel must be aligned, no silent truncation.')
 croot=VENDOR/'checkpoints/t2m';ae_ckpt_path=croot/'AE_2D_Causal/model/latest.tar';model_ckpt_path=croot/'ACMDM_Flow_S_PatchSize22/model/latest.tar'
 ck_ae=torch.load(ae_ckpt_path,map_location='cpu',weights_only=False);ck_m=torch.load(model_ckpt_path,map_location='cpu',weights_only=False)
 ae=AE_models['AE_Model'](input_width=3).to(device).eval();ae.load_state_dict(ck_ae['ae']);ae.requires_grad_(False)
 model=ACMDM_models['ACMDM-Flow-S-PatchSize22'](input_dim=ae.output_emb_width,cond_mode='text').to(device).eval()
 missing,unexpected=model.load_state_dict(ck_m['ema_acmdm'],strict=False)
 if unexpected or any(not k.startswith('clip_model.') for k in missing):raise RuntimeError(f'incompatible ACMDM checkpoint: missing={missing}, unexpected={unexpected}')
 model.requires_grad_(False)
 after_mean=torch.as_tensor(np.load(croot/'AE_2D_Causal/AE_2D_Causal_Post_Mean.npy'),device=device,dtype=torch.float32).view(1,1,1,-1)
 after_std=torch.as_tensor(np.load(croot/'AE_2D_Causal/AE_2D_Causal_Post_Std.npy'),device=device,dtype=torch.float32).view(1,1,1,-1)
 xyz_mean=np.load(VENDOR/'utils/22x3_mean_std/t2m/22x3_mean.npy').astype(np.float32);xyz_std=np.load(VENDOR/'utils/22x3_mean_std/t2m/22x3_std.npy').astype(np.float32)
 if xyz_mean.shape not in ((3,),(22,3),(1,1,22,3),(1,1,1,3)) or xyz_std.shape!=xyz_mean.shape:raise ValueError(f'unexpected absolute xyz normalization shapes {xyz_mean.shape} {xyz_std.shape}')
 a.out_dir.mkdir(parents=True,exist_ok=True);runs=[]
 for cfg in a.cfg:
  for base_seed in a.seeds:
   start_time=time.time();torch.cuda.reset_peak_memory_stats(device)
   joints=np.zeros((len(rows),196,22,3),np.float32);actual_seed_rules=[]
   with torch.inference_mode():
    for start in range(0,len(rows),a.batch_size):
     batch=rows[start:start+a.batch_size];ls=[int(r['frames']//4) for r in batch]
     batch_seed=int(base_seed+start);actual_seed_rules.append({'panel_start':start,'seed':batch_seed,'batch_size':len(batch)})
     random_state=np.random.RandomState(batch_seed);np.random.seed(batch_seed);torch.manual_seed(batch_seed);torch.cuda.manual_seed_all(batch_seed)
     z=model.generate([r['caption'] for r in batch],torch.tensor(ls,device=device,dtype=torch.long),float(cfg),temperature=1.0,j=22)
     z=z.permute(0,2,3,1)*after_std+after_mean
     decoded=ae.decode(z.permute(0,3,1,2))
     pred=decoded.cpu().numpy()*xyz_std+xyz_mean
     for j,r in enumerate(batch):
      L=int(r['frames']);joints[start+j,:L]=pred[j,:L].astype(np.float32)
     torch.cuda.synchronize(device)
     print(json.dumps({'cfg':cfg,'seed':base_seed,'processed':min(start+a.batch_size,len(rows)),'total':len(rows),'batch_seed':batch_seed}),flush=True)
   safe=f'cfg{cfg:g}_seed{base_seed}'
   out=a.out_dir/f'ACMDM_S_{safe}.npz'
   np.savez_compressed(out,joints=joints,lengths=lengths,motion_ids=np.asarray([r['motion_id'] for r in rows]),
    motion_keys=np.asarray([r['motion_key'] for r in rows]),captions=np.asarray([r['caption'] for r in rows]),categories=np.asarray([r['category'] for r in rows]),
    panel_indices=np.asarray([r['panel_index'] for r in rows],np.int32),seed=np.int64(base_seed),cfg=np.float32(cfg),fps=np.int32(20),units=np.asarray('metres'),coordinate_frame=np.asarray('HumanML3D canonical XYZ; Y-up'))
   rec={'condition':'ACMDM-S-PS22','cfg_scale':float(cfg),'seed':int(base_seed),'weight':'EMA','panel_count':len(rows),'batch_size':a.batch_size,
    'batch_seeds':actual_seed_rules,'sampler':'official linear flow-matching probability path; ODE/Dopri5 from ACMDM.generate; atol=1e-6 rtol=1e-3 per upstream defaults',
    'xyz_normalization':'author 22x3_mean/std applied before/after causal AE; AE post-mean/std applied around latent flow model',
    'checkpoint_sha256':sha(model_ckpt_path),'ae_checkpoint_sha256':sha(ae_ckpt_path),'output':str(out.relative_to(ROOT)),'output_sha256':sha(out),
    'generation_seconds':time.time()-start_time,'max_cuda_memory_gib':torch.cuda.max_memory_allocated(device)/1024**3,'device':torch.cuda.get_device_name(device),'logical_gpu_index':a.device,'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES','all')}
   (a.out_dir/f'{safe}_manifest.json').write_text(json.dumps(rec,indent=2)+'\n');runs.append(rec)
 print(json.dumps({'runs':runs},indent=2))
if __name__=='__main__':main()
