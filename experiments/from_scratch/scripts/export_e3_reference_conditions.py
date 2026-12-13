#!/usr/bin/env python3
"""Export recorded and frozen-AE reference arrays in the exact E3 256-panel order."""
import argparse,json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]

def main():
 p=argparse.ArgumentParser();p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--device',type=int,default=0);a=p.parse_args()
 torch.cuda.set_device(a.device);device=torch.device(f'cuda:{a.device}')
 sys_path=str(ROOT)
 import sys;sys.path.insert(0,sys_path)
 from models.AE import AE_models
 rows=json.loads((ROOT/'experiments/from_scratch/manifests/dev_panel_256.json').read_text())['items']
 z=np.load('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz',allow_pickle=False)
 assert z['motion_ids'].tolist()==[r['motion_id'] for r in rows]
 assert z['lengths'].tolist()==[int(r['frames']) for r in rows]
 eval_mean=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy');eval_std=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
 train_mean=np.load('/disk4/jaehoon/HumanML3D/Mean.npy');train_std=np.load('/disk4/jaehoon/HumanML3D/Std.npy')
 recorded=(z['normalized_motions']*eval_std+eval_mean).astype(np.float32);lengths=z['lengths'].astype(np.int32)
 train_norm=((recorded-train_mean)/train_std).astype(np.float32)
 for i,L in enumerate(lengths):train_norm[i,L:]=0
 ae=AE_models['AE_Model'](input_width=67).to(device).eval().requires_grad_(False)
 ae_path=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar');ck=torch.load(ae_path,map_location='cpu',weights_only=False);ae.load_state_dict(ck['ae'])
 with torch.no_grad():
  rec=ae.decode(ae.encode(torch.as_tensor(train_norm,device=device))).cpu().numpy().astype(np.float32)
 rec_phys=rec*train_std+train_mean;rec_eval=np.zeros_like(rec,dtype=np.float32)
 for i,L in enumerate(lengths):rec_eval[i,:L]=(rec_phys[i,:L]-eval_mean)/eval_std
 ids=np.asarray([r['motion_id'] for r in rows]);caps=np.asarray([r['caption'] for r in rows]);cats=np.asarray([r.get('category','other') for r in rows])
 a.out_dir.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(a.out_dir/'recorded_256.npz',normalized_motions=z['normalized_motions'].astype(np.float32),train_normalized_motions=train_norm,lengths=lengths,motion_ids=ids,captions=caps,categories=cats)
 np.savez_compressed(a.out_dir/'frozen_AE_reconstruction_256.npz',normalized_motions=rec_eval,train_normalized_motions=rec,lengths=lengths,motion_ids=ids,captions=caps,categories=cats)
 manifest={'panel':'dev_panel_256.json exact order','AE_checkpoint':str(ae_path),'AE_checkpoint_sha256':__import__('hashlib').sha256(ae_path.read_bytes()).hexdigest(),
 'device':torch.cuda.get_device_name(a.device),'normalization':'HumanML3D eval Mean/Std for normalized_motions; train Mean/Std for train_normalized_motions; zero padded AE inputs after valid length.',
 'count':len(rows),'lengths_match_reference':True}
 (a.out_dir/'reference_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
