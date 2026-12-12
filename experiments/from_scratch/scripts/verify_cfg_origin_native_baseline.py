#!/usr/bin/env python3
"""Reproduce the historical native Arm C CFG=4.5 64-panel output exactly."""
import hashlib,json,random,sys,time,os
from pathlib import Path
import numpy as np,torch
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace');sys.path.insert(0,str(ROOT))
from models.MARDM import MARDM_models
from models.AE import AE_models
SUBSET=ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
CKPT=Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
HIST=ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/generations/M0_final.npz'
OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_origin/native_baseline_reproduction.json'
SEED=712046
def hash_file(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def main():
 torch.set_num_threads(4);device=torch.device('cuda:0');torch.cuda.set_device(device)
 rows=sorted(json.loads(SUBSET.read_text()),key=lambda r:int(r['panel_index']));caps=[r['caption'] for r in rows];lengths=np.asarray([int(r['frames']) for r in rows],np.int32);mlens=torch.as_tensor(lengths//4,device=device)
 ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval().to(device)
 ck=torch.load(CKPT,map_location='cpu',weights_only=False);model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(device).eval();model.load_state_dict(ck['ema_mardm'],strict=False)
 with torch.inference_mode():lat=model.generate(caps,mlens,timesteps=18,cond_scale=4.5,temperature=1.,hard_pseudo_reorder=False);motion=ae.decode(lat).float().cpu().numpy()
 hist=np.load(HIST,allow_pickle=False)
 sameids=np.array_equal(np.asarray([r['motion_id'] for r in rows]),hist['motion_ids']);sameidx=np.array_equal(np.asarray([r['panel_index'] for r in rows]),hist['panel_indices'])
 out={'device':torch.cuda.get_device_name(device),'checkpoint':str(CKPT),'checkpoint_sha256':hash_file(CKPT),'seed':SEED,'outer_MAR_iterations':18,'inner_DDPM_steps':50,'CFG':4.5,'same_motion_ids':bool(sameids),'same_panel_indices':bool(sameidx),'latents_bitwise_equal':bool(np.array_equal(lat.detach().cpu().half().numpy(),hist['latents'])),'train_normalized_motion_max_abs_error':float(np.max(np.abs(motion-hist['train_normalized_motions']))),'train_normalized_motion_mean_abs_error':float(np.mean(np.abs(motion-hist['train_normalized_motions']))),'current_native_latent_sha256':hashlib.sha256(lat.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),'historical_train_normalized_sha256':hashlib.sha256(hist['train_normalized_motions'].tobytes()).hexdigest(),'historical_source':str(HIST),'note':'Native random stream without the matched cross-model replay bank; this check isolates generation parity from the matched-noise dose-response sweep.'}
 OUT.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
