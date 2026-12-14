#!/usr/bin/env python3
"""Export the exact deterministic masks and Gaussian noise for cross-update probes."""
import argparse,json
from pathlib import Path
import sys
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models

def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--out',type=Path,required=True);p.add_argument('--reference-arrays',type=Path,default=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/coordinate_transfer/coordinate_transfer_arrays.npz'));a=p.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required to reproduce the evaluation noise generator')
 d=torch.device(a.device);torch.cuda.set_device(d);arr=np.load(a.reference_arrays,allow_pickle=False);indices=[1,2,3,5,6,0,4,8,12,16,20,24,31];conditions=[('partial_t0',0,0),('all_t0',0,1),('all_t24',24,2)];nrows=[]
 panel=np.load('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz',allow_pickle=False);stats=Path('/disk4/jaehoon/HumanML3D');mean=np.load(stats/'Mean.npy').astype('float32');std=np.load(stats/'Std.npy').astype('float32');aeck=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(aeck['ae'],strict=True);ae.to(d).eval().requires_grad_(False)
 for ix in indices:
  pi=int(arr['panel_indices'][ix]);n=int(arr['lengths'][ix]);l=n//4;feat=torch.as_tensor(arr['B0_features'][ix,:n],device=d);mu=torch.as_tensor(mean,device=d);sd=torch.as_tensor(std,device=d)
  with torch.no_grad():z0=ae.encode(((feat-mu)/sd)[None])[0].transpose(0,1).cpu().numpy()
  for name,t,ci in conditions:
   seed=319117+pi*13+ci
   if name=='partial_t0':
    gen=torch.Generator(device='cpu').manual_seed(seed);count=max(1,l//2);ids=torch.randperm(l,generator=gen)[:count].to(d);mask=torch.zeros(l,device=d,dtype=torch.bool);mask[ids]=True
   else:mask=torch.ones(l,device=d,dtype=torch.bool)
   count=int(mask.sum());ngen=torch.Generator(device=d).manual_seed(seed+70001);noise=torch.randn((count,512),generator=ngen,device=d,dtype=torch.float32)
   nrows.append({'array_index':ix,'panel_index':pi,'motion_id':str(arr['motion_ids'][ix]),'split':str(arr['split'][ix]),'length':n,'latent_length':l,'condition':name,'timestep':t,'seed':seed,'mask':mask.cpu().numpy(),'noise':noise.cpu().numpy(),'z0':z0,'caption':str(panel['captions'][pi]),'geometry':arr['geometry'][ix].reshape(12),'contact_states':arr['contact_states'][ix,:,:n],'support_heights':arr['support_heights'][ix,:,:n]})
 maxl=max(r['latent_length'] for r in nrows);maxf=max(r['length'] for r in nrows);masks=np.zeros((len(nrows),maxl),bool);noise=np.zeros((len(nrows),maxl,512),np.float32);z0=np.zeros_like(noise);geom=np.zeros((len(nrows),12),np.float32);states=np.zeros((len(nrows),2,maxf),np.int8);levels=np.zeros((len(nrows),2,maxf),np.float32)
 for i,r in enumerate(nrows):
  masks[i,:r['latent_length']]=r['mask'];noise[i,:r['latent_length']][r['mask']]=r['noise'];z0[i,:r['latent_length']]=r['z0'];geom[i]=r['geometry'];states[i,:,:r['length']]=r['contact_states'];levels[i,:,:r['length']]=r['support_heights']
 a.out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.out,masks=masks,noise=noise,reference_clean_latents=z0,lengths=np.asarray([r['length'] for r in nrows]),latent_lengths=np.asarray([r['latent_length'] for r in nrows]),array_indices=np.asarray([r['array_index'] for r in nrows]),panel_indices=np.asarray([r['panel_index'] for r in nrows]),motion_ids=np.asarray([r['motion_id'] for r in nrows]),captions=np.asarray([r['caption'] for r in nrows]),splits=np.asarray([r['split'] for r in nrows]),conditions=np.asarray([r['condition'] for r in nrows]),timesteps=np.asarray([r['timestep'] for r in nrows]),seeds=np.asarray([r['seed'] for r in nrows]),support_geometry=geom,contact_states=states,support_heights=levels,motion_mean=mean,motion_std=std)
 a.out.with_suffix('.json').write_text(json.dumps({'source_panel':'coordinate_transfer_arrays.npz; calibration indexes 1,2,3,5,6; heldout 0,4,8,12,16,20,24,31','conditions':['partial_t0','all_t0','all_t24'],'mask_and_noise':'exact deterministic construction used by evaluate_cross_motion_updates.eval_once','partial_mask':'CPU torch Generator seed=eval_seed; selected count=max(1,latent_length//2), randperm prefix','Gaussian_noise':'CUDA torch Generator on the evaluation device seed=eval_seed+70001, float32 N(0,1), shape [selected_tokens,512]; noise array stores these selected-token rows in selected-mask order','eval_seed':'319117 + panel_index*13 + condition_index; condition_index 0,1,2','contains':'captions, source IDs, lengths, reference AE z0, selected mask, exact noise, fixed B6 support geometry/contact states/heights, HumanML3D Mean/Std','note':'noisy latents can be reconstructed from reference_clean_latents, noise, timestep, and the selected checkpoint diffusion schedule'},indent=2)+'\n')
 print(f'wrote {a.out}: {len(nrows)} condition rows')
if __name__=='__main__':main()
