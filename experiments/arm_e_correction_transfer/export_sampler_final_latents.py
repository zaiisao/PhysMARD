#!/usr/bin/env python3
"""Replay saved MAR panel streams and verify/export exact final baseline latents."""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from utils.train_utils import lengths_to_mask,cosine_schedule

def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--sampler-root',type=Path,default=Path('experiments/arm_e_correction_transfer/results/sampler_survival/panel'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 ckpt=Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar');ae_path=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
 ck=torch.load(ckpt,map_location='cpu',weights_only=False);model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',use_kl=False,contact_conditioning=False).to(d);model.load_state_dict(ck['ema_mardm'],strict=False);model.eval().requires_grad_(False)
 aeck=torch.load(ae_path,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(aeck['ae'],strict=True);ae.to(d).eval().requires_grad_(False)
 root=Path('/disk4/jaehoon/HumanML3D');mu=torch.as_tensor(np.load(root/'Mean.npy').astype('float32'),device=d);sd=torch.as_tensor(np.load(root/'Std.npy').astype('float32'),device=d)
 rows=[]
 for folder in sorted(a.sampler_root.glob('ci*_seed*')):
  saved=np.load(folder/'sampler_survival_motions.npz',allow_pickle=False);man=json.loads((folder/'manifest.json').read_text());n=int(saved['length']);l=n//4;seed=int(man['seed']);caption=str(saved['caption'])
  torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  with torch.no_grad():cond=model.encode_text([caption])
  m_lens=torch.tensor([l],device=d);padding=~lengths_to_mask(m_lens,l);contact=model.contact_tokens(None,None,padding)
  lat=torch.where(padding.unsqueeze(-1),torch.zeros((1,l,512),device=d),model.mask_latent.repeat(1,l,1));schedule=torch.where(padding,1e5,torch.rand_like(padding,dtype=torch.float))
  with torch.no_grad():
   for timestep,_ in zip(torch.linspace(0,1,18,device=d),reversed(range(18))):
    prob=cosine_schedule(timestep);num=torch.round(prob*m_lens).clamp(min=1);ranks=schedule.argsort(dim=1).argsort(dim=1);mask=ranks<num.unsqueeze(-1)
    lat=torch.where(mask.unsqueeze(-1),model.mask_latent.repeat(1,l,1),lat);logits=model.forward(lat,cond,padding,force_mask=False,mask=None,contact=contact);sampled=model.DiffMLPs.sample(logits[0,mask[0]],temperature=1.0,cfg=1.0)
    lat=torch.where(mask.unsqueeze(-1),torch.zeros_like(lat),lat);lat[mask]=sampled;schedule=schedule.masked_fill(~mask,1e5)
   lat=torch.where(padding.unsqueeze(-1),torch.zeros_like(lat),lat);feat=ae.decode(lat.transpose(1,2))[0,:n]*sd+mu
  feat=feat.cpu().numpy();exact=np.asarray(saved['baseline']);rmse=float(np.mean((feat-exact)**2)**.5);maxabs=float(np.max(np.abs(feat-exact)))
  rows.append({'folder':folder.name,'coordinate_index':int(man['coordinate_array_index']),'panel_index':int(man['panel_index']),'motion_id':str(man['motion_id']),'seed':seed,'length':n,'features':feat,'latents':lat[0].cpu().numpy(),'feature_rmse_vs_saved_baseline':rmse,'feature_maxabs_vs_saved_baseline':maxabs})
  print(f"{folder.name}: feature RMSE {rmse:.8g}, maxabs {maxabs:.8g}",flush=True)
 a.out.parent.mkdir(parents=True,exist_ok=True);maxf=max(r['length'] for r in rows);maxz=max(r['latents'].shape[0] for r in rows);fpack=np.zeros((len(rows),maxf,67),np.float32);zpack=np.zeros((len(rows),maxz,512),np.float32)
 for i,r in enumerate(rows):fpack[i,:r['length']]=r['features'];zpack[i,:len(r['latents'])]=r['latents']
 np.savez_compressed(a.out,features=fpack,latents=zpack,lengths=np.asarray([r['length'] for r in rows]),seeds=np.asarray([r['seed'] for r in rows]),coordinate_indices=np.asarray([r['coordinate_index'] for r in rows]),panel_indices=np.asarray([r['panel_index'] for r in rows]),motion_ids=np.asarray([r['motion_id'] for r in rows]),feature_rmse=np.asarray([r['feature_rmse_vs_saved_baseline'] for r in rows]),feature_maxabs=np.asarray([r['feature_maxabs_vs_saved_baseline'] for r in rows]))
 a.out.with_suffix('.json').write_text(json.dumps({'source':str(a.sampler_root),'checkpoint':str(ckpt),'weight_key':'ema_mardm','MAR':18,'CFG':1,'temperature':1,'latent_provenance':'exact terminal MARDM sampler state replayed from each saved seed; decode verified against saved baseline features','max_feature_rmse':max(r['feature_rmse_vs_saved_baseline'] for r in rows),'max_feature_abs':max(r['feature_maxabs_vs_saved_baseline'] for r in rows),'records':[{k:v for k,v in r.items() if k not in ('features','latents')} for r in rows]},indent=2)+'\n')
if __name__=='__main__':main()
