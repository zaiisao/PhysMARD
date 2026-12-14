#!/usr/bin/env python3
"""Apply the local correction teachers to saved native generated motions."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.foot_contact.inference import load_model as load_b6_model
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch
from experiments.arm_e_correction_transfer import run_coordinate_transfer as coord
from experiments.arm_e_correction_transfer.run_output_preserving_transfer import getj,target_scale,measure,teacher_opt

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--sampler-root',type=Path,default=Path('experiments/arm_e_correction_transfer/results/sampler_survival/panel'));p.add_argument('--sampler-latents',type=Path,default=Path('experiments/arm_e_correction_transfer/results/sampler_survival/panel_terminal_latents.npz'));a=p.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2);coord.DEVICE=d
 mu=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype('float32'),device=d);sd=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype('float32'),device=d)
 c=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(c['ae'],strict=True);ae.to(d).eval().requires_grad_(False);b6=load_b6_model(d,checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval().requires_grad_(False)
 latpack=np.load(a.sampler_latents,allow_pickle=False);latent_lookup={(int(ci),int(seed)):latpack['latents'][i,:int(latpack['lengths'][i])//4] for i,(ci,seed) in enumerate(zip(latpack['coordinate_indices'],latpack['seeds']))}
 rows=[];saved=[]
 for folder in sorted(a.sampler_root.glob('ci*_seed*')):
  m=np.load(folder/'sampler_survival_motions.npz',allow_pickle=False);manifest=json.loads((folder/'manifest.json').read_text());base_np=m['baseline'];n=int(m['length']);caption=str(m['caption']);motion_id=str(m['motion_id']);seed=int(manifest['seed']);ci=int(manifest['coordinate_array_index'])
  base=torch.as_tensor(base_np,device=d);j0=recover_from_ric_torch(base);sup=coord.fixed_path(j0.detach().cpu().numpy(),b6,seed+82000);speed0=float(coord.contact_speed(j0,sup,n))
  if (ci,seed) not in latent_lookup:raise KeyError(f'No exact sampler latent for coordinate={ci}, seed={seed}')
  z0=torch.as_tensor(latent_lookup[(ci,seed)],device=d,dtype=torch.float32).transpose(0,1)[None]
  with torch.no_grad():roundtrip=(ae.decode(z0)[0,:n]*sd+mu)
  roundtrip_rmse=float((roundtrip-base).square().mean().sqrt())
  for requested in (.10,.25):
   direct,s0,s1,shift,ok=coord.direct_correction(j0.detach().cpu().numpy(),sup,n,requested,max_shift=.5)
   teacher_feat=torch.as_tensor(coord.ric_to_hml67(base_np,direct),device=d);zE=ae.encode(((teacher_feat-mu)/sd)[None]).detach()
   with torch.no_grad():jE,_=getj(ae,zE,mu,sd,n)
   direct_tensor=torch.as_tensor(direct,device=d,dtype=torch.float32)
   fn=lambda zz:getj(ae,zz,mu,sd,n)[0]
   for method,kind in [('G0_direct_encoded',None),('G1_position','position'),('G2_position_velocity','position_velocity'),('G3_preserve','preserve')]:
    if method=='G0_direct_encoded':dz=zE-z0
    else:dz=teacher_opt(ae,zE,z0,j0,direct_tensor,mu,sd,n,sup,kind)-z0
    for fraction in (.05,.10,.15,.25):
     zc,scale,sc,hit=target_scale(z0,dz,fn,ae,mu,sd,n,sup,speed0,fraction)
     with torch.no_grad():jc,fc=getj(ae,zc,mu,sd,n)
     val=measure(jc,j0,jE,sup,n,zc,z0);yaw0=torch.cat([base[:1,0]*0,base[:-1,0]]).cumsum(0);yaw=torch.cat([fc[:1,0]*0,fc[:-1,0]]).cumsum(0);dy=torch.atan2(torch.sin(yaw-yaw0),torch.cos(yaw-yaw0))
     val.update({'motion_id':motion_id,'seed':seed,'coordinate_array_index':ci,'caption':caption,'source':str(folder),'method':method,'requested_direct_target_fraction':requested,'target_reduction_fraction':fraction,'base_contact_speed_m_s':speed0,'direct_coordinate_speed_m_s':s1,'direct_target_reached':bool(ok),'target_met':bool(hit),'applied_scale':scale,'heading_change_rmse_rad':float(dy.square().mean().sqrt()),'original_sampler_latent_decode_rmse_m':roundtrip_rmse})
     rows.append(val);saved.append({'motion_id':motion_id,'seed':seed,'requested':requested,'method':method,'fraction':fraction,'length':n,'features':fc.detach().cpu().numpy()})
  print(f"{motion_id} seed={seed} speed={speed0:.5f}",flush=True)
 a.out.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
 with (a.out/'generated_teacher_per_motion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
 maxlen=max(x['length'] for x in saved);pack=np.zeros((len(saved),maxlen,67),np.float32)
 for i,x in enumerate(saved):pack[i,:x['length']]=x['features']
 np.savez_compressed(a.out/'generated_teacher_features.npz',features=pack,lengths=np.asarray([x['length'] for x in saved]),motion_ids=np.asarray([x['motion_id'] for x in saved]),seeds=np.asarray([x['seed'] for x in saved]),methods=np.asarray([x['method'] for x in saved]),target_fractions=np.asarray([x['fraction'] for x in saved]),direct_targets=np.asarray([x['requested'] for x in saved]))
 (a.out/'manifest.json').write_text(json.dumps({'method':'saved final native MARDM generations; infer/freeze B6 coherent support paths per generated motion, apply coordinate proxy, AE-project and compare normalized latent teachers','source_directory':str(a.sampler_root),'exact_original_terminal_latents':str(a.sampler_latents),'base_latent':'replayed from the original terminal MAR state; not re-encoded from a generated motion','max_base_decode_rmse_m':max(float(r['original_sampler_latent_decode_rmse_m']) for r in rows),'seeds':[712046,712047],'motion_count':4,'run_count':len(saved),'checkpoint_provenance':'see individual saved generation manifests; official MARDM-DDPM-XL EMA','AE_frozen':True,'no_training':True,'limitations':'four motions/two seeds; teacher optimization is per-sample and is not denoiser/parameter generalization'},indent=2)+'\n')
if __name__=='__main__':main()
