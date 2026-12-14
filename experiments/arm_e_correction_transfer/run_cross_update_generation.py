#!/usr/bin/env python3
"""Paired native MAR generations after calibration-averaged reversible updates."""
import argparse,csv,json,sys,hashlib
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact.inference import load_model as load_b6_model
from utils.train_utils import lengths_to_mask,cosine_schedule
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch,sticking_velocity_nll
from experiments.arm_e_correction_transfer.evaluate_cross_motion_updates import load_averaged_updates,MAP
from experiments.arm_e_correction_transfer import run_coordinate_transfer as coord

def main():
 p=argparse.ArgumentParser();p.add_argument('--init',choices=['rd','vanilla'],required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--out',type=Path,required=True);p.add_argument('--delta-root',type=Path,default=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/cross_updates'));p.add_argument('--target-delta-root',type=Path,default=None);p.add_argument('--cross-manifest',type=Path,required=True);p.add_argument('--indices',type=int,nargs='+',default=[0,4,12,16]);p.add_argument('--seeds',type=int,nargs='+',default=[712046,712047]);a=p.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;coord.DEVICE=d
 ckpt=Path('/disk4/jaehoon/MARDM/root_detached_physical_supervision/checkpoints/step010000.tar') if a.init=='rd' else Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar');ck=torch.load(ckpt,map_location='cpu',weights_only=False);base=ck['mardm'];up=load_averaged_updates(a.delta_root,a.init,[1,2,3,5,6],d,a.target_delta_root)
 manifest=json.loads(a.cross_manifest.read_text());coef=(manifest.get('H5') or {}).get('coefficients',{});basis=['H1_unrestricted','H2_root_detached','H3_position_teacher','H4_temporal_teacher']
 incH5={k:sum(float(coef.get(m,0))*up[MAP[m]][k] for m in basis) for k in up['D0_native']}
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',use_kl=False,contact_conditioning=False).to(d);model.eval();
 mu=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype('float32'),device=d);std=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype('float32'),device=d)
 aeck=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(aeck['ae'],strict=True);ae.to(d).eval().requires_grad_(False);b6=load_b6_model(d,checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval().requires_grad_(False)
 ref=np.load('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz',allow_pickle=False);paneldata=np.load('/disk4/jaehoon/MARDM/arm_e_correction_transfer/coordinate_transfer/coordinate_transfer_arrays.npz',allow_pickle=False);lengths_to_mask_fn=lengths_to_mask;rows=[];records=[]
 methods=['Hbase_no_update','H0_native','H4_temporal_teacher','H5_projected_increment']
 def activate(method):
  model.load_state_dict(base,strict=False)
  if method=='Hbase_no_update':return
  with torch.no_grad():
   for k,pv in model.named_parameters():
    if k not in up['D0_native']:continue
    delta=up['D0_native'][k].float()
    if method=='H4_temporal_teacher':delta=delta+up[MAP['H4_temporal_teacher']][k].float()
    elif method=='H5_projected_increment':delta=delta+incH5[k].float()
    pv.add_(delta.to(device=pv.device,dtype=pv.dtype))
 def generate(caption,n,seed):
  torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  with torch.no_grad():cond=model.encode_text([caption])
  l=n//4;m_lens=torch.tensor([l],device=d);padding=~lengths_to_mask_fn(m_lens,l);contact=model.contact_tokens(None,None,padding)
  lat=torch.where(padding.unsqueeze(-1),torch.zeros((1,l,512),device=d),model.mask_latent.repeat(1,l,1));schedule=torch.where(padding,1e5,torch.rand_like(padding,dtype=torch.float))
  for timestep,_ in zip(torch.linspace(0,1,18,device=d),reversed(range(18))):
   prob=cosine_schedule(timestep);num=torch.round(prob*m_lens).clamp(min=1);ranks=schedule.argsort(dim=1).argsort(dim=1);mask=(ranks<num.unsqueeze(-1))
   lat=torch.where(mask.unsqueeze(-1),model.mask_latent.repeat(1,l,1),lat)
   logits=model.forward(lat,cond,padding,force_mask=False,mask=None,contact=contact)
   # MARDM returns [batch, tokens, latent] here.
   pred=logits[0,mask[0]]
   sampled=model.DiffMLPs.sample(pred,temperature=1.0,cfg=1.0)
   lat=torch.where(mask.unsqueeze(-1),torch.zeros_like(lat),lat);lat[mask]=sampled;schedule=schedule.masked_fill(~mask,1e5)
  lat=torch.where(padding.unsqueeze(-1),torch.zeros_like(lat),lat)
  with torch.no_grad():feat=(ae.decode(lat.transpose(1,2))[0,:n]*std+mu).cpu().numpy();z=lat[0].cpu().numpy()
  return feat,z
 def metrics(feat,sup,n):
  j=recover_from_ric_torch(torch.as_tensor(feat[:n],device=d));speed=float(coord.contact_speed(j,sup,n));nll,cov=sticking_velocity_nll(j,sup,n)
  feet=j[:,[7,8,10,11]];v=torch.diff(feet,dim=0)*20.;root=j[:,0];bones=[(0,1),(0,2),(1,4),(4,7),(7,10),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),(9,12),(12,15),(9,14),(14,17),(17,19),(19,21),(9,13),(13,16),(16,18),(18,20)]
  bl=torch.stack([torch.linalg.vector_norm(j[:,i]-j[:,k],dim=-1) for i,k in bones],-1)
  return {'fixed_B6_speed_m_s':speed,'fixed_B6_nll_nats':float(nll),'fixed_B6_transitions':cov['transitions'],'mean_allfoot_speed_m_s':float(v.norm(dim=-1).mean()),'root_travel_m':float(torch.linalg.vector_norm(torch.diff(root[:,(0,2)],dim=0),dim=-1).sum()),'root_speed_rms_m_s':float((torch.diff(root,dim=0)*20).square().sum(-1).mean().sqrt()),'penetration_fraction':float((feet[...,1]<-.005).float().mean()),'mean_penetration_depth_m':float(torch.relu(-feet[...,1]).mean()),'bone_length_temporal_sd_m':float(bl.std())}
 for idx in a.indices:
  panel=int(paneldata['panel_indices'][idx]);caption=str(ref['captions'][panel]);n=int(ref['lengths'][panel]);sup=None
  for seed in a.seeds:
   pending={}
   for method in methods:
    activate(method);feat,z=generate(caption,n,seed);pending[method]=(feat,z)
    if method=='Hbase_no_update':
     j0=recover_from_ric_torch(torch.as_tensor(feat[:n],device=d));sup=coord.fixed_path(j0.detach().cpu().numpy(),b6,seed+98000+panel)
   for method,(feat,z) in pending.items():
    met=metrics(feat,sup,n);met.update({'init':a.init,'panel_index':panel,'motion_id':str(ref['motion_ids'][panel]),'caption':caption,'length_frames':n,'seed':seed,'method':method});rows.append(met)
    records.append({'method':method,'panel':panel,'seed':seed,'length':n,'features':feat,'latent':z})
   print(f"{a.init} panel={panel} seed={seed} done",flush=True)
 a.out.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
 with (a.out/'paired_generation.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
 maxlen=max(r['length'] for r in records);maxlatent=maxlen//4;fp=np.zeros((len(records),maxlen,67),np.float32);zp=np.zeros((len(records),maxlatent,512),np.float32)
 for i,r in enumerate(records):fp[i,:r['length']]=r['features'];zp[i,:r['length']//4]=r['latent']
 np.savez_compressed(a.out/'paired_generation_arrays.npz',features=fp,latents=zp,lengths=np.asarray([r['length'] for r in records]),panel_indices=np.asarray([r['panel'] for r in records]),seeds=np.asarray([r['seed'] for r in records]),methods=np.asarray([r['method'] for r in records]))
 (a.out/'manifest.json').write_text(json.dumps({'init':a.init,'checkpoint':str(ckpt),'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest(),'cross_update_manifest':str(a.cross_manifest),'base_delta_root':str(a.delta_root),'corrected_target_delta_root':str(a.target_delta_root) if a.target_delta_root else None,'H5_coefficients':coef,'methods':methods,'seeds':a.seeds,'panel_indices':a.indices,'MAR':18,'CFG':1,'temperature':1,'same stochastic seed reset per method':True,'B6_geometry':'inferred once from Hbase output and held fixed across all interventions','no_training':True},indent=2)+'\n')
if __name__=='__main__':main()
