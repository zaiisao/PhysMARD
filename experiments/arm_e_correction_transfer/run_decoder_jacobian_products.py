#!/usr/bin/env python3
"""Matrix-free decoder JVP/VJP measurements on the held-out Arm-E panel."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch,recover_from_ric_root_detached,sticking_velocity_nll

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/coordinate_transfer/coordinate_transfer_arrays.npz'));p.add_argument('--device',default='cuda:0');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2);arr=np.load(a.source,allow_pickle=False);mu=torch.tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype('float32'),device=d);sd=torch.tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype('float32'),device=d)
 ck=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(ck['ae'],strict=True);ae.to(d).eval().requires_grad_(False);rows=[]
 ids=np.flatnonzero(arr['split']=='heldout')
 for i in ids:
  n=int(arr['lengths'][i]);base=torch.tensor(arr['B0_features'][i,:n],device=d);target=torch.tensor(arr['B1_coord25_joints'][i,:n],device=d);sup={'geometry':arr['geometry'][i].reshape(12),'contact_states':arr['contact_states'][i,:,:n],'support_heights':arr['support_heights'][i,:,:n]}
  with torch.no_grad():z0=ae.encode(((base-mu)/sd)[None]).detach()
  def f(zz,detach=False):
   x=ae.decode(zz)[0,:n]*sd+mu
   return recover_from_ric_root_detached(x) if detach else recover_from_ric_torch(x)
  for mode,detach in [('unrestricted',False),('root_detached',True)]:
   z=z0.detach().requires_grad_(True);j=f(z,detach);loss,cov=sticking_velocity_nll(j,sup,n)
   if cov['transitions']==0:continue
   grad_j=torch.autograd.grad(loss,j,retain_graph=True)[0].detach()
   vjp=torch.autograd.grad(j,z,grad_outputs=grad_j,retain_graph=False)[0].detach()
   _,jvp=torch.autograd.functional.jvp(lambda q:f(q,detach),z0,vjp,create_graph=False,strict=False)
   # Project the AE-projected Arm-E direction through J J^T without a dense Jacobian.
   desired=torch.tensor(arr['B3_ae_B1_joints'][i,:n]-arr['B2_ae_B0_joints'][i,:n],device=d)
   zj=z0.detach().requires_grad_(True);jbase=f(zj,False)
   vt=torch.autograd.grad(jbase,zj,grad_outputs=desired,retain_graph=True)[0].detach()
   _,jtarget=torch.autograd.functional.jvp(lambda q:f(q,False),z0,vt,create_graph=False,strict=False)
   direct_desired=torch.tensor(arr['B1_coord25_joints'][i,:n]-arr['B0_joints'][i,:n],device=d)
   vd=torch.autograd.grad(jbase,zj,grad_outputs=direct_desired,retain_graph=False)[0].detach()
   _,jdirect=torch.autograd.functional.jvp(lambda q:f(q,False),z0,vd,create_graph=False,strict=False)
   foot=[7,8,10,11];other=[k for k in range(22) if k not in [0,*foot]]
   def row_norm(x,sel):return float(x[:,sel].norm().detach().cpu())
   cosine=lambda x,y:float((x.flatten()@y.flatten()/(x.norm()*y.norm()+1e-12)).detach().cpu())
   rows.append({'panel_index':int(arr['panel_indices'][i]),'motion_id':str(arr['motion_ids'][i]),'category':str(arr['categories'][i]),'mode':mode,'valid_length':n,'fixed_transitions':int(cov['transitions']),'nll':float(loss.detach()),'parameter_latent_vjp_l2':float(vjp.norm().cpu()),'physical_JJT_root_l2':row_norm(jvp,[0]),'physical_JJT_foot_l2':row_norm(jvp,foot),'physical_JJT_other_l2':row_norm(jvp,other),'physical_JJT_alignment_with_armE':cosine(jvp,desired),'physical_JJT_norm':float(jvp.norm().cpu()),'target_JJT_root_l2':row_norm(jtarget,[0]),'target_JJT_foot_l2':row_norm(jtarget,foot),'target_JJT_other_l2':row_norm(jtarget,other),'target_JJT_alignment_with_armE':cosine(jtarget,desired),'target_JJT_norm':float(jtarget.norm().cpu()),'desired_root_delta_l2':float(desired[:,0].norm().cpu()),'desired_foot_delta_l2':float(desired[:,foot].norm().cpu()),'desired_other_delta_l2':float(desired[:,other].norm().cpu()),'direct_target_JJT_root_l2':row_norm(jdirect,[0]),'direct_target_JJT_foot_l2':row_norm(jdirect,foot),'direct_target_JJT_other_l2':row_norm(jdirect,other),'direct_target_JJT_alignment_with_direct_correction':cosine(jdirect,direct_desired),'direct_target_JJT_norm':float(jdirect.norm().cpu()),'direct_target_root_delta_l2':float(direct_desired[:,0].norm().cpu()),'direct_target_foot_delta_l2':float(direct_desired[:,foot].norm().cpu()),'direct_target_other_delta_l2':float(direct_desired[:,other].norm().cpu())})
  print(f"motion {arr['motion_ids'][i]} completed",flush=True)
 a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'decoder_jacobian_products.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (a.output/'manifest.json').write_text(json.dumps({'method':'matrix-free VJP then JVP; no dense decoder Jacobian','device':str(d),'selected_heldout_count':len(ids),'rows':len(rows),'AE_frozen':True,'B6_paths_fixed':True},indent=2)+'\n')
if __name__=='__main__':main()
