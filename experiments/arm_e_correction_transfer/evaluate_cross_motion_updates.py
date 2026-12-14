#!/usr/bin/env python3
"""Apply calibration-averaged actual AdamW updates to disjoint motions.

The reversible updates are computed on calibration examples only and stored
outside Git. This evaluator applies the averaged H0/H1-H4 deltas to both the
calibration and held-out partitions under fixed partial/all masks and DDPM
timesteps. It can optionally fit a low-dimensional output-preserving H5
combination from calibration responses only.
"""
import argparse,csv,json,sys,hashlib
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch,sticking_velocity_nll

FOOT=[7,8,10,11];OTHER=[i for i in range(22) if i not in [0,*FOOT]];FPS=20.
MAP={'H1_unrestricted':'D1_unrestricted_B6','H2_root_detached':'D2_root_detached_B6','H3_position_teacher':'D3_projected_target','H4_temporal_teacher':'D4_temporally_faithful_target'}

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()

def load_averaged_updates(root,init,indices,device,target_root=None):
 names=['D0_native']+list(MAP.values()); sums={}
 for idx in indices:
  p=root/init/f'calibration_{idx}'/'delta'/'actual_adamw_deltas.pt';obj=torch.load(p,map_location='cpu',weights_only=False)
  for name in names:
   if name not in obj:continue
   if name not in sums:sums[name]={k:v.float().clone() for k,v in obj[name].items()}
   else:
    for k,v in obj[name].items():sums[name][k].add_(v.float())
 for name in sums:
  for k in sums[name]:sums[name][k].div_(len(indices))
 if target_root is not None:
  target_names={'D3_projected_target':'D3_projected_target','D4_temporally_faithful_target':'D4_temporally_faithful_target'}
  target_sums={}
  for idx in indices:
   obj=torch.load(Path(target_root)/init/f'calibration_{idx}'/'target_deltas.pt',map_location='cpu',weights_only=False)
   for name in target_names:
    if name not in obj:continue
    if name not in target_sums:target_sums[name]={k:v.float().clone() for k,v in obj[name].items()}
    else:
     for k,v in obj[name].items():target_sums[name][k].add_(v.float())
  for name,vals in target_sums.items():
   for k in vals:vals[k].div_(len(indices))
   sums[name]=vals
 return sums

def apply_update(model,base_state,updates,method):
 model.load_state_dict(base_state,strict=False)
 with torch.no_grad():
  for k,p in model.named_parameters():
   if k in updates['D0_native']:
    delta=updates['D0_native'][k].to(device=p.device,dtype=p.dtype)
    if method!='H0_native':delta=delta+updates[MAP[method]][k].to(device=p.device,dtype=p.dtype)
    p.add_(delta)

def eval_once(model,ae,feat,caption,frame_length,mean,std,condition,seed):
 n=frame_length;device=feat.device
 with torch.no_grad():z=ae.encode(((feat[:n]-mean)/std)[None]).detach()
 l=z.shape[-1];zt=z[0].transpose(0,1);valid=torch.ones(l,device=device,dtype=torch.bool);selected=torch.ones_like(valid)
 if condition=='partial_t0':
  g=torch.Generator(device='cpu').manual_seed(seed);count=max(1,l//2);ids=torch.randperm(l,generator=g)[:count].to(device);selected.zero_();selected[ids]=True;timestep=0
 elif condition=='all_t0':timestep=0
 else:timestep=24
 text=model.encode_text([caption]);inp=zt[None].clone();inp[:,selected]=model.mask_latent
 rawctx=model(inp,text,~valid[None],force_mask=False,mask=None,contact=None)
 if rawctx.shape[0]!=1 or rawctx.shape[1]!=l:raise RuntimeError(f'transformer context shape {tuple(rawctx.shape)} incompatible with batch/token dimensions (1,{l})')
 ctx=rawctx[0]
 ids=selected.nonzero(as_tuple=True)[0];target=zt.index_select(0,ids);tt=torch.full((len(ids),),timestep,device=device,dtype=torch.long)
 gen=torch.Generator(device=device).manual_seed(seed+70001);noise=torch.randn(target.shape,generator=gen,device=device,dtype=target.dtype)
 cond_tokens=ctx.index_select(0,ids)
 if cond_tokens.shape[0]!=len(tt) or int(ids.max())>=ctx.shape[0]:raise RuntimeError(f'bad selected-token alignment: ctx={tuple(ctx.shape)} ids={tuple(ids.shape)} t={tuple(tt.shape)}')
 diff=model.DiffMLPs.train_diffusion;xt=diff.q_sample(target,tt,noise=noise);eps=model.DiffMLPs.net(xt,tt,c=cond_tokens)
 abar=torch.as_tensor(diff.alphas_cumprod[timestep],device=device,dtype=xt.dtype);pred=(xt-torch.sqrt(1-abar)*eps)/torch.sqrt(abar)
 zhat=zt.clone();zhat.index_copy_(0,ids,pred)
 with torch.no_grad():physical=ae.decode(zhat[None].transpose(1,2))[0,:n]*std+mean;j=recover_from_ric_torch(physical)
 return physical,j,float(eps.square().mean()),zhat

def motion_metrics(j,physical,target_j,target_feat,sup,n,epsmse):
 nll,cov=sticking_velocity_nll(j,sup,n);foot=torch.as_tensor(FOOT,device=j.device);other=torch.as_tensor(OTHER,device=j.device)
 target=torch.as_tensor(target_j,device=j.device);tf=torch.as_tensor(target_feat,device=j.device)
 yaw=torch.cat([physical[:1,0]*0,physical[:-1,0]]).cumsum(0);tyaw=torch.cat([tf[:1,0]*0,tf[:-1,0]]).cumsum(0);dy=torch.atan2(torch.sin(yaw-tyaw),torch.cos(yaw-tyaw))
 rootvel=torch.diff(j[:,0],dim=0)*FPS;footvel=torch.diff(j[:,foot],dim=0)*FPS;othervel=torch.diff(j[:,other],dim=0)*FPS
 return {'native_epsilon_mse':epsmse,'fixed_path_B6_nll_nats':float(nll),'fixed_path_contact_transitions':cov['transitions'],'fixed_path_contact_speed_m_s':float(torch.sqrt(torch.clamp(nll.new_tensor(0.),min=0.))) if cov['transitions']==0 else float('nan'),'root_position_rmse_m':float((j[:,0]-target[:,0]).square().sum(-1).mean().sqrt()),'heading_rmse_rad':float(dy.square().mean().sqrt()),'foot_position_rmse_m':float((j[:,foot]-target[:,foot]).square().mean().sqrt()),'noncontact_position_rmse_m':float((j[:,other]-target[:,other]).square().mean().sqrt()),'root_speed_rms_m_s':float(rootvel.square().sum(-1).mean().sqrt()),'foot_speed_rms_m_s':float(footvel.square().sum(-1).mean().sqrt()),'noncontact_speed_rms_m_s':float(othervel.square().mean().sqrt()),'root_travel_m':float(torch.linalg.vector_norm(torch.diff(j[:,0][:,(0,2)],dim=0),dim=-1).sum())}

def incremental_metrics(j,physical,jref,physref):
 d=j-jref;foot=torch.as_tensor(FOOT,device=j.device);other=torch.as_tensor(OTHER,device=j.device)
 rv=torch.diff(d[:,0],dim=0)*FPS;fv=torch.diff(d[:,foot],dim=0)*FPS
 yaw=torch.cat([physical[:1,0]*0,physical[:-1,0]]).cumsum(0);yref=torch.cat([physref[:1,0]*0,physref[:-1,0]]).cumsum(0);dy=torch.atan2(torch.sin(yaw-yref),torch.cos(yaw-yref))
 root=float(d[:,0].square().sum(-1).mean().sqrt());feet=float(d[:,foot].square().mean().sqrt())
 return {'incremental_root_response_rmse_m':root,'incremental_heading_response_rmse_rad':float(dy.square().mean().sqrt()),'incremental_foot_position_response_rmse_m':feet,'incremental_foot_velocity_response_rms_m_s':float(fv.square().mean().sqrt()),'incremental_noncontact_response_rmse_m':float(d[:,other].square().mean().sqrt()),'incremental_root_to_foot_response_ratio':root/(feet+1e-12)}

def apply_metric_speed(j,sup,n):
 from experiments.arm_e_correction_transfer.run_coordinate_transfer import contact_speed
 return float(contact_speed(j,sup,n))

def main():
 p=argparse.ArgumentParser();p.add_argument('--init',choices=['rd','vanilla'],required=True);p.add_argument('--delta-root',type=Path,default=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/cross_updates'));p.add_argument('--target-delta-root',type=Path,default=None);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--calibration',type=int,nargs='+',default=[1,2,3,5,6]);p.add_argument('--heldout',type=int,nargs='+',default=[0,4,8,12,16,20,24,31]);p.add_argument('--fit-h5',action='store_true');a=p.parse_args()
 d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 initpath=Path('/disk4/jaehoon/MARDM/root_detached_physical_supervision/checkpoints/step010000.tar') if a.init=='rd' else Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar')
 ck=torch.load(initpath,map_location='cpu',weights_only=False);base=ck['mardm'];updates=load_averaged_updates(a.delta_root,a.init,a.calibration,d,a.target_delta_root)
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',use_kl=False,contact_conditioning=False).to(d);model.load_state_dict(base,strict=False);model.eval()
 m=np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype('float32');s=np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype('float32');mean=torch.as_tensor(m,device=d);std=torch.as_tensor(s,device=d)
 aeck=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(aeck['ae'],strict=True);ae.to(d).eval().requires_grad_(False)
 ref=np.load('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz',allow_pickle=False);arr=np.load('/disk4/jaehoon/MARDM/arm_e_correction_transfer/coordinate_transfer/coordinate_transfer_arrays.npz',allow_pickle=False)
 indices=list(a.calibration)+list(a.heldout);methods=['Hbase_no_update','H0_native','H1_unrestricted','H2_root_detached','H3_position_teacher','H4_temporal_teacher'];conditions=['partial_t0','all_t0','all_t24'];rows=[];outputs={};predictions=[]
 for idx in indices:
  n=int(arr['lengths'][idx]);pi=int(arr['panel_indices'][idx]);caption=str(ref['captions'][pi]);feat=torch.as_tensor(arr['B0_features'][idx,:n],device=d);target_j=arr['B0_joints'][idx,:n];target_feat=arr['B0_features'][idx,:n];sup={'geometry':arr['geometry'][idx].reshape(12),'contact_states':arr['contact_states'][idx,:,:n],'support_heights':arr['support_heights'][idx,:,:n]}
  split=str(arr['split'][idx]);outputs[idx]={}
  for method in methods:
   if method=='Hbase_no_update':model.load_state_dict(base,strict=False)
   else:apply_update(model,base,updates,method)
   model.eval()
   for ci,condition in enumerate(conditions):
    phys,j,epsmse,zhat=eval_once(model,ae,feat,caption,n,mean,std,condition,seed=319117+int(arr['panel_indices'][idx])*13+ci)
    row=motion_metrics(j,phys,target_j,target_feat,sup,n,epsmse);row.update({'init':a.init,'panel_index':pi,'array_index':idx,'motion_id':str(arr['motion_ids'][idx]),'split':split,'category':str(arr['categories'][idx]),'method':method,'condition':condition,'seed':319117+pi*13+ci,'contact_speed_m_s':apply_metric_speed(j,sup,n)})
    if method not in ('Hbase_no_update','H0_native'):
     rr,rrj,_=outputs[idx][('H0_native',condition)];row.update(incremental_metrics(j,phys,torch.as_tensor(rrj,device=d),torch.as_tensor(rr,device=d)))
    rows.append(row);outputs[idx][(method,condition)]=(phys.detach().cpu().numpy(),j.detach().cpu().numpy(),zhat.detach().cpu().numpy());predictions.append({'idx':idx,'method':method,'condition':condition,'length':n,'features':phys.detach().cpu().numpy(),'latent':zhat.detach().cpu().numpy()})
  print(f"evaluated {a.init} {arr['motion_ids'][idx]} {split}",flush=True)
 # Optional low-dimensional H5 projection: fit coefficients on calibration
 # response vectors only, then apply the actual combined incremental update.
 h5_info=None
 if a.fit_h5:
  basis_methods=['H1_unrestricted','H2_root_detached','H3_position_teacher','H4_temporal_teacher'];Ablocks=[];bblocks=[]
  for idx in a.calibration:
   n=int(arr['lengths'][idx]);j0=torch.as_tensor(outputs[idx][('H0_native','partial_t0')][1]);teacher=torch.as_tensor(arr['B3_ae_B1_joints'][idx,:n]);basej=torch.as_tensor(outputs[idx][('H0_native','partial_t0')][1]);
   targetfoot=teacher[:,FOOT]-basej[:,FOOT];targetvel=torch.diff(teacher[:,FOOT]-basej[:,FOOT],dim=0)*FPS
   pscale=targetfoot.square().mean().sqrt().clamp_min(1e-4);vscale=targetvel.square().mean().sqrt().clamp_min(1e-4)
   col=[]
   for meth in basis_methods:
    j=torch.as_tensor(outputs[idx][(meth,'partial_t0')][1]);delta=j-j0
    fv=delta[:,FOOT]/pscale;vv=torch.diff(delta[:,FOOT],dim=0)*FPS/vscale;rv=delta[:,0]/pscale;ov=delta[:,OTHER]/pscale
    col.append(torch.cat([fv.flatten(),vv.flatten(),(5*rv).flatten(),(5*ov).flatten()]).numpy())
   rhs=torch.cat([targetfoot.flatten()/pscale,targetvel.flatten()/vscale,torch.zeros_like((basej[:,0]/pscale).flatten()),torch.zeros_like((basej[:,OTHER]/pscale).flatten())]).numpy()
   Ablocks.append(np.stack(col,axis=1));bblocks.append(rhs)
  A=np.concatenate(Ablocks);bvec=np.concatenate(bblocks);anchor=np.asarray([0.,0.,0.,1.]);reg=.1
  coef=np.linalg.solve(A.T@A+reg*np.eye(len(anchor)),A.T@bvec+reg*anchor)
  inc={k:sum(float(c)*updates[src][k] for c,src in zip(coef,[MAP[x] for x in basis_methods])) for k in updates['D0_native']}
  h5_info={'coefficients':dict(zip(basis_methods,coef.tolist())),'ridge_to_H4':reg,'fit_examples':a.calibration,'fit_condition':'partial_mask_t0','objective':'teacher foot position+velocity residual, root/noncontact response penalties, ridge toward H4'}
  # Apply projected incremental update, evaluate paired calibration and heldout.
  model.load_state_dict(base,strict=False)
  with torch.no_grad():
   for k,pv in model.named_parameters():
    if k in updates['D0_native']:pv.add_(updates['D0_native'][k].to(pv.device,pv.dtype)+inc[k].to(pv.device,pv.dtype))
  model.eval()
  for idx in indices:
   n=int(arr['lengths'][idx]);pi=int(arr['panel_indices'][idx]);caption=str(ref['captions'][pi]);feat=torch.as_tensor(arr['B0_features'][idx,:n],device=d);sup={'geometry':arr['geometry'][idx].reshape(12),'contact_states':arr['contact_states'][idx,:,:n],'support_heights':arr['support_heights'][idx,:,:n]};split=str(arr['split'][idx])
   for ci,condition in enumerate(conditions):
    phys,j,epsmse,zhat=eval_once(model,ae,feat,caption,n,mean,std,condition,seed=319117+pi*13+ci);row=motion_metrics(j,phys,arr['B0_joints'][idx,:n],arr['B0_features'][idx,:n],sup,n,epsmse);row.update({'init':a.init,'panel_index':pi,'array_index':idx,'motion_id':str(arr['motion_ids'][idx]),'split':split,'category':str(arr['categories'][idx]),'method':'H5_projected_increment','condition':condition,'seed':319117+pi*13+ci,'contact_speed_m_s':apply_metric_speed(j,sup,n)});h0,h0j,_=outputs[idx][('H0_native',condition)];row.update(incremental_metrics(j,phys,torch.as_tensor(h0j,device=d),torch.as_tensor(h0,device=d)));rows.append(row);predictions.append({'idx':idx,'method':'H5_projected_increment','condition':condition,'length':n,'features':phys.detach().cpu().numpy(),'latent':zhat.detach().cpu().numpy()})
 a.out.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
 with (a.out/'cross_motion_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
 maxframes=int(max(arr['lengths'][i] for i in indices));maxlatent=maxframes//4
 fpack=np.zeros((len(predictions),maxframes,67),np.float32);zpack=np.zeros((len(predictions),maxlatent,512),np.float32)
 for k,r in enumerate(predictions):fpack[k,:r['length']]=r['features'];zpack[k,:r['length']//4]=r['latent']
 np.savez_compressed(a.out/'cross_clean_predictions.npz',features=fpack,latents=zpack,lengths=np.asarray([r['length'] for r in predictions],np.int32),array_indices=np.asarray([r['idx'] for r in predictions],np.int32),motion_ids=np.asarray([arr['motion_ids'][r['idx']] for r in predictions]),splits=np.asarray([arr['split'][r['idx']] for r in predictions]),methods=np.asarray([r['method'] for r in predictions]),conditions=np.asarray([r['condition'] for r in predictions]))
 summary={'init':a.init,'initial_checkpoint':str(initpath),'initial_checkpoint_sha256':sha(initpath),'calibration_indices':a.calibration,'heldout_indices':a.heldout,'calibration_delta_artifacts':str(a.delta_root/a.init),'corrected_target_delta_artifacts':str(a.target_delta_root/a.init) if a.target_delta_root else None,'conditions':conditions,'methods':methods+(['H5_projected_increment'] if a.fit_h5 else []),'H5':h5_info,'delta_definitions':'H0 is calibration-averaged actual native AdamW displacement; H1-H4 are calibration-averaged candidate-minus-native actual AdamW incremental displacements','no_optimizer_update_during_cross_eval':True,'optimizer_state':'inherited checkpoint AdamW used to compute reversible calibration deltas; evaluation applies parameter deltas manually and does not mutate optimizer'}
 (a.out/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
