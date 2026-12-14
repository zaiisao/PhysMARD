#!/usr/bin/env python3
"""One-batch reversible D0-D3 AdamW response using an RD saved optimizer state."""
import argparse,csv,json,math,random,sys,copy,pickle
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact.inference import load_model as load_b6_model
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch,recover_from_ric_root_detached,sticking_velocity_nll

def rng_snapshot():return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
def rng_restore(s):random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state_all(s[3])
def norm(gs):return math.sqrt(sum(float(g.detach().double().square().sum()) for g in gs if g is not None))
def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2');p.add_argument('--checkpoint',type=Path,default=Path('/disk4/jaehoon/MARDM/root_detached_physical_supervision/checkpoints/step010000.tar'));p.add_argument('--reference',type=Path,default=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/coordinate_transfer/coordinate_transfer_arrays.npz'));p.add_argument('--temporal-targets',type=Path,default=None);p.add_argument('--output',type=Path,required=True);p.add_argument('--delta-dir',type=Path,default=None,help='optional directory for compact float16 reversible parameter displacements');p.add_argument('--seed',type=int,default=150911);p.add_argument('--update-scale',type=float,default=1.0);p.add_argument('--split',choices=['calibration','heldout'],default='calibration');p.add_argument('--array-index',type=int,default=None);p.add_argument('--only-targets',action='store_true',help='recompute corrected and temporal target arms only; save their incremental deltas, preserving baseline D0/D1/D2 files');a=p.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required; refusing CPU fallback')
 dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);np.random.seed(a.seed);random.seed(a.seed);torch.backends.cuda.matmul.allow_tf32=False
 arr=np.load(a.reference,allow_pickle=False);eligible=[i for i,x in enumerate(arr['split']) if x==a.split and np.isin(arr['contact_states'][i,:,:int(arr['lengths'][i])],[1,3,5]).any()];idx=eligible[0] if a.array_index is None else int(a.array_index);assert idx in eligible
 n=int(arr['lengths'][idx]);feat=torch.as_tensor(arr['B0_features'][idx,:n],device=dev);coordinate_target_feat=torch.as_tensor(arr['B1_coord25_features'][idx,:n],device=dev)
 panel_index=int(arr['panel_indices'][idx]);panel=np.load('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz',allow_pickle=False);caption=str(panel['captions'][panel_index]);
 mean=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype('float32'),device=dev);std=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype('float32'),device=dev)
 aeck=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(aeck['ae'],strict=True);ae.to(dev).eval().requires_grad_(False)
 with torch.no_grad():
  z=ae.encode(((feat-mean)/std)[None]).detach()
  # Encode the original coordinate-corrected motion exactly once. Previously
  # the saved B3 decoded projection was encoded a second time, changing the
  # teacher and its latent target.
  ztar=ae.encode(((coordinate_target_feat-mean)/std)[None]).detach()
  teacher_features=ae.decode(ztar)[0,:n]*std+mean
  teacher_joints=recover_from_ric_torch(teacher_features)
  ztemporal=None
  if a.temporal_targets is not None:
   ta=np.load(a.temporal_targets,allow_pickle=False);key='G3_preserve'
   ti=np.flatnonzero((ta[f'{key}_panel_index']==panel_index)&np.isclose(ta[f'{key}_fraction'],.10))
   if len(ti)!=1:raise ValueError(f'expected one G3 10% teacher for panel index {panel_index}, found {len(ti)}')
   ztemporal=torch.as_tensor(ta[f'{key}_latents'][ti[0],:n//4].T,device=dev,dtype=torch.float32).unsqueeze(0).detach()
 target_joints=teacher_joints.detach()
 saved_projection=torch.as_tensor(arr['B3_ae_B1_features'][idx,:n],device=dev)
 teacher_reconstruction_rmse=float((teacher_features-saved_projection).square().mean().sqrt().cpu())
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);config=json.loads(Path('experiments/root_detached_physical_supervision/config.json').read_text());model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',use_kl=False,contact_conditioning=False).to(dev);model.load_state_dict(ck['mardm'],strict=False);model.train()
 b6=load_b6_model(dev,checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval().requires_grad_(False)
 trainable_params=[p for p in model.parameters() if p.requires_grad];all_params=list(model.parameters());saved_group_size=len(ck['opt_mardm']['param_groups'][0]['params'])
 if saved_group_size==len(all_params):opt_params=all_params;optimizer_layout='checkpoint group follows all model.parameters() including frozen CLIP parameters'
 elif saved_group_size==len(trainable_params):opt_params=trainable_params;optimizer_layout='checkpoint group follows trainable parameters only'
 else:raise ValueError(f'optimizer parameter count {saved_group_size} matches neither all={len(all_params)} nor trainable={len(trainable_params)} model parameters')
 params=trainable_params;opt=torch.optim.AdamW(opt_params,lr=2e-6,betas=(.9,.99),eps=1e-8,weight_decay=1e-5);opt.load_state_dict(ck['opt_mardm']);sup={'geometry':arr['geometry'][idx].reshape(12),'contact_states':arr['contact_states'][idx,:,:n],'support_heights':arr['support_heights'][idx,:,:n]};flen=torch.tensor([n],device=dev);tl=torch.tensor([n//4],device=dev)
 def objective(detach=False,kind='nll'):
  details=model.forward_loss(z, [caption], tl, return_details=True);native=details['loss'];clean=details['clean_sequence'];mask=details['sequence_mask'];flat=clean.reshape(-1,512);ids=mask.reshape(-1).nonzero(as_tuple=True)[0];count=len(ids);target=flat.index_select(0,ids);cond=details['token_cond'][:count];diff=model.DiffMLPs.train_diffusion;t=torch.zeros(count,device=dev,dtype=torch.long);noise=torch.randn_like(target);xt=diff.q_sample(target,t,noise=noise);eps=model.DiffMLPs.net(xt,t,c=cond);abar=torch.as_tensor(diff.alphas_cumprod[0],device=dev,dtype=xt.dtype);pred=(xt-torch.sqrt(1-abar)*eps)/torch.sqrt(abar);full=flat.index_copy(0,ids,pred).reshape(1,-1,512);zclean=full.permute(0,2,1);dec=ae.decode(zclean)[0,:n]*std+mean;joints=recover_from_ric_torch(dec)
  if kind=='nll':
   jp=recover_from_ric_root_detached(dec) if detach else joints;phys,_=sticking_velocity_nll(jp,sup,n)
  else:
   targetlatent=ztar if kind=='target' else ztemporal
   if targetlatent is None:raise ValueError('temporal target requested but no --temporal-targets supplied')
   targetz=targetlatent.permute(0,2,1).reshape(-1,512);phys=(pred-targetz.index_select(0,ids)).square().mean()
  return native,phys,joints,zclean,mask
 def metrics(j):
  b=torch.tensor([0,3,6,9,12,13,14,15,16,17,18,19,20,21],device=dev);f=torch.tensor([7,8,10,11],device=dev);j0=recover_from_ric_torch(feat);return {'root_displacement_rmse_m':float((j[:,0]-j0[:,0]).square().sum(-1).mean().sqrt()),'noncontact_displacement_rmse_m':float((j[:,b]-j0[:,b]).square().mean().sqrt()),'foot_position_error_vs_AE_target_m':float((j[:,f]-target_joints[:,f]).square().mean().sqrt()),'fixed_B6_nll':float(sticking_velocity_nll(j,sup,n)[0])}
 initial_rng=rng_snapshot();base_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};trainable_initial={k:v.detach().cpu().clone() for k,v in model.named_parameters() if v.requires_grad};initial_opt=copy.deepcopy(opt.state_dict());rows=[];baseline_after=None;delta_saves={}
 arms=([('D0_native',False,'zero'),('D3_projected_target',False,'target')] if a.only_targets else [('D0_native',False,'zero'),('D1_unrestricted_B6',False,'nll'),('D2_root_detached_B6',True,'nll'),('D3_projected_target',False,'target')])
 if ztemporal is not None:arms.append(('D4_temporally_faithful_target',False,'temporal'))
 for name,detach,kind in arms:
  model.load_state_dict(base_model,strict=False);opt.load_state_dict(initial_opt);[g.update(lr=g['lr']*a.update_scale) for g in opt.param_groups];rng_restore(initial_rng);opt.zero_grad(set_to_none=True);native,phys,jpre,zpre,mask=objective(detach,kind if name!='D0_native' else 'nll');pre=metrics(jpre.detach());
  if name=='D0_native':lam=0.0
  else:
   gd=torch.autograd.grad(native,params,retain_graph=True,allow_unused=True);gp=torch.autograd.grad(phys,params,retain_graph=True,allow_unused=True);lam=.05*norm(gd)/max(norm(gp),1e-30)
  total=native+lam*phys if name!='D0_native' else native;total.backward();opt.step();rng_restore(initial_rng);post_native,post_phys,jpost,_,_=objective(detach,kind if name!='D0_native' else 'nll');post=metrics(jpost.detach());
  # Store the actual AdamW displacement, including inherited moment and decay
  # effects. For auxiliary arms store candidate-minus-native incremental d_phys.
  current=dict(model.named_parameters());full_delta={k:current[k].detach().cpu()-v for k,v in trainable_initial.items()}
  if name=='D0_native':
   baseline_delta=full_delta
   if not a.only_targets:delta_saves['D0_native']={k:v.to(torch.float16) for k,v in full_delta.items()}
  elif a.delta_dir is not None:delta_saves[name]={k:(v-baseline_delta[k]).to(torch.float16) for k,v in full_delta.items()}
  row={'method':name,'panel_index':panel_index,'motion_id':str(arr['motion_ids'][idx]),'active_transitions':int(sticking_velocity_nll(jpre.detach(),sup,n)[1]['transitions']),'lambda':lam,'native_loss_pre':float(native.detach()),'physical_loss_pre':float(phys.detach()),'native_loss_post':float(post_native.detach()),'physical_loss_post':float(post_phys.detach()),'grad_native_norm':norm(gd) if name!='D0_native' else None,'grad_physical_norm':norm(gp) if name!='D0_native' else None,'grad_ratio_weighted':lam*norm(gp)/max(norm(gd),1e-30) if name!='D0_native' else 0.0,'pre':pre,'post':post}
  row['parameter_delta_rms']=math.sqrt(sum(float((dict(model.named_parameters())[k].detach().cpu()-v).double().square().sum()) for k,v in trainable_initial.items())/max(sum(v.numel() for v in trainable_initial.values()),1))
  rows.append(row);print(json.dumps({'method':name,'lambda':lam,'pre':pre,'post':post}),flush=True)
  if name=='D0_native':baseline_after=jpost.detach().cpu()
  else:
   jj=jpost.detach().cpu();row['incremental_vs_D0_root_rms_m']=float((jj[:,0]-baseline_after[:,0]).square().mean().sqrt());row['incremental_vs_D0_foot_rms_m']=float((jj[:,[7,8,10,11]]-baseline_after[:,[7,8,10,11]]).square().mean().sqrt())
  model.load_state_dict(base_model,strict=False);opt.load_state_dict(initial_opt);rng_restore(initial_rng)
 model.load_state_dict(base_model,strict=False);opt.load_state_dict(initial_opt);rng_restore(initial_rng)
 def same(x,y):
  if torch.is_tensor(x) and torch.is_tensor(y):return torch.equal(x.detach().cpu(),y.detach().cpu())
  if isinstance(x,dict) and isinstance(y,dict):return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
  if isinstance(x,(list,tuple)) and isinstance(y,(list,tuple)):return len(x)==len(y) and all(same(u,v) for u,v in zip(x,y))
  return x==y
 restored_model=all(torch.equal(model.state_dict()[k].detach().cpu(),v) for k,v in base_model.items());restored_opt=same(opt.state_dict(),initial_opt);rng_after=rng_snapshot();restored_rng=torch.equal(rng_after[2],initial_rng[2]) and all(torch.equal(x,y) for x,y in zip(rng_after[3],initial_rng[3])) and rng_after[0]==initial_rng[0] and pickle.dumps(rng_after[1])==pickle.dumps(initial_rng[1])
 a.output.mkdir(parents=True,exist_ok=True);(a.output/'reversible_parameter_update.json').write_text(json.dumps({'checkpoint':str(a.checkpoint),'checkpoint_total_it':ck['total_it'],'optimizer':'checkpoint AdamW state; lr=2e-6; beta=(.9,.99); epsilon 1e-8; wd=1e-5','optimizer_parameter_layout':optimizer_layout,'update_scale':a.update_scale,'base_learning_rate':initial_opt['param_groups'][0]['lr'],'physical_weight':'calibrated per objective to 5% of native parameter-gradient norm','teacher_provenance':'ztar is encoded directly from B1_coord25_features; no second encode of B3 decoded features','teacher_decoded_vs_saved_B3_feature_rmse':teacher_reconstruction_rmse,'temporal_target_path':str(a.temporal_targets) if a.temporal_targets else None,'seed':a.seed,'split':a.split,'array_index':idx,'device':str(dev),'restoration':'model, optimizer and RNG restored after every arm; final restoration exact by state_dict reload','restoration_verified':{'model':restored_model,'optimizer':restored_opt,'rng':restored_rng},'delta_artifact':'incremental candidate-minus-native actual AdamW parameter displacements stored as float16; D0_native stores full native displacement','results':rows},indent=2)+'\n')
 if a.delta_dir is not None:
  a.delta_dir.mkdir(parents=True,exist_ok=True)
  torch.save(delta_saves,a.delta_dir/'actual_adamw_deltas.pt')
if __name__=='__main__':main()
