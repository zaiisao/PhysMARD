#!/usr/bin/env python3
"""Bounded sampler-fidelity autograd probe; no optimizer/update/checkpoint writes."""
import json,sys,time,math,csv,hashlib,importlib.util
from pathlib import Path
import numpy as np, torch

OUT=Path(__file__).resolve().parent; OUT.mkdir(parents=True,exist_ok=True)
REPO=Path('/home/sogang/jaehoon/MARDM/physical_gradient_workspace')
sys.path.insert(0,str(REPO))
sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from models.MARDM import MARDM_models
from models.AE import AE_models
from models.endpoint_reconstruction import recover_from_ric_torch,support_point_positions_torch,infer_coherent_b6_supervision
from original_raw_B6_source.inference import load_model as load_b6_model
from physmard_reconciliation_kernels import covariance_risk

CKPT=Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar')
AE_CKPT=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
B6_CKPT=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
PANEL=Path('/home/sogang/jaehoon/MARDM/physical_gradient_workspace/experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json')
SAVED=Path('/home/sogang/jaehoon/MARDM/physical_gradient_workspace/experiments/from_scratch/diagnostics/physical_gradient_coordination/denoising_completion_samples.npz')
SIGMA2=8.793241e-7; FPS=20.; DEVICE='cuda:2'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def motion_loss(z,ae,tm,ts,sups,geoms,length):
 feat=ae.decode(z.transpose(1,2))*ts+tm
 joints=recover_from_ric_torch(feat)
 loss=feat.new_zeros(()); all_world=[]; all_root=[]; all_rel=[]; mask=None
 root=joints[0,:,0][:,[0,2]]
 for side,ai,ti,key in [(0,7,10,'episodes_left'),(1,8,11,'episodes_right')]:
  pts=support_point_positions_torch(joints[:,:,ai],joints[:,:,ti],geoms[side:side+1]).squeeze(0)
  for lm,a,e in sups[key]:
   if e-a<=1: continue
   p=pts[a:e,lm][:,[0,2]]
   dv=p[1:]-p[:-1]
   loss=loss+(dv.square().sum()/(2*SIGMA2)+(e-a-1)*math.log(2*math.pi*SIGMA2))
   rv=(root[a+1:e]-root[a:e-1]) * FPS
   wv=dv*FPS; rel=wv-rv
   all_world.extend(wv); all_root.extend(rv); all_rel.extend(rel)
 return loss,feat, (np.asarray(torch.stack(all_root).detach().cpu()),np.asarray(torch.stack(all_rel).detach().cpu()),np.asarray(torch.stack(all_world).detach().cpu()))

def predict(net,x,t,c): return net(x,torch.tensor([t],device=x.device,dtype=torch.long),c=c)

def ddim_chain(net,diff,x,t,c,schedule):
 """Direct-x0 deterministic DDIM, listed current indices include final 0 call."""
 cur=x; calls=0; final=None
 al=torch.as_tensor(diff.alphas_cumprod,device=x.device,dtype=x.dtype)
 for i,ti in enumerate(schedule):
  tt=torch.tensor([ti],device=x.device,dtype=torch.long)
  x0=net(cur,tt,c=c); calls+=1; final=x0
  if i==len(schedule)-1: break
  nxt=schedule[i+1]
  eps=(cur-torch.sqrt(al[ti])*x0)/torch.sqrt(1-al[ti])
  cur=torch.sqrt(al[nxt])*x0+torch.sqrt(1-al[nxt])*eps
 return final,calls

def historic_two_call(net,diff,x,t,c):
 """PIDM helper reduced_steps=0: prediction at t, deterministic t->0, then x0 at 0."""
 al=torch.as_tensor(diff.alphas_cumprod,device=x.device,dtype=x.dtype)
 tt=torch.tensor([t],device=x.device,dtype=torch.long)
 x0t=net(x,tt,c=c)
 eps=(x-torch.sqrt(al[t])*x0t)/torch.sqrt(1-al[t])
 x_at0=torch.sqrt(al[0])*x0t+torch.sqrt(1-al[0])*eps
 x00=net(x_at0,torch.zeros((1,),device=x.device,dtype=torch.long),c=c)
 return x00,2

def ddpm_chain(net,diff,x,t,c,noise_seed):
 cur=x; calls=0
 gen=torch.Generator(device=x.device).manual_seed(noise_seed)
 for ti in range(t,-1,-1):
  tt=torch.tensor([ti],device=x.device,dtype=torch.long)
  out=diff.p_mean_variance(net,cur,tt,clip_denoised=False,model_kwargs={'c':c}); calls+=1
  if ti==0: cur=out['pred_xstart']; continue
  eps=torch.randn(cur.shape,generator=gen,device=x.device,dtype=cur.dtype)
  cur=out['mean']+torch.exp(.5*out['log_variance'])*eps
 return cur,calls

def grad_eval(fn,x,context,param,ae,tm,ts,sups,geoms,length):
 x=x.detach().requires_grad_(True); context=context.detach().requires_grad_(True)
 z,calls=fn(x,context)
 loss,feat,v=motion_loss(z,ae,tm,ts,sups,geoms,length)
 gx,gc,gp=torch.autograd.grad(loss,(x,context,param),retain_graph=False)
 return float(loss.detach()),gx.detach(),gc.detach(),gp.detach(),v,calls

def main():
 device=torch.device(DEVICE); torch.cuda.set_device(device); torch.set_num_threads(4)
 cfg=importlib.util.spec_from_file_location('ui_replay','/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py');ui=importlib.util.module_from_spec(cfg);sys.modules[cfg.name]=ui;cfg.loader.exec_module(ui)
 ref=np.load(REF,allow_pickle=False); ids=ref['motion_ids'].tolist(); index={mid:i for i,mid in enumerate(ids)}
 panel=json.load(open(PANEL)); panel_items=panel if isinstance(panel,list) else panel.get('items',panel.get('motions',[])); by={r.get('motion_id',r.get('id')):r for r in panel_items}
 selected=['001637','M009433','M005441','M014280']
 for mid in selected:
  if mid not in index: raise KeyError(f'{mid} absent from fixed validation reference panel')
 evm=np.load('/home/sogang/jaehoon/MARDM/manuscript_reconciliation_workspace/utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
 evs=np.load('/home/sogang/jaehoon/MARDM/manuscript_reconciliation_workspace/utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
 tm_np=np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype(np.float32); ts_np=np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype(np.float32)
 ck=torch.load(CKPT,map_location='cpu',weights_only=False); print('checkpoint keys',list(ck)[:20], 'total_it',ck.get('total_it'))
 weight_key='ema_mardm' if 'ema_mardm' in ck else 'mardm'
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(device)
 miss,unexp=model.load_state_dict(ck[weight_key],strict=False); del ck; model.eval().requires_grad_(False)
 param=model.DiffMLPs.net.final_layer.linear.weight
 param.requires_grad_(True); param_snapshot=param.detach().clone()
 ae=AE_models['AE_Model'](input_width=67).to(device); ae.load_state_dict(torch.load(AE_CKPT,map_location='cpu',weights_only=False)['ae'],strict=True); ae.eval().requires_grad_(False)
 b6=load_b6_model('cpu',checkpoint=str(B6_CKPT)).eval().to(device).requires_grad_(False)
 tm=torch.as_tensor(tm_np,device=device);ts=torch.as_tensor(ts_np,device=device)
 saved=np.load(SAVED,allow_pickle=False); rows=[]; records=[]; velocity_arrays={}
 diff=model.DiffMLPs.train_diffusion; al=torch.as_tensor(diff.alphas_cumprod,device=device,dtype=torch.float32)
 for mi,mid in enumerate(selected):
  idx=index[mid]; length=int(ref['lengths'][idx]); raw=ref['normalized_motions'][idx,:length]*evs+evm
  train=(raw-tm_np)/ts_np; xt_clean=ae.encode(torch.as_tensor(train,device=device)[None]).transpose(1,2).detach()
  caption=by[mid].get('caption',by[mid].get('text',''))
  with torch.no_grad():
   text=model.encode_text([caption]); mask=model.mask_latent.repeat(1,xt_clean.shape[1],1)
   context=model.forward(mask,text,torch.zeros((1,xt_clean.shape[1]),device=device,dtype=torch.bool))[0]
   ref_joint=recover_from_ric_torch(torch.as_tensor(raw,device=device)[None]).squeeze(0).cpu().numpy()
  sup=infer_coherent_b6_supervision(b6,ui,ref_joint,ui.Config(name='e4_replay',arm='unrestricted'),seed=66400+mi)
  geom=sup['geom'].to(device).float(); valid_len=length
  for t in (9,24):
   if mid in ('001637','M009433') and t==24:
    xt=torch.as_tensor(saved[f'{mid}_t24_xt'],device=device,dtype=torch.float32)[None]
   else:
    seed=772001+mi*100+t; noise=torch.randn(xt_clean.shape,generator=torch.Generator(device=device).manual_seed(seed),device=device)
    xt=torch.sqrt(al[t])*xt_clean+torch.sqrt(1-al[t])*noise
   # Each method sees the exact same z_t, context, fixed plan and geometry.
   if t==9: sched=[9,8,6,5,3,2,1,0]
   else: sched=[24,20,17,13,10,6,3,0]
   if mi==0 and t==9:
    # Numerical parity with the exact repository PIDM helper, not just a re-derived formula.
    from models.pidm_ddim import ddim_sample_x0
    def tt(v): return torch.as_tensor(v,device=device).float()
    betas=diff.betas; alphas=1.0-betas
    ddict={'alphas':tt(alphas),'alphas_prod':tt(diff.alphas_cumprod),
      'sqrt_recip_alphas_cumprod':tt(diff.sqrt_recip_alphas_cumprod),
      'sqrt_recipm1_alphas_cumprod':tt(diff.sqrt_recipm1_alphas_cumprod),
      'posterior_mean_coef1':tt(diff.posterior_mean_coef1),'posterior_mean_coef2':tt(diff.posterior_mean_coef2),
      'sqrt_recip_alphas':tt(np.sqrt(1.0/alphas)),
      'noise_mean_coeff':tt(np.sqrt(1.0/alphas)*(1.0-alphas)/np.sqrt(1.0-diff.alphas_cumprod))}
    helper=ddim_sample_x0(xt,torch.tensor([t],device=device),lambda xx,ss:model.DiffMLPs.net(xx,ss,c=context),xt.shape,0,0.,ddict,model_pred_mode='x0')
    manual,_=historic_two_call(model.DiffMLPs.net,diff,xt,t,context)
    helper_parity=float((helper-manual).abs().max().detach().cpu())
   else: helper_parity=None
   funcs={
    'one_step':lambda x,cc:(predict(model.DiffMLPs.net,x,t,cc),1),
    'historical_two_call':lambda x,cc:historic_two_call(model.DiffMLPs.net,diff,x,t,cc),
    'eight_call_ddim':lambda x,cc:ddim_chain(model.DiffMLPs.net,diff,x,t,cc,sched),
    'full_ddim':lambda x,cc:ddim_chain(model.DiffMLPs.net,diff,x,t,cc,list(range(t,-1,-1))),
   }
   gradients={}; cgradients={}; pgradients={}; results={}; vv={}
   for name,fn in funcs.items():
    loss,g,gc,gp,v,calls=grad_eval(fn,xt,context,param,ae,tm,ts,sup,geom,valid_len)
    gradients[name]=g;cgradients[name]=gc;pgradients[name]=gp;results[name]=(loss,calls);vv[name]=v
    rows.append(dict(motion_id=mid,length=length,timestep=t,method=name,model_calls=calls,physical_nll=loss,input_grad_norm=float(g.norm().cpu()),conditioning_grad_norm=float(gc.norm().cpu()),final_layer_weight_grad_norm=float(gp.norm().cpu()),sampler='deterministic'))
   # Stochastic full reverse: four independent fixed innovation streams, sequential autograd.
   mc_grads=[];mc_cgrads=[];mc_pgrads=[]; mc_v=[];mc_loss=[]
   for k in range(4):
    seed=990001+mi*10000+t*10+k
    loss,g,gc,gp,v,calls=grad_eval(lambda x,cc:ddpm_chain(model.DiffMLPs.net,diff,x,t,cc,seed),xt,context,param,ae,tm,ts,sup,geom,valid_len)
    mc_grads.append(g);mc_cgrads.append(gc);mc_pgrads.append(gp);mc_v.append(v);mc_loss.append(loss)
   gmc=torch.stack(mc_grads).mean(0); cgmc=torch.stack(mc_cgrads).mean(0); pgmc=torch.stack(mc_pgrads).mean(0); mc_vel=[np.stack([v[j] for v in mc_v]) for j in range(3)]
   rows.append(dict(motion_id=mid,length=length,timestep=t,method='full_ddpm_mc4',model_calls=t+1,
      physical_nll=float(np.mean(mc_loss)),input_grad_norm=float(gmc.norm().cpu()),
      conditioning_grad_norm=float(cgmc.norm().cpu()),final_layer_weight_grad_norm=float(pgmc.norm().cpu()),sampler='stochastic; 4 matched fixed innovation paths'))
   # Fixed-reference episode mask over all valid transitions, binary transition weights.
   m=np.zeros(max(len(mc_vel[0][0]),1),np.float64); off=0
   for side,key in enumerate(('episodes_left','episodes_right')):
    for lm,a,e in sup[key]:
     n=max(0,e-a-1);m[off:off+n]=1;off+=n
   # For exact decomposition use all concatenated supported transitions with unit weights.
   # Component arrays are already concatenated over the same fixed B6 path.
   vroot,vrel,vworld=mc_vel
   pr=np.asarray(vv['one_step'][0]); prel=np.asarray(vv['one_step'][1]); pworld=np.asarray(vv['one_step'][2])
   mask=np.ones(vroot.shape[1],np.float64)
   if vroot.ndim!=3 or pworld.shape!=(vroot.shape[1],2):
    raise RuntimeError(f'velocity shape debug root={vroot.shape}, rel={vrel.shape}, world={vworld.shape}, point={pworld.shape}')
   risk=covariance_risk(vroot,vrel,mask,point=pworld,world=vworld)
   ref_root=[];ref_rel=[];ref_world=[]
   with torch.no_grad():
    j0=recover_from_ric_torch(torch.as_tensor(raw,device=device)[None]); r0=j0[0,:,0][:,[0,2]]
    for side,ai,ti,key_ep in [(0,7,10,'episodes_left'),(1,8,11,'episodes_right')]:
     pp=support_point_positions_torch(j0[:,:,ai],j0[:,:,ti],geom[side:side+1]).squeeze(0)
     for lm,a,e in sup[key_ep]:
      if e-a<=1:continue
      ww=(pp[a+1:e,lm][:,[0,2]]-pp[a:e-1,lm][:,[0,2]])*FPS
      rr=(r0[a+1:e]-r0[a:e-1])*FPS
      ref_world.extend(ww.detach().cpu().numpy());ref_root.extend(rr.detach().cpu().numpy());ref_rel.extend((ww-rr).detach().cpu().numpy())
   records.append(dict(motion_id=mid,length=length,timestep=t,n_mc=4,mc_loss_mean=float(np.mean(mc_loss)),
      mc_loss_sd=float(np.std(mc_loss,ddof=1)),mc_grad_norm=float(gmc.norm().cpu()),
      mc_conditioning_grad_norm=float(cgmc.norm().cpu()),mc_final_layer_weight_grad_norm=float(pgmc.norm().cpu()),
      mc_split_half_cosine_input=float(torch.nn.functional.cosine_similarity(torch.stack(mc_grads[:2]).mean(0).flatten(),torch.stack(mc_grads[2:]).mean(0).flatten(),dim=0).cpu()),
      mc_split_half_cosine_final_layer=float(torch.nn.functional.cosine_similarity(torch.stack(mc_pgrads[:2]).mean(0).flatten(),torch.stack(mc_pgrads[2:]).mean(0).flatten(),dim=0).cpu()),
      contact_transition_count=int(vroot.shape[1]),covariance_risk=risk,
      reference_component_velocity_error={'root_rmse':float(np.mean((vroot.mean(0)-np.asarray(ref_root))**2)**.5),
         'relative_rmse':float(np.mean((vrel.mean(0)-np.asarray(ref_rel))**2)**.5),
         'world_rmse':float(np.mean((vworld.mean(0)-np.asarray(ref_world))**2)**.5)},
      method_gradients={name:{'input_cosine_vs_mc':float(torch.nn.functional.cosine_similarity(g.flatten(),gmc.flatten(),dim=0).cpu()),
         'input_grad_norm_ratio_to_mc':float(g.norm().cpu()/(gmc.norm().cpu()+1e-20)),
         'conditioning_cosine_vs_mc':float(torch.nn.functional.cosine_similarity(cgradients[name].flatten(),cgmc.flatten(),dim=0).cpu()),
         'conditioning_grad_norm_ratio_to_mc':float(cgradients[name].norm().cpu()/(cgmc.norm().cpu()+1e-20)),
         'final_layer_weight_cosine_vs_mc':float(torch.nn.functional.cosine_similarity(pgradients[name].flatten(),pgmc.flatten(),dim=0).cpu()),
         'final_layer_weight_grad_norm_ratio_to_mc':float(pgradients[name].norm().cpu()/(pgmc.norm().cpu()+1e-20)),
         'loss':results[name][0], 'calls':results[name][1]} for name,g in gradients.items()}))
   for mi_idx,typ in enumerate(('root','relative','world')):
    velocity_arrays[f'{mid}_t{t}_ddpm_{typ}']=mc_vel[mi_idx].astype(np.float32)
    velocity_arrays[f'{mid}_t{t}_ddpm_{typ}_valid_mask']=np.ones(mc_vel[mi_idx].shape[1],np.uint8)
   velocity_arrays[f'{mid}_t{t}_point_root']=pr.astype(np.float32);velocity_arrays[f'{mid}_t{t}_point_relative']=prel.astype(np.float32);velocity_arrays[f'{mid}_t{t}_point_world']=pworld.astype(np.float32)
   velocity_arrays[f'{mid}_t{t}_reference_root']=np.asarray(ref_root,np.float32);velocity_arrays[f'{mid}_t{t}_reference_relative']=np.asarray(ref_rel,np.float32);velocity_arrays[f'{mid}_t{t}_reference_world']=np.asarray(ref_world,np.float32)
   velocity_arrays[f'{mid}_t{t}_noise_seed']=np.asarray([772001+mi*100+t if not (mid in ('001637','M009433') and t==24) else -1],np.int64)
   velocity_arrays[f'{mid}_t{t}_length']=np.asarray([length],np.int32)
   print(f'Done {mid} t={t}',flush=True)
 # finite-difference directional derivative for full DDIM on first case/t9 with common deterministic path
 fd=[]; mid=selected[0]; idx=index[mid]; length=int(ref['lengths'][idx]); raw=ref['normalized_motions'][idx,:length]*evs+evm; train=(raw-tm_np)/ts_np
 z0=ae.encode(torch.as_tensor(train,device=device)[None]).transpose(1,2).detach(); t=9; seed=772001
 noise=torch.randn(z0.shape,generator=torch.Generator(device=device).manual_seed(seed),device=device); xbase=(torch.sqrt(al[t])*z0+torch.sqrt(1-al[t])*noise).detach()
 with torch.no_grad():
  text=model.encode_text([by[mid].get('caption',by[mid].get('text',''))]); context=model.forward(model.mask_latent.repeat(1,z0.shape[1],1),text,torch.zeros((1,z0.shape[1]),device=device,dtype=torch.bool))[0]
 jref=recover_from_ric_torch(torch.as_tensor(raw,device=device)[None]).squeeze(0).cpu().numpy(); sup=infer_coherent_b6_supervision(b6,ui,jref,ui.Config(name='e4_fd',arm='unrestricted'),seed=66400)
 geom=sup['geom'].to(device).float()
 def fscalar(q):
  out,_=ddim_chain(model.DiffMLPs.net,diff,q,t,context,list(range(t,-1,-1))); l,_,_=motion_loss(out,ae,tm,ts,sup,geom,length); return l
 xvar=xbase.clone().requires_grad_(True); grad=torch.autograd.grad(fscalar(xvar),xvar)[0]
 randdir=torch.randn(xbase.shape,device=device,generator=torch.Generator(device=device).manual_seed(4301))
 # Give the independent random component a modest gradient projection so its
 # directional derivative is above the float32 cancellation floor.
 randdir=randdir+0.5*grad/(grad.norm()+1e-12)
 for di,vec in enumerate((randdir,grad/(grad.norm()+1e-12))):
  vec=vec/(vec.norm()+1e-12); deriv=float((grad*vec).sum().cpu())
  for eps in (1e-2,3e-2,1e-1):
   with torch.no_grad(): fdv=float(((fscalar(xbase+eps*vec)-fscalar(xbase-eps*vec))/(2*eps)).cpu())
   fd.append(dict(direction=di,epsilon=eps,autograd_directional=deriv,finite_difference=fdv,relative_error=abs(fdv-deriv)/max(abs(deriv),1e-8)))
 with (OUT/'E4_per_case.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 np.savez_compressed(OUT/'E2_velocities.npz',**velocity_arrays)
 (OUT/'E4_results.json').write_text(json.dumps({'status':'complete_bounded','checkpoint':str(CKPT),'checkpoint_sha256':sha(CKPT),
   'ae_checkpoint_sha256':sha(AE_CKPT),'b6_checkpoint_sha256':sha(B6_CKPT),'model_key':weight_key,'missing_keys_count':len(miss),'missing_keys_first20':miss[:20],'unexpected_keys_count':len(unexp),
   'device':torch.cuda.get_device_name(device),'diffusion_steps':int(diff.num_timesteps),'diffusion_schedule':'original training diffusion cosine schedule; zero-based indices',
   'historical_two_call_helper_max_abs_parity_error':helper_parity if 'helper_parity' in locals() else None,
   'methods':{'one_step':'1 prediction','historical_two_call':'exact PIDM helper reduced_steps=0: t->0 DDIM and final x0; 2 predictions','eight_call_ddim':'strictly decreasing t-specific 8-index schedule ending at 0','full_ddim':'all indices t,...,0, deterministic eta=0','full_ddpm':'all posterior transitions t,...,0, 4 independent innovation paths; report MC mean pathwise gradient'},
   'mc_records':records,'finite_difference':fd,'parameter_gradients':'gradient through final DDPM output projection weight only; conditioning and input-state gradients reported separately; no optimizer/parameter update executed',
 if not torch.equal(param.detach(),param_snapshot): raise RuntimeError('selected parameter changed unexpectedly')
 print('E4 saved; selected parameter unchanged',OUT)

if __name__=='__main__':main()
