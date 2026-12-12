#!/usr/bin/env python3
"""Read-only matched per-motion parameter-gradient probe for Arms B/C.

One process per arm/GPU. The only operation on model parameters is autograd.grad;
no optimizer is constructed or stepped.
"""
import argparse, importlib.util, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/'experiments'/'from_scratch'
OUT=EXP/'diagnostics'/'physical_gradient_coordination'
CKPTS={
 'B':Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar'),
 'C':Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'),
}
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
DATA=Path('/disk4/jaehoon/HumanML3D')
TIMESTEPS=[0,1,2,5,10,15,20,24,30,40,45,49]
MOTION_IDS=['001637','M009433','M005441','M014280','M012187']
NOISE_SEEDS=[5317,9413]
SIGMA_VEL_SQ=8.793241e-7
TRAIN_B=64; ENDPOINT_K=8; NORM_SCALE=10240.0

def load_ui():
 p='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
 s=importlib.util.spec_from_file_location('ui_gradient_coord',p); m=importlib.util.module_from_spec(s); sys.modules[s.name]=m; s.loader.exec_module(m); return m

def stats(g, names):
 out={}
 groups={'transformer':[],'diffusion_mlp':[],'prediction_output':[],'input_context_projection':[]}
 for name,x in zip(names,g):
  if x is None: continue
  if name.startswith('MARTransformer.'): key='transformer'
  elif name.startswith('DiffMLPs.net.final_layer.'): key='prediction_output'
  elif name.startswith('DiffMLPs.net.'): key='diffusion_mlp'
  else: key='input_context_projection'
  groups[key].append((name,x))
 groups['all']=[(n,x) for xs in groups.values() for n,x in xs]
 for key,xs in groups.items():
  if xs:
   out[key]=float(torch.stack([x.detach().float().square().sum(dtype=torch.float64) for _,x in xs]).sum().sqrt())
  else: out[key]=0.0
 return out

def group_dot_cos(g1,g2,names):
 acc={k:[0.,0.,0.] for k in ['all','transformer','diffusion_mlp','prediction_output','input_context_projection']}
 for name,a,b in zip(names,g1,g2):
  if a is None or b is None: continue
  key=('transformer' if name.startswith('MARTransformer.') else
       'prediction_output' if name.startswith('DiffMLPs.net.final_layer.') else
       'diffusion_mlp' if name.startswith('DiffMLPs.net.') else 'input_context_projection')
  for k in ['all',key]:
   acc[k][0]+=float((a.detach().double()*b.detach().double()).sum())
   acc[k][1]+=float(a.detach().double().square().sum())
   acc[k][2]+=float(b.detach().double().square().sum())
 return {k:{'dot':v[0],'cosine':v[0]/max(math.sqrt(v[1]*v[2]),1e-30)} for k,v in acc.items()}

def load_motion_assets(device,motion_ids):
 z=np.load(REF,allow_pickle=False); allids=z['motion_ids'].tolist(); choose=[allids.index(x) for x in motion_ids]
 items=json.loads((EXP/'diagnostics'/'representation_diagnostic'/'subset_64_manifest.json').read_text()); lookup={r['motion_id']:r for r in items}
 evm=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'); evs=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
 tm=torch.as_tensor(np.load(DATA/'Mean.npy'),device=device,dtype=torch.float32); ts=torch.as_tensor(np.load(DATA/'Std.npy'),device=device,dtype=torch.float32)
 lens=z['lengths'][choose].astype(int); motion_phys=z['normalized_motions'][choose]*evs+evm
 x=torch.as_tensor((motion_phys-tm.cpu().numpy())/ts.cpu().numpy(),device=device,dtype=torch.float32)
 return z,choose,lens,motion_phys,x,lookup,tm,ts

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--arm',choices=['B','C'],required=True); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--component-only',action='store_true'); args=ap.parse_args()
 motion_ids=['001637','M009433'] if args.component_only else MOTION_IDS; noise_seeds=[5317] if args.component_only else NOISE_SEEDS; timesteps=[0,24,49] if args.component_only else TIMESTEPS
 device=torch.device(args.device); torch.set_num_threads(4); torch.cuda.set_device(device); OUT.mkdir(parents=True,exist_ok=True)
 sys.path.insert(0,str(ROOT)); sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
 from models.MARDM import MARDM_models
 from models.AE import AE_models
 from models.endpoint_reconstruction import infer_coherent_b6_supervision, recover_from_ric_torch, support_point_positions_torch, velocity_residual, gaussian_episode_nll, compute_ddpm_vlb_terms
 from original_raw_B6_source.inference import load_model as load_b6_model
 ckpath=CKPTS[args.arm]
 if not ckpath.exists(): raise FileNotFoundError(ckpath)
 _,panel_idx,lens,motion_phys,x,lookup,tm,ts=load_motion_assets(device,motion_ids)
 panel=json.loads((EXP/'diagnostics'/'representation_diagnostic'/'subset_64_manifest.json').read_text()); item_by={r['motion_id']:r for r in panel}
 captions=[item_by[m]['caption'] for m in motion_ids]; cats=[item_by[m]['category'] for m in motion_ids]
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(device)
 ck=torch.load(ckpath,map_location='cpu',weights_only=False); model.load_state_dict(ck['ema_mardm'],strict=False); model.eval()
 ae=AE_models['AE_Model'](input_width=67).to(device); ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']); ae.eval(); ae.requires_grad_(False)
 b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval(); b6.requires_grad_(False)
 ui=load_ui(); cfg=ui.Config(name='gradient_coordination',arm='unrestricted')
 with torch.no_grad():
  z0=ae.encode(x).permute(0,2,1).contiguous(); cond=model.encode_text(captions)
 B,L,D=z0.shape; lengths_tok=torch.as_tensor(lens//4,device=device,dtype=torch.long); valid=torch.arange(L,device=device)[None,:]<lengths_tok[:,None]
 pad=~valid; names_params=[n for n,p in model.named_parameters() if p.requires_grad]; params=[p for p in model.parameters() if p.requires_grad]
 # One coherent B6 geometry/path per reference, frozen across every t, noise draw, arm and mask context.
 supervision=[]
 for i in range(B):
  joints=recover_from_ric_torch(torch.as_tensor(motion_phys[i,:lens[i]].astype(np.float32))[None])[0].cpu().numpy()
  supervision.append(infer_coherent_b6_supervision(b6,ui,joints,cfg,seed=77301+i))
 rows=[]; saved_estimates={}; t0=time.time(); diff=model.DiffMLPs.train_diffusion; T=diff.num_timesteps
 for mi in range(B):
  n=int(lengths_tok[mi]); target=z0[mi:mi+1]; cond_i=cond[mi:mi+1]; valid_i=valid[mi:mi+1]; pad_i=pad[mi:mi+1]
  sup=supervision[mi]; geom=sup['geom'].to(device=device,dtype=torch.float32)
  # Fixed training-like MAR mask and replacements, independent of timestep/context.
  for ns,seed in enumerate(noise_seeds):
   gen=torch.Generator(device=device).manual_seed(seed+mi*100)
   rand_time=torch.rand((),generator=gen,device=device); mask_prob=torch.cos(rand_time*math.pi*.5)
   nmask=max(1,int(torch.round(mask_prob*n).item())); order=torch.randperm(n,generator=gen,device=device); mask=torch.zeros((1,L),dtype=torch.bool,device=device); mask[0,order[:nmask]]=True
   mr=(torch.rand((1,L),generator=gen,device=device)<.1)&mask
   mm=(torch.rand((1,L),generator=gen,device=device)<.88)&mask&~mr
   partial_in=target.clone(); partial_in=torch.where(mr[...,None],torch.randn(target.shape,generator=gen,device=device),partial_in); partial_in=torch.where(mm[...,None],model.mask_latent.repeat(1,L,1),partial_in)
   noise=torch.randn(target.shape,generator=gen,device=device,dtype=target.dtype)
   for ti in timesteps:
    for context in ['partial_hybrid','all_mask_full_prediction']:
     inp=partial_in if context=='partial_hybrid' else model.mask_latent.repeat(1,L,1)
     zcond=model.forward(inp,cond_i,pad_i,force_mask=False)
     selected=mask if context=='partial_hybrid' else valid_i
     tt=torch.full((int(selected.sum()),),ti,device=device,dtype=torch.long)
     xt=diff.q_sample(target.expand_as(noise)[selected],tt,noise=noise[selected])
     pred_sel=model.DiffMLPs.net(xt,tt,c=zcond[selected])
     pred=target.clone().index_copy(1,selected[0].nonzero(as_tuple=True)[0],pred_sel[None])
     # VLB uses sequence-summed token nats; only selected predictions contribute.
     vlb=compute_ddpm_vlb_terms(diff,target.expand_as(pred)[selected],xt,pred_sel,tt)
     if ti==0: mc_vlb=float(TRAIN_B/ENDPOINT_K); mc_phys=float(TRAIN_B/ENDPOINT_K)
     else: mc_vlb=float(TRAIN_B/(TRAIN_B-ENDPOINT_K)*(T-1)); mc_phys=1.0
     vlb_raw=vlb['L_T'].sum()+vlb['step_nll'].sum()
     vlb_train=vlb['L_T'].sum()+mc_vlb*vlb['step_nll'].sum()
     # Hybrid endpoint reconstruction: clean GT at unmasked valid tokens. All-mask predicts all valid tokens.
     coherent=pred if context=='all_mask_full_prediction' else torch.where(mask[...,None],pred,target)
     coherent=torch.where(valid_i[...,None],coherent,torch.zeros_like(coherent))
     feat=ae.decode(coherent.permute(0,2,1))*ts+tm
     joints=recover_from_ric_torch(feat)
     phys=feat.new_zeros(())
     for side,ai,ti2,ek in [(0,7,10,'episodes_left'),(1,8,11,'episodes_right')]:
      points=support_point_positions_torch(joints[:,:,ai],joints[:,:,ti2],geom[side:side+1]).squeeze(0)
      for lm,a,e in sup[ek]:
       if e-a<=1: continue
       ph=points[a:e,lm][:,[0,2]]; res=velocity_residual(ph); phys=phys+gaussian_episode_nll(res,e-a,SIGMA_VEL_SQ)
     # Gradients are raw sequence-summed VLB and raw physical likelihood, same per-motion reduction.
     gd=torch.autograd.grad(vlb_raw,params,retain_graph=True,allow_unused=True)
     gp=torch.autograd.grad(phys,params,retain_graph=True,allow_unused=True)
     gdtr=torch.autograd.grad(vlb_train,params,retain_graph=True,allow_unused=True)
     gp_current=tuple(None if g is None or ti!=0 else g*mc_phys for g in gp)
     gp_candidate_mean=gp  # average objective across a uniform sampled timestep grid
     gp_candidate_sum=tuple(None if g is None else g*T for g in gp)
     ngd=stats(gd,names_params); ngp=stats(gp,names_params); ngdt=stats(gdtr,names_params)
     ngpc=stats(gp_current,names_params); ngpm=stats(gp_candidate_mean,names_params); ngps=stats(gp_candidate_sum,names_params)
     align=group_dot_cos(gd,gp,names_params); align_mean_candidate=group_dot_cos(gdtr,gp_candidate_mean,names_params); align_sum_candidate=group_dot_cos(gdtr,gp_candidate_sum,names_params)
     align_train=group_dot_cos(gdtr,gp_current,names_params) if ti==0 else None
     # Output-space gradients expose where the two objectives differ before parameter Jacobians.
     gout_d=torch.autograd.grad(vlb_raw,pred_sel,retain_graph=True,allow_unused=True)[0]
     gout_p=torch.autograd.grad(phys,pred_sel,retain_graph=True,allow_unused=True)[0]
     if gout_d is None: gout_d=torch.zeros_like(pred_sel)
     if gout_p is None: gout_p=torch.zeros_like(pred_sel)
     latent_dot=float((gout_d.double()*gout_p.double()).sum()); latent_cos=latent_dot/max(float(gout_d.double().norm()*gout_p.double().norm()),1e-30)
     gp_j=torch.autograd.grad(phys,joints,retain_graph=False,allow_unused=True)[0]
     key=f'{MOTION_IDS[mi]}_{context}_t{ti}_noise{seed}'
     saved_estimates[key]=feat.detach()[0,:lens[mi]].float().cpu().numpy().astype(np.float32)
     row={'arm':args.arm,'checkpoint_total_it':int(ck['total_it']),'weights':'EMA','motion_id':MOTION_IDS[mi],'category':cats[mi],'panel_index':int(panel_idx[mi]),'noise_seed':seed,'timestep':ti,'context':context,'n_valid_tokens':n,'partial_mask_fraction':float(mask.sum()/n),'selected_prediction_tokens':int(selected.sum()),'raw_vlb_nats':float(vlb_raw.detach()),'raw_physical_nll':float(phys.detach()),'norm_scale':NORM_SCALE,'raw_gradient_norms':{'data':ngd,'physical':ngp},'training_mc_weighted_gradient_norms':{'data':ngdt,'current_endpoint_physical':ngpc},'current_training_weighted_alignment':align_train,'candidate_uniform_time_mean_physical_norms':ngpm,'candidate_uniform_time_sum_physical_norms':ngps,'raw_alignment':align,'candidate_mean_alignment_vs_mc_vlb':align_mean_candidate,'candidate_sum_alignment_vs_mc_vlb':align_sum_candidate,'latent_output_gradient':{'data_norm':float(gout_d.norm()),'physical_norm':float(gout_p.norm()),'dot':latent_dot,'cosine':latent_cos},'physical_decoded_joint_gradient_norm':float(gp_j.norm()) if gp_j is not None else 0.0,'timestep_mc_weights':{'current_physical_endpoint':mc_phys if ti==0 else 0.0,'candidate_uniform_time_mean_physical':1.0,'candidate_uniform_time_sum_physical':float(T),'vlb':mc_vlb},'contact_episodes':sum(len(sup[k]) for k in ['episodes_left','episodes_right'])}
     rows.append(row)
     del gd,gp,gdtr,gp_current,gp_candidate_mean,gp_candidate_sum,vlb_raw,vlb_train,phys,feat,joints,gp_j,pred_sel,pred,xt,zcond,coherent
     torch.cuda.empty_cache()
    print(f"arm={args.arm} motion={MOTION_IDS[mi]} noise={seed} t={ti} done elapsed={time.time()-t0:.1f}s",flush=True)
 ck_info={'arm':args.arm,'checkpoint':str(ckpath),'checkpoint_total_it':int(ck['total_it']),'ema':True,'gpu':torch.cuda.get_device_name(device),'device':str(device),'timesteps':TIMESTEPS,'motion_ids':MOTION_IDS,'noise_seeds':NOISE_SEEDS,'sigma_vel_sq':SIGMA_VEL_SQ,'training_endpoint_subset_size':ENDPOINT_K,'training_batch_size':TRAIN_B,'norm_scale':NORM_SCALE,'parameter_updates':False,'context_protocol':{'partial_hybrid':'cosine-sampled MAR mask plus training random/mask replacement; physics uses predicted x0 on selected positions and exact clean reference target elsewhere.','all_mask_full_prediction':'every valid Transformer token is mask_latent and all valid noisy latent tokens are predicted; physics decodes only predicted valid latents.'},'notes':['Raw gradient reduction sums token VLB nats and B6 sticking-episode Gaussian velocity NLL per sequence.','Training MC weighted norms apply the existing endpoint/intermediate inverse sampling probabilities to VLB and endpoint-only likelihood. Candidate multi-timestep physical weights are reported separately and are not current training objective weights.','B6 geometry and coherent reference episode membership are fixed across t, noise, and context.']}
 suffix='_components' if args.component_only else ''
 np.savez_compressed(OUT/f'predicted_motion_estimates_{args.arm}{suffix}.npz',**saved_estimates)
 (OUT/f'gradient_rows_{args.arm}{suffix}.json').write_text(json.dumps({'metadata':ck_info,'rows':rows},indent=2,allow_nan=False)+'\n')
 print(json.dumps({'arm':args.arm,'rows':len(rows),'elapsed_s':time.time()-t0,'device':torch.cuda.get_device_name(device)},indent=2),flush=True)

if __name__=='__main__': main()
