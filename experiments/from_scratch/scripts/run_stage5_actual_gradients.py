#!/usr/bin/env python3
"""Matched parameter-gradient validation on actual EMA denoiser outputs, no steps."""
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]; EXP=ROOT/'experiments'/'from_scratch'; OUT=EXP/'diagnostics'/'probabilistic_trajectory_likelihood'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz'); DATA=Path('/disk4/jaehoon/HumanML3D')
CKPTS={k:Path(f'/disk2/janine/endpoint_recon_preflight/arm_{k}_96500/latest.tar') for k in 'ABC'}; AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
TGRID=[0,1,4,9,14,24,39,49]; SIGMA_VEL_SQ=8.793241e-7; ALPHA=129.76040575127476; BETA=92720.4348400563; NORM=10240.; MC_ENDPOINT=8.; MC_INTER=56.
MOTION_IDS=['001637','M009433','M005441','M014280','M012187']

def load_ui():
 p='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'; s=importlib.util.spec_from_file_location('ui_stage5_grad',p); m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m

def param_groups(names,grads):
 groups={'all':[],'transformer':[],'diffusion_mlp':[],'prediction_output':[],'input_context_projection':[]}
 for n,g in zip(names,grads):
  if g is None:continue
  k='transformer' if n.startswith('MARTransformer.') else 'prediction_output' if n.startswith('DiffMLPs.net.final_layer.') else 'diffusion_mlp' if n.startswith('DiffMLPs.net.') else 'input_context_projection'
  groups[k].append(g.detach().float())
  groups['all'].append(g.detach().float())
 return {k:float(torch.sqrt(sum((x.square().sum() for x in v),torch.zeros((),device=grads[0].device)))) if v else 0. for k,v in groups.items()}

def group_alignment(names,a,b):
 acc={k:[0.,0.,0.] for k in ['all','transformer','diffusion_mlp','prediction_output','input_context_projection']}
 for name,x,y in zip(names,a,b):
  if x is None or y is None:continue
  k='transformer' if name.startswith('MARTransformer.') else 'prediction_output' if name.startswith('DiffMLPs.net.final_layer.') else 'diffusion_mlp' if name.startswith('DiffMLPs.net.') else 'input_context_projection'
  dot=float((x.detach().double()*y.detach().double()).sum());nx=float(x.detach().double().square().sum());ny=float(y.detach().double().square().sum())
  for q in ['all',k]:acc[q][0]+=dot;acc[q][1]+=nx;acc[q][2]+=ny
 return {k:{'dot':v[0],'cosine':v[0]/max(math.sqrt(v[1]*v[2]),1e-30)} for k,v in acc.items()}

def dotcos(a,b):
 vals=[]
 for x,y in zip(a,b):
  if x is not None and y is not None: vals.append((x.detach().double(),y.detach().double()))
 dot=sum((x*y).sum() for x,y in vals); na=sum(x.square().sum() for x,y in vals).sqrt(); nb=sum(y.square().sum() for x,y in vals).sqrt()
 return {'dot':float(dot),'cosine':float(dot/(na*nb).clamp_min(1e-30))}

def gadd(*terms):
 out=[]
 for xs,scale in terms:
  out.append(tuple(None if g is None else g*scale for g in xs))
 n=len(out[0]); return tuple(None if all(v[i] is None for v in out) else sum((v[i] for v in out if v[i] is not None),torch.zeros_like(next(v[i] for v in out if v[i] is not None))) for i in range(n))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['B','C'],required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args()
 device=torch.device(args.device);torch.cuda.set_device(device);torch.set_num_threads(4);sys.path.insert(0,str(ROOT));sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
 from models.MARDM import MARDM_models
 from models.AE import AE_models
 from models.endpoint_reconstruction import recover_from_ric_torch,infer_coherent_b6_supervision,compute_ddpm_vlb_terms
 from models.probabilistic_trajectory import trajectory_nll
 from models.endpoint_reconstruction import LEFT_ANKLE,LEFT_TOE,RIGHT_ANKLE,RIGHT_TOE,support_point_positions_torch,velocity_residual,gaussian_episode_nll
 from original_raw_B6_source.inference import load_model as load_b6_model
 p=Path(__file__).resolve().parents[0]/'run_stage5_denoiser_validation.py';spec=importlib.util.spec_from_file_location('stage5base',p);base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
 motion,lengths,norm,items,cal_idx,eval_idx,tm,ts=base.prepare(device); ix={r['id']:i for i,r in enumerate(items)}
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(device);ck=torch.load(CKPTS[args.arm],map_location='cpu',weights_only=False);model.load_state_dict(ck['ema_mardm'],strict=False);model.eval()
 ae=AE_models['AE_Model'](input_width=67).to(device);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval();ae.requires_grad_(False)
 b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval();b6.requires_grad_(False);ui=load_ui();cfg=ui.Config(name='stage5_fixed_reference',arm='unrestricted')
 params=[p for p in model.parameters() if p.requires_grad];names=[n for n,p in model.named_parameters() if p.requires_grad];rows=[];t0=time.time()
 for mid in MOTION_IDS:
  i=ix[mid];it=items[i]; L=int(lengths[i]); x=torch.as_tensor(norm[i][None],device=device); world=torch.as_tensor(motion[i][None],device=device)
  with torch.no_grad(): z=ae.encode(x).permute(0,2,1).contiguous();cond=model.encode_text([it['caption']]);targetj=recover_from_ric_torch(world)[0,:L]
  sup=infer_coherent_b6_supervision(b6,ui,targetj.detach().cpu().numpy(),cfg,seed=77000+i);n=z.shape[1]; valid=torch.ones((1,n),dtype=torch.bool,device=device)
  for ctx in ['partial','all_mask']:
   # identical context and latent noise across every timestep and checkpoint
   gen=torch.Generator(device=device).manual_seed(99107+i);inp,mask=base.context_input(model,z,valid,gen,ctx)
   zcond=model.forward(inp,cond,~valid,force_mask=False)
   noise_gen=torch.Generator(device=device).manual_seed(1_109_107+i)
   noise=torch.randn(z.shape,generator=noise_gen,device=device,dtype=z.dtype)
   for ti in TGRID:
    diff=model.DiffMLPs.train_diffusion;t=torch.full((n,),ti,device=device,dtype=torch.long);xt=diff.q_sample(z[0],t,noise=noise[0]);predsel=model.DiffMLPs.net(xt,t,c=zcond[0]);pred=predsel[None]
    terms=compute_ddpm_vlb_terms(diff,z[0],xt,predsel,t); w=MC_ENDPOINT if ti==0 else MC_INTER
    vlb=((terms['L_T']+w*terms['step_nll'])*mask[0].float()).sum()
    coherent=torch.where(mask[...,None],pred,z);coherent=torch.where(valid[...,None],coherent,torch.zeros_like(coherent)); feat=ae.decode(coherent.permute(0,2,1))*ts+tm;joints=recover_from_ric_torch(feat)[0,:L]
    tr=trajectory_nll(targetj-joints,L,ALPHA,BETA)['nll']; ph=joints.new_zeros(());geom=sup['geom'].to(device=device,dtype=joints.dtype)
    for side,ai,ti2,key in [(0,LEFT_ANKLE,LEFT_TOE,'episodes_left'),(1,RIGHT_ANKLE,RIGHT_TOE,'episodes_right')]:
     pts=support_point_positions_torch(joints[None,:,ai],joints[None,:,ti2],geom[side:side+1]).squeeze(0)
     for lm,a,e in sup[key]:
      if e-a>1:ph=ph+gaussian_episode_nll(velocity_residual(pts[a:e,lm][:,[0,2]]),e-a,SIGMA_VEL_SQ)
    # Use the pooled calibrated likelihood and preserve the common sequence-summed nat scale.
    g_v=torch.autograd.grad(vlb,params,retain_graph=True,allow_unused=True)
    g_tr=torch.autograd.grad(tr,params,retain_graph=True,allow_unused=True)
    g_ph=torch.autograd.grad(ph,params,retain_graph=True,allow_unused=True)
    if ti==0:
     g_l0=torch.autograd.grad((terms['step_nll']*mask[0].float()).sum(),params,retain_graph=True,allow_unused=True)
     g_a=g_v;g_b=gadd((g_v,1.),(g_ph,MC_ENDPOINT));g_c=gadd((g_v,1.),(g_tr,MC_ENDPOINT));g_d=gadd((g_v,1.),(g_tr,MC_ENDPOINT),(g_ph,MC_ENDPOINT));g_e=gadd((g_v,1.),(g_l0,-MC_ENDPOINT),(g_tr,MC_ENDPOINT),(g_ph,MC_ENDPOINT))
    else:g_a=g_b=g_c=g_d=g_e=None;g_l0=None
    gvnorm=param_groups(names,g_v);gtrnorm=param_groups(names,g_tr);gphnorm=param_groups(names,g_ph)
    latent_v=torch.autograd.grad(vlb,predsel,retain_graph=True,allow_unused=True)[0];latent_tr=torch.autograd.grad(tr,predsel,retain_graph=True,allow_unused=True)[0];latent_ph=torch.autograd.grad(ph,predsel,retain_graph=False,allow_unused=True)[0]
    row={'arm_checkpoint':args.arm,'checkpoint_total_it':int(ck['total_it']),'motion_id':mid,'category':it['category'],'context':ctx,'timestep':ti,'masked_tokens':int(mask.sum()),'valid_tokens':n,'mask_ratio':float(mask.sum()/valid.sum()),'contact_episodes':sum(len(sup[k]) for k in ['episodes_left','episodes_right']),'mc_weight':w,'vlb_nats':float(vlb.detach()),'trajectory_nll_normalized':float(tr.detach()),'physics_nll':float(ph.detach()),'gradient_norms':{'vlb_parameter':gvnorm,'trajectory_parameter_raw':gtrnorm,'physics_parameter_raw':gphnorm,'trajectory_to_vlb_ratio':gtrnorm['all']/max(gvnorm['all'],1e-30),'physics_to_vlb_ratio':gphnorm['all']/max(gvnorm['all'],1e-30)},'gradient_cosines':{'trajectory_vs_vlb':dotcos(g_v,g_tr),'physics_vs_vlb':dotcos(g_v,g_ph),'trajectory_vs_physics':dotcos(g_tr,g_ph)},'parameter_group_alignment':{'trajectory_vs_vlb':group_alignment(names,g_tr,g_v),'physics_vs_vlb':group_alignment(names,g_ph,g_v),'trajectory_vs_physics':group_alignment(names,g_tr,g_ph)},'latent_gradient_norms':{'vlb':float(latent_v.norm()),'trajectory_raw':float(latent_tr.norm()),'physics_raw':float(latent_ph.norm())},'t0_objective_grad_norms':({'A':param_groups(names,g_a),'B':param_groups(names,g_b),'C':param_groups(names,g_c),'D':param_groups(names,g_d),'E':param_groups(names,g_e)} if ti==0 else None),'t0_objective_cosines':({'B_vs_A':dotcos(g_a,g_b),'C_vs_A':dotcos(g_a,g_c),'D_vs_A':dotcos(g_a,g_d),'D_vs_B':dotcos(g_b,g_d),'D_vs_C':dotcos(g_c,g_d),'E_vs_A':dotcos(g_a,g_e)} if ti==0 else None),'metrics':{'position_rmse_m':float((targetj-joints).square().mean().sqrt().detach()),'root_relative_rmse_m':float(((targetj-joints)[:,1:]-(targetj-joints)[:,:1]).square().mean().sqrt().detach()),'acceleration_rmse_m_frame2':float((((targetj-joints)[2:]-2*(targetj-joints)[1:-1]+(targetj-joints)[:-2]).square().mean().sqrt()).detach())}}
    rows.append(row);del g_v,g_tr,g_ph,g_l0,g_a,g_b,g_c,g_d,g_e,latent_v,latent_tr,latent_ph,terms,feat,joints,coherent,pred,predsel,xt
    torch.cuda.empty_cache()
   print(f'{args.arm} {mid} {ctx} done rows={len(rows)} elapsed={time.time()-t0:.1f}s',flush=True)
 out={'checkpoint_label':args.arm,'checkpoint_path':str(CKPTS[args.arm]),'checkpoint_total_it':int(ck['total_it']),'checkpoint_embedded_config':ck['config'],'device':torch.cuda.get_device_name(device),'motion_ids':MOTION_IDS,'contexts':['partial','all_mask'],'timesteps':TGRID,'pooled_calibrated_precision':{'alpha':ALPHA,'beta':BETA},'physics_variance':SIGMA_VEL_SQ,'mc_design':{'batch_size':64,'endpoint_count':8,'endpoint_inverse_probability':8,'intermediate_inverse_probability':56},'parameter_updates':False,'rows':rows}
 (OUT/f'actual_gradients_{args.arm}.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'arm':args.arm,'rows':len(rows),'elapsed_s':time.time()-t0},indent=2),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['B','C'],required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();main()
