#!/usr/bin/env python3
"""One-step reversible parameter-vs-latent corrections from actual t=0 outputs."""
import importlib.util,json,sys,time,math
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3];EXP=ROOT/'experiments'/'from_scratch';OUT=EXP/'diagnostics'/'probabilistic_trajectory_likelihood'
CK=Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar');AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar');REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz');DATA=Path('/disk4/jaehoon/HumanML3D')
IDS=['001637','M009433','M005441','M014280','M012187'];ALPHA=129.76040575127476;BETA=92720.4348400563;SIGMA=8.793241e-7;NORM=10240.;W=8.;PARAM_DELTA_REL=1e-7

def loadmod(name,path):s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def main():
 device=torch.device('cuda:0');torch.cuda.set_device(device);torch.set_num_threads(4);sys.path.insert(0,str(ROOT));sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
 from models.MARDM import MARDM_models
 from models.AE import AE_models
 from models.endpoint_reconstruction import recover_from_ric_torch,infer_coherent_b6_supervision,compute_ddpm_vlb_terms,LEFT_ANKLE,LEFT_TOE,RIGHT_ANKLE,RIGHT_TOE,support_point_positions_torch,velocity_residual,gaussian_episode_nll
 from models.probabilistic_trajectory import trajectory_nll
 from original_raw_B6_source.inference import load_model as load_b6_model
 base=loadmod('stage5_base_corr',EXP/'scripts/run_stage5_denoiser_validation.py');ui=base.load_ui();motion,lengths,norm,items,cal_idx,eval_idx,tm,ts=base.prepare(device);idx={r['id']:i for i,r in enumerate(items)}
 ck=torch.load(CK,map_location='cpu',weights_only=False);model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(device);model.load_state_dict(ck['ema_mardm'],strict=False);model.eval()
 ae=AE_models['AE_Model'](input_width=67).to(device);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval();ae.requires_grad_(False);b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval();b6.requires_grad_(False);cfg=ui.Config(name='stage5_correction',arm='unrestricted')
 cache={}; sup={};
 for mid in IDS:
  i=idx[mid];L=int(lengths[i]);z=ae.encode(torch.as_tensor(norm[i][None],device=device)).permute(0,2,1).contiguous();cond=model.encode_text([items[i]['caption']]);targetj=recover_from_ric_torch(torch.as_tensor(motion[i][None],device=device))[0,:L]
  sup[mid]=infer_coherent_b6_supervision(b6,ui,targetj.detach().cpu().numpy(),cfg,seed=77000+i)
  for ctx in ['partial','all_mask']:
   gen=torch.Generator(device=device).manual_seed(99107+i);inp,mask=base.context_input(model,z,torch.arange(z.shape[1],device=device)[None,:]<(L//4),gen,ctx); ng=torch.Generator(device=device).manual_seed(1091107+i);noise=torch.randn(z.shape,generator=ng,device=device);diff=model.DiffMLPs.train_diffusion;t=torch.zeros(z.shape[1],device=device,dtype=torch.long);xt=diff.q_sample(z[0],t,noise=noise[0]);cache[(mid,ctx)]={'i':i,'L':L,'z':z,'cond':cond,'inp':inp,'mask':mask,'noise':noise,'xt':xt,'t':t,'targetj':targetj,'sup':sup[mid]}
 params=[p for p in model.parameters() if p.requires_grad];base_params=[p.detach().clone() for p in params];theta_norm=torch.sqrt(sum(p.detach().double().square().sum() for p in params)).item();rows=[];t0=time.time()
 def physical(j,s):
  out=j.new_zeros(());geom=s['geom'].to(device=device,dtype=j.dtype)
  for side,ai,ti,key in [(0,LEFT_ANKLE,LEFT_TOE,'episodes_left'),(1,RIGHT_ANKLE,RIGHT_TOE,'episodes_right')]:
   pts=support_point_positions_torch(j[None,:,ai],j[None,:,ti],geom[side:side+1]).squeeze(0)
   for lm,a,e in s[key]:
    if e-a>1:out=out+gaussian_episode_nll(velocity_residual(pts[a:e,lm][:,[0,2]]),e-a,SIGMA)
  return out
 def forward(item):
  with torch.no_grad():
   zcond=model.forward(item['inp'],item['cond'],~(torch.arange(item['z'].shape[1],device=device)[None,:]<(item['L']//4)),force_mask=False)
   pred=model.DiffMLPs.net(item['xt'],item['t'],c=zcond[0])[None];coh=torch.where(item['mask'][...,None],pred,item['z']);valid=torch.arange(item['z'].shape[1],device=device)[None,:]<(item['L']//4);coh=torch.where(valid[...,None],coh,torch.zeros_like(coh));feat=ae.decode(coh.permute(0,2,1))*ts+tm;j=recover_from_ric_torch(feat)[0,:item['L']]
  return pred,j,coh
 def metrics(j,item):
  import torch.nn.functional as F
  err=item['targetj']-j;tr=trajectory_nll(err,item['L'],ALPHA,BETA)['nll'];ph=physical(j,item['sup']);acc=err[2:]-2*err[1:-1]+err[:-2]
  ref=item['targetj'];vel_err=(j[1:]-j[:-1])-(ref[1:]-ref[:-1])
  def hp(x):return x-F.avg_pool1d(x.transpose(0,1),5,1,2,count_include_pad=False).transpose(0,1)
  hf_pred=hp(j);hf_ref=hp(ref);hf_err=hf_ref-hf_pred
  speeds=[];ref_speeds=[];cancel_cos=[];cancel_ratio=[];transition_acc=[];geom=item['sup']['geom'].to(device=device,dtype=j.dtype)
  for side,(ai,ti,key) in enumerate([(LEFT_ANKLE,LEFT_TOE,'episodes_left'),(RIGHT_ANKLE,RIGHT_TOE,'episodes_right')]):
   for lm,a,e in item['sup'][key]:
    if e-a<2:continue
    p=support_point_positions_torch(j[None,:,ai],j[None,:,ti],geom[side:side+1]).squeeze(0)[a:e,lm][:,[0,2]]
    pr=support_point_positions_torch(ref[None,:,ai],ref[None,:,ti],geom[side:side+1]).squeeze(0)[a:e,lm][:,[0,2]]
    dp=p[1:]-p[:-1];dr=j[a:e,0][:,[0,2]][1:]-j[a:e,0][:,[0,2]][:-1];du=dp-dr
    speeds.extend((torch.linalg.norm(dp,dim=-1)*2000).detach().cpu().tolist());ref_speeds.extend((torch.linalg.norm(pr[1:]-pr[:-1],dim=-1)*2000).detach().cpu().tolist())
    den=torch.linalg.norm(dr,dim=-1)*torch.linalg.norm(du,dim=-1);ok=den>1e-8
    cancel_cos.extend((-(dr[ok]*du[ok]).sum(-1)/den[ok]).detach().cpu().tolist())
    cancel_ratio.extend((torch.linalg.norm(dr[ok]+du[ok],dim=-1)/(torch.linalg.norm(dr[ok],dim=-1)+torch.linalg.norm(du[ok],dim=-1)+1e-9)).detach().cpu().tolist())
    for trf in [a,e-1]:
     if 1<=trf<item['L']-1:transition_acc.append(acc[trf-1].detach())
  def dist(v):
   if not v:return {'median':None,'rms':None,'p90':None,'p95':None,'p99':None}
   a=np.asarray(v,float);return {'median':float(np.median(a)),'rms':float(np.sqrt(np.mean(a*a))),'p90':float(np.percentile(a,90)),'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99))}
  ta=torch.stack(transition_acc) if transition_acc else None
  return {'position_rmse_m':float(err.square().mean().sqrt().detach()),'root_relative_rmse_m':float((err[:,1:]-err[:,:1]).square().mean().sqrt().detach()),'velocity_rmse_m_frame':float(vel_err.square().mean().sqrt().detach()),'acceleration_rmse_m_frame2':float(acc.square().mean().sqrt().detach()),'high_frequency_reconstruction_rmse_m':float(hf_err.square().mean().sqrt().detach()),'retained_high_frequency_energy_ratio':float(hf_pred.square().mean().sqrt().detach()/(hf_ref.square().mean().sqrt().detach()+1e-9)),'contact_transition_acceleration_rmse_m_frame2':float(ta.square().mean().sqrt()) if ta is not None else None,'fixed_reference_sticking_speed_cm_s':dist(speeds),'recorded_reference_sticking_speed_cm_s':dist(ref_speeds),'root_support_velocity_cancellation_cosine_mean':float(np.mean(cancel_cos)) if cancel_cos else None,'root_support_cancellation_residual_ratio_mean':float(np.mean(cancel_ratio)) if cancel_ratio else None,'trajectory_nll':float(tr.detach()),'physics_nll':float(ph.detach()),'fixed_contact_transitions':len(speeds)}
 def metric_delta(a,b):
  out={k:(a[k]-b[k] if isinstance(a[k],(int,float)) and isinstance(b[k],(int,float)) else None) for k in a}
  for field in ['fixed_reference_sticking_speed_cm_s','recorded_reference_sticking_speed_cm_s']:
   out[field]={q:(a[field][q]-b[field][q] if a[field][q] is not None and b[field][q] is not None else None) for q in a[field]}
  return out
 base_predictions={(mid,ctx):forward(cache[(mid,ctx)])[0].detach() for mid in IDS for ctx in ['partial','all_mask']}
 baseline_metrics={(mid,ctx):metrics(forward(cache[(mid,ctx)])[1],cache[(mid,ctx)]) for mid in IDS for ctx in ['partial','all_mask']}
 for source in IDS:
  item=cache[(source,'partial')];i=item['i'];L=item['L'];valid=(torch.arange(item['z'].shape[1],device=device)<(L//4));
  valid_mask=torch.arange(item['z'].shape[1],device=device)[None,:]<(L//4)
  zcond=model.forward(item['inp'],item['cond'],~valid_mask,force_mask=False)
  predsel=model.DiffMLPs.net(item['xt'],item['t'],c=zcond[0]);pred=predsel[None]
  coh=torch.where(item['mask'][...,None],pred,item['z']);coh=torch.where(valid_mask[...,None],coh,torch.zeros_like(coh))
  feat=ae.decode(coh.permute(0,2,1))*ts+tm;j=recover_from_ric_torch(feat)[0,:L]
  terms=compute_ddpm_vlb_terms(model.DiffMLPs.train_diffusion,item['z'][0],item['xt'],predsel,item['t']);vlb=((terms['L_T']+W*terms['step_nll'])*item['mask'][0].float()).sum();tr=trajectory_nll(item['targetj']-j,L,ALPHA,BETA)['nll'];ph=physical(j,item['sup'])
  losses={'A':vlb,'B':vlb+W*ph,'C':vlb+W*tr,'D':vlb+W*(tr+ph)};grads={};gz={}
  for arm,loss in losses.items():
   grads[arm]=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
   gz[arm]=torch.autograd.grad(loss,predsel,retain_graph=True,allow_unused=True)[0][None]
  bm_source=metrics(j,item);rows.append({'source_motion':source,'condition':'origin','arm':'BASE','metrics':bm_source})
  for arm in ['A','B','C','D']:
   g=grads[arm];gn=torch.sqrt(sum(x.detach().double().square().sum() for x in g if x is not None)).item();step=PARAM_DELTA_REL*theta_norm/max(gn,1e-30)
   with torch.no_grad():
    for p,p0,gg in zip(params,base_params,g):
     if gg is not None:p.copy_(p0-step*gg)
   # Evaluate parameter-update effect on the source, all-mask source, and other fixed panel motions.
   source_param_pred=None
   for mid in IDS:
    for ctx in (['partial','all_mask'] if mid==source else ['all_mask']):
     it2=cache[(mid,ctx)];pp,jj,_=forward(it2)
     if mid==source and ctx=='partial':source_param_pred=pp.detach()
     met=metrics(jj,it2); base_met=baseline_metrics[(mid,ctx)]
     rows.append({'source_motion':source,'arm':arm,'condition':'parameter_direction_step','evaluated_motion':mid,'context':ctx,'parameter_delta_l2':PARAM_DELTA_REL*theta_norm,'relative_parameter_delta':PARAM_DELTA_REL,'prediction_delta_l2':float((pp.detach()-base_predictions[(mid,ctx)]).norm()),'metrics':met,'paired_delta_vs_base':metric_delta(met,base_met)})
   with torch.no_grad():
    for p,p0 in zip(params,base_params):p.copy_(p0)
   # Direct latent correction with L2 displacement matched to the model's source prediction change.
   pred_change=float((source_param_pred-pred.detach()).norm())
   gzv=gz[arm].detach(); gz_norm=float(gzv.norm()); dlatent=pred.detach()-gzv*(pred_change/max(gz_norm,1e-30));coh2=torch.where(item['mask'][...,None],dlatent,item['z']);coh2=torch.where((torch.arange(item['z'].shape[1],device=device)[None,:]<(L//4))[...,None],coh2,torch.zeros_like(coh2));f2=ae.decode(coh2.permute(0,2,1))*ts+tm;j2=recover_from_ric_torch(f2)[0,:L]
   rows.append({'source_motion':source,'arm':arm,'condition':'direct_latent_direction_step','evaluated_motion':source,'context':'partial','matched_prediction_delta_l2':pred_change,'metrics':metrics(j2,item)})
   del g
  with torch.no_grad():
   for p,p0 in zip(params,base_params):p.copy_(p0)
  del pred,j,coh,terms,vlb,tr,ph,grads,gz
  torch.cuda.empty_cache();print(f'{source} done rows={len(rows)} elapsed={time.time()-t0:.1f}s',flush=True)
 out={'checkpoint':str(CK),'checkpoint_total_it':int(ck['total_it']),'device':torch.cuda.get_device_name(device),'source_motions':IDS,'fixed_contact_supervision':'clean-reference coherent B6 FFBS geometry and episode membership; frozen for all corrections','parameter_step_rule':f'one reversible normalized-gradient direction step, equal L2 parameter displacement {PARAM_DELTA_REL}*||theta|| across A-D; no optimizer state or checkpoint writes','latent_step_rule':'direct predicted-latent gradient direction with L2 latent prediction change matched to the corresponding parameter update on the source motion','pooled_precision':{'alpha':ALPHA,'beta':BETA},'sigma_vel_sq':SIGMA,'parameter_updates_to_checkpoints':False,'rows':rows}
 (OUT/'local_corrections.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'rows':len(rows),'elapsed_s':time.time()-t0},indent=2),flush=True)
if __name__=='__main__':main()
