#!/usr/bin/env python3
"""Compare point x0 estimates with stochastic/DDIM reverse completions at fixed x_t."""
import importlib.util,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]; EXP=ROOT/'experiments'/'from_scratch'; OUT=EXP/'diagnostics'/'physical_gradient_coordination'
CKPT=Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'); AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'); REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz'); DATA=Path('/disk4/jaehoon/HumanML3D')
IDS=['001637','M009433']; TS=[24,40]; COMPLETIONS=8

def load_ui():
 p='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py';s=importlib.util.spec_from_file_location('ui_estimator_uncertainty',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m

def residual(feat,L,sup,geom,ae,tm,ts):
 from models.endpoint_reconstruction import recover_from_ric_torch,support_point_positions_torch,velocity_residual
 with torch.no_grad():
  f=ae.decode(feat.permute(0,2,1))*ts+tm; joints=recover_from_ric_torch(f)
  r=0.; ntrans=0; speeds=[]
  for side,ai,ti,ek in [(0,7,10,'episodes_left'),(1,8,11,'episodes_right')]:
   pts=support_point_positions_torch(joints[:,:,ai],joints[:,:,ti],geom[side:side+1]).squeeze(0)
   for lm,a,b in sup[ek]:
    if b-a<=1:continue
    ph=pts[a:b,lm][:,[0,2]]; dv=ph[1:]-ph[:-1]; r+=float(velocity_residual(ph)); ntrans+=len(dv); speeds.extend((dv.norm(dim=-1)*20).cpu().tolist())
  return {'velocity_residual_sum_m2':r,'velocity_residual_per_transition_m2':r/max(ntrans,1),'contact_speed_mps':float(np.mean(speeds)) if speeds else None,'n_transitions':ntrans,'decoded':f[:,:L].detach()}

def main():
 ap=__import__('argparse').ArgumentParser();ap.add_argument('--device',default='cuda:0');args=ap.parse_args();dev=torch.device(args.device);torch.cuda.set_device(dev);torch.set_num_threads(4);OUT.mkdir(parents=True,exist_ok=True)
 sys.path.insert(0,str(ROOT));sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
 from models.MARDM import MARDM_models
 from models.AE import AE_models
 from models.endpoint_reconstruction import infer_coherent_b6_supervision,recover_from_ric_torch
 from original_raw_B6_source.inference import load_model as load_b6_model
 panel=json.load(open(EXP/'diagnostics/representation_diagnostic/subset_64_manifest.json')); by={r['motion_id']:r for r in panel}; zz=np.load(REF,allow_pickle=False); refids=zz['motion_ids'].tolist(); idx=[refids.index(k) for k in IDS]
 evm=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy');evs=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy');tm=torch.as_tensor(np.load(DATA/'Mean.npy'),device=dev,dtype=torch.float32);ts=torch.as_tensor(np.load(DATA/'Std.npy'),device=dev,dtype=torch.float32)
 raw=zz['normalized_motions'][idx]*evs+evm;lens=zz['lengths'][idx].astype(int);x=torch.as_tensor((raw-tm.cpu().numpy())/ts.cpu().numpy(),device=dev,dtype=torch.float32)
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(dev); ck=torch.load(CKPT,map_location='cpu',weights_only=False);model.load_state_dict(ck['ema_mardm'],strict=False);model.eval();model.requires_grad_(False)
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval();ae.requires_grad_(False)
 b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval();b6.requires_grad_(False);ui=load_ui();cfg=ui.Config(name='estimator_uncertainty',arm='unrestricted')
 with torch.no_grad(): z=ae.encode(x).permute(0,2,1).contiguous(); cond=model.encode_text([by[k]['caption'] for k in IDS])
 result=[]; arrays={}; diff=model.DiffMLPs.train_diffusion
 for i,mid in enumerate(IDS):
  L=int(lens[i]);nt=L//4; z0=z[i:i+1,:nt]; validj=recover_from_ric_torch(torch.as_tensor(raw[i,:L],device=dev)[None])[0].cpu().numpy();sup=infer_coherent_b6_supervision(b6,ui,validj,cfg,seed=66400+i);geom=sup['geom'].to(dev).float()
  mask=model.mask_latent.repeat(1,nt,1); zc=model.forward(mask,cond[i:i+1],torch.zeros((1,nt),device=dev,dtype=torch.bool))
  c=zc[0]; N=nt
  for t in TS:
   gen=torch.Generator(device=dev).manual_seed(922001+100*i+t); eps=torch.randn(z0.shape,generator=gen,device=dev); tt=torch.full((N,),t,device=dev,dtype=torch.long); xt=diff.q_sample(z0[0],tt,noise=eps[0])
   with torch.no_grad(): point=model.DiffMLPs.net(xt,tt,c=c)
   pointres=residual(point[None],L,sup,geom,ae,tm,ts)
   samples=[]; sample_decoded=[]
   for k in range(COMPLETIONS):
    torch.manual_seed(721100+i*1000+t*10+k); xx=xt.clone()
    with torch.no_grad():
     for s in range(t,-1,-1):
      st=torch.full((N,),s,device=dev,dtype=torch.long); xx=diff.p_sample(model.DiffMLPs.net,xx,st,clip_denoised=False,model_kwargs={'c':c})['sample']
    samples.append(xx.cpu().numpy().astype(np.float32)); ss=torch.as_tensor(xx,device=dev)[None]; mm=residual(ss,L,sup,geom,ae,tm,ts);sample_decoded.append(mm['decoded'].cpu().numpy()[0])
   zs=np.stack(samples); zmean=torch.as_tensor(zs.mean(0),device=dev)[None]; mean_latent_res=residual(zmean,L,sup,geom,ae,tm,ts)
   mean_dec=np.mean(np.stack(sample_decoded),axis=0); # decode-mean feature is evaluated directly through the same contact geometry
   from models.endpoint_reconstruction import recover_from_ric_torch,support_point_positions_torch,velocity_residual
   jj=recover_from_ric_torch(torch.as_tensor(mean_dec,device=dev)[None]); rsum=0.; nn=0
   for side,ai,ti,ek in [(0,7,10,'episodes_left'),(1,8,11,'episodes_right')]:
    pts=support_point_positions_torch(jj[:,:,ai],jj[:,:,ti],geom[side:side+1]).squeeze(0)
    for lm,a,b in sup[ek]:
     if b-a>1:rsum+=float(velocity_residual(pts[a:b,lm][:,[0,2]]));nn+=b-a-1
   dd=xt.clone()
   with torch.no_grad():
    for s in range(t,-1,-1):
     st=torch.full((N,),s,device=dev,dtype=torch.long); dd=diff.ddim_sample(model.DiffMLPs.net,dd,st,clip_denoised=False,model_kwargs={'c':c},eta=0.)['sample']
   ddim=residual(dd[None],L,sup,geom,ae,tm,ts)
   vals=[residual(torch.as_tensor(a,device=dev)[None],L,sup,geom,ae,tm,ts) for a in zs]
   row={'motion_id':mid,'category':by[mid]['category'],'timestep':t,'noise_seed':922001+100*i+t,'n_stochastic_completions':COMPLETIONS,'same_noisy_state_all_completions':True,'point_x0':{k:v for k,v in pointres.items() if k!='decoded'},'stochastic_ddpm':{'mean_R':float(np.mean([v['velocity_residual_per_transition_m2'] for v in vals])),'sd_R':float(np.std([v['velocity_residual_per_transition_m2'] for v in vals],ddof=1)),'mean_contact_speed_mps':float(np.mean([v['contact_speed_mps'] for v in vals])),'sd_contact_speed_mps':float(np.std([v['contact_speed_mps'] for v in vals],ddof=1))},'R_mean_latent_completion':mean_latent_res['velocity_residual_per_transition_m2'],'R_mean_decoded_completion':rsum/max(nn,1),'ddim_eta0':{k:v for k,v in ddim.items() if k!='decoded'},'interpretation':'R(E[Z0|Zt]) is approximated by decoding the sample-mean latent; E[R(Z0)|Zt] is the sample mean of decoded-completion residuals. Finite 8-sample estimates, conditional on one q-noised recorded state and fixed reference B6 path.'}
   result.append(row); arrays[f'{mid}_t{t}_xt']=xt.detach().cpu().numpy().astype(np.float32); arrays[f'{mid}_t{t}_point_x0']=point.detach().cpu().numpy().astype(np.float32); arrays[f'{mid}_t{t}_ddpm_x0_samples']=zs.astype(np.float16); arrays[f'{mid}_t{t}_ddim_x0']=dd.detach().cpu().numpy().astype(np.float32)
   print(json.dumps({'motion':mid,'t':t,'point_R':pointres['velocity_residual_per_transition_m2'],'E_R':row['stochastic_ddpm']['mean_R'],'R_Ez':row['R_mean_latent_completion'],'ddim_R':ddim['velocity_residual_per_transition_m2']}),flush=True)
 np.savez_compressed(OUT/'denoising_completion_samples.npz',**arrays);(OUT/'estimator_uncertainty.json').write_text(json.dumps({'checkpoint_total_it':int(ck['total_it']),'gpu':torch.cuda.get_device_name(dev),'method':'Native DDPM posterior transitions and deterministic eta=0 DDIM from the same q-sampled reference z_t; fixed all-mask Transformer context throughout reverse completion.','records':result},indent=2,allow_nan=False)+'\n')
 fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True);labs=[f"{r['motion_id']} t{r['timestep']}" for r in result];ax.plot(labs,[r['point_x0']['velocity_residual_per_transition_m2'] for r in result],marker='o',label='R(point x0)');ax.plot(labs,[r['stochastic_ddpm']['mean_R'] for r in result],marker='o',label='E[R(completion)]');ax.plot(labs,[r['R_mean_latent_completion'] for r in result],marker='o',label='R(mean latent completion)');ax.plot(labs,[r['ddim_eta0']['velocity_residual_per_transition_m2'] for r in result],marker='o',label='R(DDIM completion)');ax.set_ylabel('sticking velocity residual / transition (m²)');ax.set_title('Conditional denoising estimator: nonlinear physical residual');ax.set_yscale('log');ax.tick_params(axis='x',rotation=20);ax.grid(alpha=.25);ax.legend();fig.savefig(OUT/'estimator_uncertainty.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
