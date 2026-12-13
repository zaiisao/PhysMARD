#!/usr/bin/env python3
"""Matched-noise G2 single-transition Jacobian-aware CFG experiment.

Runs only on a CUDA device selected by CUDA_VISIBLE_DEVICES. Frozen denoiser,
AE, and B6 weights are never updated. Results are written outside the Git tree.
"""
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
BUNDLE=Path(os.environ.get('PHYSMARD_OFFLINE_BUNDLE','/home/sogang/jaehoon/MARDM/offline_bundle'))
OUT=Path(os.environ.get('PHYSMARD_CFG_JACOBIAN_OUT','/disk4/jaehoon/MARDM/analysis/cfg_jacobian_guidance'))
PANEL=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json')
CHECKPOINTS={
 'B_VLB':Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar'),
 'C_VLB_physics':Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'),
}
SEEDS=(712046,712047); REVERSE=(8,24,41); SCALE=2.75; REL_STRENGTH=1.0; KRYLOV_DIM=7
METHODS=('no_additional','native_reduced_gn_norm','first_order_equal','gn_equal','gn_unnormalized')
TRACE_REVERSE=tuple(REVERSE)+(49,)

def sha_file(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def seed_all(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def rows64(): return sorted(json.loads(PANEL.read_text()),key=lambda r:int(r['panel_index']))
def support(j,g,support_point_positions):
 B,T=j.shape[:2]
 ankle=j[:,:,[7,8]].transpose(1,2).reshape(B*2,T,3)
 toe=j[:,:,[10,11]].transpose(1,2).reshape(B*2,T,3)
 p=support_point_positions(ankle,toe,g.reshape(B*2,6)).reshape(B,2,T,3,3)[:,:,:,1:,:]
 u=p.diff(dim=2)[...,[0,2]]
 root=j[:,:,0][:,:,[0,2]].diff(dim=1)[:,None,:,None,:].expand_as(u)
 return u,root,u-root

def contact_weights(joints, length, fc, infer, support_point_positions, chain_marginals):
 device=joints.device; j=joints[:length]
 f=infer.ankle_toe_from_joints(j,device); ankle,toe,lens=f['ankle'],f['toe'],f['lengths']
 with torch.no_grad():
  geom,_=fc.geometry_posterior.sample_and_kl(fc.encode(ankle,toe,lens),fc.geometry_mean,fc.geometry_cov,
                                             torch.zeros(1,2,6,device=device))
  geom=geom[0]; points=support_point_positions(ankle,toe,geom); levels=infer._support_candidates(points)
  foot_weights=[]; foot_logs=[]
  def pair_marginals(init,fr,edge,ln):
   fw,_=chain_marginals(init,fr,edge,ln); beta=torch.zeros_like(fw[:,0]);rev=[]
   for t in range(fr.shape[1]-2,-1,-1):
    v=fw[:,t,:,None]+edge[:,t]+fr[:,t+1,None,:]+beta[:,None,:]
    rev.append(torch.softmax(v.flatten(1),dim=-1).reshape_as(v))
    beta=torch.logsumexp(edge[:,t]+fr[:,t+1,None,:]+beta[:,None,:],dim=2)
   return torch.stack(rev[::-1],1),torch.logsumexp(fw[:,-1],dim=-1).sum()
  for hyp in infer._support_hypotheses(levels):
   init,fr,edge=infer._augmented_support_potentials(fc,ankle,toe,lens,geom,levels,hyp)
   xi,z=pair_marginals(init,fr,edge,lens);k=len(hyp)
   xi=xi.reshape(2,length-1,7,k,7,k).diagonal(dim1=3,dim2=5).sum(-1)
   foot_weights.append(torch.stack((xi[:,:,1,1]+xi[:,:,1,3]+xi[:,:,3,1]+xi[:,:,3,3],xi[:,:,5,5]),-1))
   foot_logs.append(z+infer._support_log_prior(hyp))
  w=sum(v*q for v,q in zip(foot_weights,torch.softmax(torch.stack(foot_logs),0))).float()
 return geom,w

class DirectionIntervention:
 def __init__(self, mode, target_reverse, rows, lengths, ae, fc, mean, std, device, prep=False):
  self.mode=mode;self.target_reverse=target_reverse;self.rows=rows;self.lengths=lengths
  self.ae=ae;self.fc=fc;self.mean=mean;self.std=std;self.device=device;self.prep=prep
  self.cache={};self.local=[];self.events=[];self._helpers=None;self.recover=None;self.current_prediction=None;self.active_positions=None;self.base_traj={};self.propagation=[];self.initial_mean_delta={};self.reference_events={}
 def bind_helpers(self,infer,sp,chain,recover):self._helpers=(infer,sp,chain);self.recover=recover
 def _prepare_one(self,i,cond,uncond,xt,ctx,pos):
  infer,sp,chain=self._helpers; L=int(self.lengths[i]); nt=min(ctx.shape[0],L//4)
  ids=torch.where(pos[:,0]==i)[0]; token_pos=pos[ids,1]
  c=cond[ids].detach();u=uncond[ids].detach();d=(SCALE-1)*(c-u)
  full=ctx[i].detach().clone();full[token_pos]=c
  with torch.no_grad():
   feat=self.ae.decode(full[None].transpose(1,2))
   physical=feat*self.std+self.mean
   joints=self.recover(physical)[:,:L]
   geom,w=contact_weights(joints[0],L,self.fc,infer,sp,chain)
   g=geom[None].expand(1,2,6)
  def F(q):
   f=full.clone();f[token_pos]=q
   dec=self.ae.decode(f[None].transpose(1,2))*self.std+self.mean
   jw=self.recover(dec)[:,:L]
   disp=support(jw,g,sp)[0][0]
   return (disp*w[:,:L-1,:,None].sqrt()).reshape(-1)
  z=c.detach().requires_grad_(True);f=F(z);mask=torch.ones_like(z)
  grad=torch.autograd.grad(f.square().sum(),z,retain_graph=True)[0]
  def jvp(q):return torch.func.jvp(F,(z,),(q,))[1].detach()
  def vjp(y):return torch.autograd.grad(f,z,y,retain_graph=True)[0].detach()
  nd=d/d.norm().clamp_min(1e-20);basis=[];ys=[];q=nd
  for _ in range(KRYLOV_DIM):
   y=jvp(q);v=vjp(y);basis.append(q);ys.append(y)
   for _ in range(2):
    for bq in basis:v=v-(v*bq).sum()*bq
   q=v/v.norm().clamp_min(1e-20)
  B=torch.stack(basis,dim=0);Y=torch.stack([x.reshape(-1) for x in ys],dim=0);H=Y@Y.T
  ray=H[0,0].clamp_min(1e-20);Hn=H/ray
  rhs=torch.zeros(KRYLOV_DIM,device=self.device);rhs[0]=1
  coeff=torch.linalg.solve(torch.eye(KRYLOV_DIM,device=self.device)+REL_STRENGTH*Hn,rhs)
  raw=(coeff[:,None,None]*B).sum(0)*d.norm()
  equal=raw*(d.norm()/raw.norm().clamp_min(1e-20))
  ug=grad/grad.norm().clamp_min(1e-20);proj=d-torch.clamp((d*ug).sum(),min=0)*ug
  first=proj*(d.norm()/proj.norm().clamp_min(1e-20))
  self.cache[(i,self.target_reverse)]={'d':d.detach(),'raw':raw.detach(),'equal':equal.detach(),'first':first.detach(),
    'native_reduced':(d*(raw.norm()/d.norm().clamp_min(1e-20))).detach(),'xt':xt[ids].detach().clone(),
    'cond':c.detach(),'uncond':u.detach(),'positions':token_pos.detach(), 'contact_mass':float(w.sum()),
    'selected_tokens':int(len(ids)),'jvp_rayleigh':float(ray),
    'contact_geometry':geom.detach().cpu().half().numpy(),'contact_weights':w.detach().cpu().half().numpy(),
    'masked_context':full.detach().cpu().half().numpy()}
  self.local.append({'motion_index':i,'motion_id':str(self.rows[i]['motion_id']),'reverse_index':self.target_reverse,
   'contact_mass':float(w.sum()),'selected_tokens':int(len(ids)),'native_norm':float(d.norm()),
   'gn_norm':float(raw.norm()),'gn_equal_norm':float(equal.norm()),'first_equal_norm':float(first.norm()),
   'gn_native_cos':float((raw.flatten()@d.flatten())/(raw.norm()*d.norm()).clamp_min(1e-20)),
   'relative_strength':REL_STRENGTH,'rayleigh':float(ray)})
 def _joint_batch(self, prediction, positions):
  b=len(self.rows); l=int(self.lengths.max()//4)
  full=torch.zeros((b,l,512),device=self.device,dtype=torch.float32)
  full[positions[:,0],positions[:,1]]=prediction.float()
  with torch.no_grad():
   feat=self.ae.decode(full.transpose(1,2))*self.std+self.mean
   joints=self.recover(feat)
  return joints
 def _fixed_contact_metrics(self, joints, target_reverse):
  out=[];sp=self._helpers[1]
  for i,row in enumerate(self.rows):
   cache=self.cache[(i,target_reverse)];L=int(self.lengths[i]);n=min(L,joints.shape[1])
   geom=torch.as_tensor(cache['contact_geometry'],device=self.device,dtype=joints.dtype).unsqueeze(0)
   w=torch.as_tensor(cache['contact_weights'],device=self.device,dtype=joints.dtype)
   u,root,rel=support(joints[i:i+1,:n],geom,sp)
   w=w[:,:n-1]
   den=(2*w.sum()).clamp_min(1e-20)
   def rms(v):return float(((v.square()*w[None,...,None]).sum()/den).sqrt()*1000)
   dot=(root*rel*w[None,...,None]).sum()
   cos=float(dot/((root.square()*w[None,...,None]).sum()*(rel.square()*w[None,...,None]).sum()).clamp_min(1e-30).sqrt())
   out.append({'motion_id':str(row['motion_id']),'sticking_speed_mm':rms(u),
               'root_speed_mm':rms(root),'relative_support_speed_mm':rms(rel),
               'root_relative_speed_cosine':cos})
  return out
 def _paired_trace(self, reverse_index, x_t, mean, sample, pred_xstart, positions):
  ref=self.reference_events.get(reverse_index)
  if ref is None:raise KeyError(f'missing paired reference transition {reverse_index}')
  ids=torch.as_tensor(positions,device=self.device,dtype=torch.long)
  rx=torch.as_tensor(ref['x_t'],device=self.device,dtype=x_t.dtype)
  rm=torch.as_tensor(ref['mean'],device=self.device,dtype=mean.dtype)
  rs=torch.as_tensor(ref['sample'],device=self.device,dtype=sample.dtype)
  rp=torch.as_tensor(ref['pred_xstart'],device=self.device,dtype=pred_xstart.dtype)
  rpos=torch.as_tensor(ref['selected_positions'],device=self.device,dtype=torch.long)
  if not torch.equal(ids,rpos):raise AssertionError('selected-token positions changed across paired branch')
  if reverse_index==self.target_reverse:self.initial_mean_delta[reverse_index]=(mean-rm).detach()
  initial=self.initial_mean_delta.get(self.target_reverse)
  rows=[]
  for i,row in enumerate(self.rows):
   sel=ids[:,0]==i
   def rmsdiff(a,bv):return float((a[sel]-bv[sel]).float().square().mean().sqrt())
   ds=(sample-rs)[sel].float();rec={'motion_id':str(row['motion_id']),'x_t_rms':rmsdiff(x_t,rx),
      'posterior_mean_rms':rmsdiff(mean,rm),'sample_rms':rmsdiff(sample,rs),
      'pred_xstart_rms':rmsdiff(pred_xstart,rp)}
   if initial is not None:
    dm=initial[sel].float();nm=dm.norm();ns=ds.norm()
    rec['sample_over_initial_mean_norm']=float(ns/nm.clamp_min(1e-20))
    rec['sample_initial_mean_cosine']=float((dm*ds).sum()/(nm*ns).clamp_min(1e-20))
   rows.append(rec)
  result={'reverse_index':int(reverse_index),'target_reverse_index':int(self.target_reverse),'latent_differences':rows}
  if reverse_index>=self.target_reverse and reverse_index in TRACE_REVERSE:
   cur_j=self._joint_batch(pred_xstart.float(),ids);ref_j=self._joint_batch(rp.float(),rpos)
   for i,row in enumerate(rows):
    L=int(self.lengths[i]);nframe=min(L,cur_j.shape[1])
    row['decoded_joint_rms_mm']=float((cur_j[i,:nframe]-ref_j[i,:nframe]).square().mean().sqrt()*1000)
   cur_metrics=self._fixed_contact_metrics(cur_j,self.target_reverse)
   ref_metrics=self._fixed_contact_metrics(ref_j,self.target_reverse)
   for i,row in enumerate(rows):
    row['fixed_contact_metrics']=cur_metrics[i]
    row['fixed_contact_delta_vs_native']={k:cur_metrics[i][k]-ref_metrics[i][k]
       for k in ('sticking_speed_mm','root_speed_mm','relative_support_speed_mm','root_relative_speed_cosine')}
  return result
 def __call__(self, x_t, timestep, conditional_z0, unconditional_z0, cfg_scale,
              mar_index, reverse_index, context_latents, selected_positions):
  native=unconditional_z0+cfg_scale*(conditional_z0-unconditional_z0)
  positions=selected_positions.detach().cpu().numpy();self.active_positions=positions
  if mar_index!=0 or reverse_index not in TRACE_REVERSE:return native
  if self.prep:
   if reverse_index in REVERSE:
    self.target_reverse=reverse_index
    for i in range(len(self.rows)):
     with torch.inference_mode(False), torch.enable_grad():
      self._prepare_one(i,conditional_z0.detach().clone(),unconditional_z0.detach().clone(),
                        x_t.detach().clone(),context_latents.detach().clone(),selected_positions.detach().clone())
   self.current_prediction={'reverse_index':int(reverse_index),'selected_positions':positions,
     'conditional_z0':conditional_z0.detach().cpu().half().numpy(),
     'unconditional_z0':unconditional_z0.detach().cpu().half().numpy(),
     'guided_z0':native.detach().cpu().half().numpy(),'intervention_applied':False}
   return native
  if reverse_index!=self.target_reverse:
   self.current_prediction={'reverse_index':int(reverse_index),'selected_positions':positions,
     'conditional_z0':conditional_z0.detach().cpu().half().numpy(),
     'unconditional_z0':unconditional_z0.detach().cpu().half().numpy(),
     'guided_z0':native.detach().cpu().half().numpy(),'intervention_applied':False}
   return native
  out=conditional_z0.clone()
  for i in range(len(self.rows)):
   ids=torch.where(selected_positions[:,0]==i)[0]; cache=self.cache[(i,self.target_reverse)]
   if not torch.equal(x_t[ids].detach(),cache['xt']):
    err=float((x_t[ids].detach()-cache['xt']).abs().max())
    raise AssertionError(f'paired x_t changed for motion {i}, max_abs={err}')
   if not torch.equal(conditional_z0[ids].detach(),cache['cond']) or not torch.equal(unconditional_z0[ids].detach(),cache['uncond']):
    raise AssertionError('conditional/unconditional prediction changed at intervention state')
   if self.mode=='no_additional':delta=torch.zeros_like(cache['d'])
   elif self.mode=='native_reduced_gn_norm':delta=cache['native_reduced']
   elif self.mode=='first_order_equal':delta=cache['first']
   elif self.mode=='gn_equal':delta=cache['equal']
   elif self.mode=='gn_unnormalized':delta=cache['raw']
   else:raise ValueError(self.mode)
   out[ids]=conditional_z0[ids]+delta
  self.current_prediction={'conditional_z0':conditional_z0.detach().cpu().half().numpy(),
    'unconditional_z0':unconditional_z0.detach().cpu().half().numpy(),
    'guided_z0':out.detach().cpu().half().numpy(),
    'x_t':x_t.detach().cpu().half().numpy(),
    'selected_positions':positions,'reverse_index':int(reverse_index),'intervention_applied':True}
  # Decode the immediate clean predictions under the exact frozen conditional
  # contact geometry and weights used to construct the local GN direction.
  pos_device=selected_positions.detach().to(self.device)
  cond_j=self._joint_batch(conditional_z0,pos_device)
  native_j=self._joint_batch(native,pos_device)
  modified_j=self._joint_batch(out,pos_device)
  self.current_prediction['immediate_fixed_contact_metrics']={
    'conditional':self._fixed_contact_metrics(cond_j,self.target_reverse),
    'native':self._fixed_contact_metrics(native_j,self.target_reverse),
    'modified':self._fixed_contact_metrics(modified_j,self.target_reverse)}
  return out
 def transition(self,**event):
  if int(event['mar_index'])!=0:return
  r=int(event['reverse_index']);n=len(self.active_positions)
  current={k:event[k][:n].detach().cpu().numpy().astype(np.float16) for k in ('x_t','mean','sample','pred_xstart')}
  if self.prep:
   self.base_traj[r]=current
   if r in REVERSE:
    self.events.append({'reverse_index':r,'x_t':event['x_t'][:n].detach().cpu().half().numpy(),
      'mean':event['mean'].detach().cpu().half().numpy(),'sample':event['sample'][:n].detach().cpu().half().numpy(),
      'pred_xstart':event['pred_xstart'].detach().cpu().half().numpy(),
      'posterior_mean_coef1':event.get('posterior_mean_coef1'),'posterior_mean_coef2':event.get('posterior_mean_coef2'),
      'selected_positions':self.active_positions.copy()})
   return
  result=self._paired_trace(r,torch.as_tensor(current['x_t'],device=self.device),
      torch.as_tensor(current['mean'],device=self.device),torch.as_tensor(current['sample'],device=self.device),
      torch.as_tensor(current['pred_xstart'],device=self.device),self.active_positions)
  self.propagation.append(result)
  if r==self.target_reverse:
   record={'reverse_index':r,'x_t':current['x_t'],'mean':event['mean'].detach().cpu().half().numpy(),
    'sample':current['sample'],'pred_xstart':event['pred_xstart'].detach().cpu().half().numpy(),
    'posterior_mean_coef1':event.get('posterior_mean_coef1'),'posterior_mean_coef2':event.get('posterior_mean_coef2'),
    'selected_positions':self.active_positions.copy()}
   if self.current_prediction is not None:record.update(self.current_prediction)
   self.events.append(record)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--models',default='B_VLB,C_VLB_physics');ap.add_argument('--seeds',default='712046,712047');ap.add_argument('--phase',choices=('prepare','intervene'),default='prepare');ap.add_argument('--method',choices=METHODS);ap.add_argument('--reverse',type=int,choices=REVERSE);ap.add_argument('--resume',action='store_true');ap.add_argument('--profile-memory',action='store_true');args=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; do not silently use CPU')
 torch.set_num_threads(4);device=torch.device(args.device);assert torch.cuda.get_device_name(device).startswith('NVIDIA RTX A6000')
 sys.path.insert(0,str(BUNDLE/'source'))
 from motion_representation import recover_from_ric_torch
 from models.foot_contact.source.model import FootContactModel,support_point_positions,chain_marginals
 import models.foot_contact.inference as infer
 sys.path.insert(0,str(ROOT))
 from experiments.from_scratch.scripts.run_cfg_scheduling_screen import load_model,NoiseBank
 from experiments.from_scratch.scripts.run_cfg_causal_interventions import capture_noise,new_noise_bank,seed_all as seed_run
 from models.AE import AE_models
 rows=rows64();lengths=np.asarray([int(r['frames']) for r in rows],np.int32);lens=torch.as_tensor(lengths//4,device=device)
 captions=[r['caption'] for r in rows]
 ae=AE_models['AE_Model'](input_width=67).eval().to(device)
 ae_path=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar');ae.load_state_dict(torch.load(ae_path,map_location='cpu',weights_only=False)['ae'])
 for p in ae.parameters():p.requires_grad_(False)
 ckpath=ROOT/'models/foot_contact/checkpoints/humanml3d_best.pt'
 if not ckpath.exists():ckpath= BUNDLE/'source/models/foot_contact/checkpoints/humanml3d_best.pt'
 ck=torch.load(ckpath,map_location=device,weights_only=True);fc=FootContactModel(ck['encoder_input_mean'],ck['encoder_input_sd'],hidden=64).to(device).eval();fc.load_state_dict(ck)
 for p in fc.parameters():p.requires_grad_(False)
 em=torch.as_tensor(np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'),device=device,dtype=torch.float32)
 es=torch.as_tensor(np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy'),device=device,dtype=torch.float32)
 # Exact existing Gaussian bank protocol from the causal reference.
 OUT.mkdir(parents=True,exist_ok=True); manifest_path=OUT/'g2_manifest.json'
 manifest=json.loads(manifest_path.read_text()) if args.resume and manifest_path.exists() else {'reference_commit':'44d8b065528637d4952ebc35a5e8f33723a31e71','panel_ids':[r['motion_id'] for r in rows],'panel_indices':[int(r['panel_index']) for r in rows],'seeds':[],'models':{},'cells':[],'device':torch.cuda.get_device_name(device),'ae_checkpoint_sha256':sha_file(ae_path),'b6_checkpoint_sha256':sha_file(ckpath),'normalization':'utils/eval_mean_std/t2m eval_mean/eval_std for local Jacobian/world-space objective; final physical exports use HumanML3D train Mean/Std'}
 for seed in map(int,args.seeds.split(',')):
  bank,noise_hash,refmeta,orderhash=capture_noise(rows,captions,lens,1,seed,device)
  for model_name in args.models.split(','):
   model,meta=load_model(model_name,device);model.eval();manifest['models'][model_name]=meta
   inputs=[]
   for mar_i in range(1):
    pass
   # model and seed baseline are saved once and supply all three intervention states.
   def run(label, callback, bank, seed):
    outer={'i':-1};orig_cfg=model.forward_with_CFG
    def wrapped_cfg(*a,**kw):outer['i']+=1;bank.begin_outer(outer['i']);return orig_cfg(*a,**kw)
    model.forward_with_CFG=wrapped_cfg
    seed_all(seed)
    with bank,torch.inference_mode():
     z=model.generate(captions,lens,timesteps=1,cond_scale=SCALE,temperature=1.,cfg_jacobian_callback=callback,
                      transition_callback=(callback.transition if callback is not None else None))
    model.forward_with_CFG=orig_cfg
    return z.detach().cpu().float().permute(0,2,1).numpy()
   cache_file=OUT/f'{model_name}_seed{seed}_directions.pt'
   if args.phase=='prepare':
    cb=DirectionIntervention('native',-1,rows,lengths,ae,fc,em,es,device,prep=True);cb.bind_helpers(infer,support_point_positions,chain_marginals,recover_from_ric_torch)
    t0=time.time();latent=run('native_prepare',cb,new_noise_bank('replay',bank,device),seed);elapsed=time.time()-t0
    with torch.no_grad(): decoded=ae.decode(torch.from_numpy(latent).to(device).transpose(1,2)).float().cpu().numpy()
    train_mean=np.load('/disk4/jaehoon/HumanML3D/Mean.npy');train_std=np.load('/disk4/jaehoon/HumanML3D/Std.npy')
    physical=decoded*train_std+train_mean
    np.savez_compressed(OUT/f'{model_name}_native_constant275_seed{seed}.npz',latents=latent.astype(np.float16),
      train_normalized_motions=decoded.astype(np.float32),physical_motions=physical.astype(np.float32),
      eval_normalized_motions=((physical-em.cpu().numpy())/es.cpu().numpy()).astype(np.float32),
      motion_ids=np.asarray([r['motion_id'] for r in rows]),panel_indices=np.asarray([r['panel_index'] for r in rows]),
      lengths=lengths,captions=np.asarray(captions))
    torch.save({'cache':cb.cache,'local':cb.local,'events':cb.events,'base_traj':cb.base_traj,'noise_hash':noise_hash,'token_order_sha256':orderhash,'model':meta},cache_file)
    cell={'model':model_name,'seed':seed,'label':'native_prepare','file':str(OUT/f'{model_name}_native_constant275_seed{seed}.npz'),'directions':str(cache_file),'seconds':elapsed,'noise_hash':noise_hash,'token_order_sha256':orderhash,'checkpoint':meta}
    manifest['cells']=[c for c in manifest['cells'] if c.get('key')!=f'{model_name}|native_prepare|seed{seed}'];cell['key']=f'{model_name}|native_prepare|seed{seed}';manifest['cells'].append(cell)
    (OUT/f'{model_name}_seed{seed}_local_gn_directions.json').write_text(json.dumps(cb.local,indent=2)+'\n')
    print('prepared',model_name,seed,'elapsed',round(elapsed,2),'cache',cache_file,flush=True)
   else:
    if not cache_file.exists():raise FileNotFoundError(f'run --phase prepare first: {cache_file}')
    cached=torch.load(cache_file,map_location=device,weights_only=False)
    if cached['noise_hash']!=noise_hash:raise AssertionError('Gaussian noise bank hash changed')
    selected_methods=[args.method] if args.method else list(METHODS)
    selected_reverses=[args.reverse] if args.reverse else list(REVERSE)
    for reverse in selected_reverses:
     for method in selected_methods:
      label=f'{method}_reverse_{reverse}';key=f'{model_name}|{label}|seed{seed}'
      if not args.profile_memory and any(c['key']==key and c.get('propagation_file') and Path(c['propagation_file']).exists() for c in manifest['cells']):continue
      cb=DirectionIntervention(method,reverse,rows,lengths,ae,fc,em,es,device,prep=False);cb.bind_helpers(infer,support_point_positions,chain_marginals,recover_from_ric_torch);cb.cache=cached['cache'];cb.base_traj=cached['base_traj']
      for rr,trace in cached['base_traj'].items():
       positions=[]
       for ii in range(len(rows)):
        for tt in cached['cache'][(ii,reverse)]['positions'].cpu().numpy().tolist():positions.append((ii,int(tt)))
       cb.reference_events[int(rr)]={**trace,'selected_positions':np.asarray(positions,dtype=np.int64)}
      memory_before=int(torch.cuda.memory_allocated(device))
      if args.profile_memory:torch.cuda.reset_peak_memory_stats(device)
      t0=time.time();latent=run(label,cb,new_noise_bank('replay',bank,device),seed);elapsed=time.time()-t0
      memory_peak=int(torch.cuda.max_memory_allocated(device)) if args.profile_memory else None
      path=OUT/f'{model_name}_{label}_seed{seed}.npz'
      with torch.no_grad(): decoded=ae.decode(torch.from_numpy(latent).to(device).transpose(1,2)).float().cpu().numpy()
      train_mean=np.load('/disk4/jaehoon/HumanML3D/Mean.npy');train_std=np.load('/disk4/jaehoon/HumanML3D/Std.npy')
      physical=decoded*train_std+train_mean
      event=next((e for e in cb.events if e['reverse_index']==reverse),None)
      if event is None:raise RuntimeError(f'missing immediate transition record {reverse}')
      selected_pos=event['selected_positions']; guided_sel=event['guided_z0']; cond_sel=event['conditional_z0']; uncond_sel=event['unconditional_z0']
      full_ctx=np.stack([cached['cache'][(i,reverse)]['masked_context'].astype(np.float32) for i in range(len(rows))])
      guided_ctx=full_ctx.copy()
      for k,(mi,ti) in enumerate(selected_pos):guided_ctx[int(mi),int(ti)]=guided_sel[k].astype(np.float32)
      with torch.no_grad():
       cond_feat=ae.decode(torch.from_numpy(full_ctx).to(device).transpose(1,2)).float().cpu().numpy()*es.cpu().numpy()+em.cpu().numpy()
       guided_feat=ae.decode(torch.from_numpy(guided_ctx).to(device).transpose(1,2)).float().cpu().numpy()*es.cpu().numpy()+em.cpu().numpy()
      valid_token_mask=np.arange(49)[None,:]<(lengths//4)[:,None]
      selected_token_mask=np.zeros((len(rows),49),bool);selected_token_mask[selected_pos[:,0],selected_pos[:,1]]=True
      native_dir=(SCALE-1)*(cond_sel.astype(np.float32)-uncond_sel.astype(np.float32))
      actual_dir=guided_sel.astype(np.float32)-cond_sel.astype(np.float32)
      np.savez_compressed(path,latents=latent.astype(np.float16),train_normalized_motions=decoded.astype(np.float32),
        physical_motions=physical.astype(np.float32),eval_normalized_motions=((physical-em.cpu().numpy())/es.cpu().numpy()).astype(np.float32),
        motion_ids=np.asarray([r['motion_id'] for r in rows]),panel_indices=np.asarray([r['panel_index'] for r in rows]),
        lengths=lengths,frame_mask=np.arange(196)[None,:]<lengths[:,None],valid_token_mask=valid_token_mask,
        selected_token_mask=selected_token_mask,captions=np.asarray(captions),seed=seed,reverse_index=reverse,
        posterior_mean_coef1=event['posterior_mean_coef1'],posterior_mean_coef2=event.get('posterior_mean_coef2'),transition_x_t=event['x_t'],
        transition_posterior_mean=event['mean'],transition_predicted_clean=event['pred_xstart'],
        conditional_z0=cond_sel,unconditional_z0=uncond_sel,guided_z0=guided_sel,
        native_direction=native_dir,actual_direction=actual_dir,selected_positions=selected_pos,
        transition_full_motion_context=full_ctx.astype(np.float16),decoded_conditional_clean=cond_feat.astype(np.float32),
        decoded_guided_clean=guided_feat.astype(np.float32),fixed_contact_geometry=np.stack([cached['cache'][(i,reverse)]['contact_geometry'] for i in range(len(rows))]),
        fixed_contact_sticking_weights=np.stack([np.pad(cached['cache'][(i,reverse)]['contact_weights'],((0,0),(0,195-cached['cache'][(i,reverse)]['contact_weights'].shape[1]),(0,0))) for i in range(len(rows))]))
      prop_path=OUT/f'{model_name}_{label}_seed{seed}_propagation.json';prop_path.write_text(json.dumps(cb.propagation,indent=2)+'\n')
      manifest['cells']=[old for old in manifest['cells'] if old.get('key')!=key]
      cell={'key':key,'model':model_name,'seed':seed,'label':label,'reverse_index':reverse,'method':method,'file':str(path),'propagation_file':str(prop_path),'seconds':elapsed,'noise_hash':noise_hash,'token_order_sha256':orderhash,'checkpoint':meta,'local_intervention':cached['local']}
      if args.profile_memory:cell.update({'allocated_before_bytes':memory_before,'peak_allocated_bytes':memory_peak,
        'additional_peak_allocated_bytes':max(0,memory_peak-memory_before)})
      manifest['cells'].append(cell);manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
      print('saved',key,'seconds',round(elapsed,2),flush=True)
   manifest['models'][model_name]=meta;manifest['seeds']=sorted(set(manifest['seeds'])|{seed});manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
   del model;torch.cuda.empty_cache()
 print('phase complete',args.phase,flush=True)
if __name__=='__main__':main()
