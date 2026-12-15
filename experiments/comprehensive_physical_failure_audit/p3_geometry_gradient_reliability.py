#!/usr/bin/env python3
"""Bounded posterior-geometry draw reliability test for P3 measurement gradients.

This computes gradients only with respect to physical RIC motion features.
The P3 geometry posterior is sampled from the recorded/AE input, then held
fixed while differentiating. State uncertainty is either held at baseline
posterior marginals or marginalized exactly through the seven-state chain.
Neither score is a density over full human motion.
"""
import argparse,csv,hashlib,json,random,sys
from pathlib import Path
import numpy as np
import torch
import clip

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.manuscript_posterior import exact_edge_marginals,chain_log_partition_forward
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric

DATA=Path('/disk4/jaehoon/HumanML3D')
AE_CKPT=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
P3_CKPT=Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
P3_CONFIG=ROOT/'configs/physmard_p3_scheme2_adaptation.json'
SEED=20261215

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()

def cosine(a,b):
 den=float(a.norm()*b.norm())
 return float(torch.dot(a.flatten(),b.flatten())/max(den,1e-30))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--motions',type=int,default=32);ap.add_argument('--draws',type=int,default=8);ap.add_argument('--bootstrap',type=int,default=5000);ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/p3_geometry_gradient_reliability');a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
 torch.cuda.set_device(dev);torch.set_num_threads(2);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
 out=(ROOT/a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 mean_np=np.load(DATA/'Mean.npy').astype('float32');std_np=np.load(DATA/'Std.npy').astype('float32');mean=torch.tensor(mean_np,device=dev);std=torch.tensor(std_np,device=dev)
 ds=Text2MotionDataset(mean_np,std_np,str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
 panel=json.loads((ROOT/'experiments/comprehensive_physical_failure_audit/results/posterior_corruption/manifest.json').read_text())['panel'][:a.motions]
 by_key={k:i for i,k in enumerate(ds.name_list)}
 clip_model,_=clip.load('ViT-B/32',device='cpu',jit=False);clip_model.to(dev).eval().requires_grad_(False)
 ae_saved=torch.load(AE_CKPT,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(ae_saved['ae'],strict=True);ae.eval().requires_grad_(False)
 conditioner=P3PosteriorConditioner(P3_CKPT,P3_CONFIG,dev);p3=conditioner.posterior
 per_draw=[];per_motion=[]
 for pi,item in enumerate(panel):
  if item['dataset_key'] not in by_key:raise KeyError(f"validation key missing: {item['dataset_key']}")
  random.seed(SEED+pi);caption,motion_np,length=ds[by_key[item['dataset_key']]];n=int(length)//4*4
  if caption!=item['caption'] or n!=int(item['length']):raise RuntimeError(f"panel crop mismatch for {item['dataset_key']}")
  x=torch.tensor(motion_np[None],device=dev,dtype=torch.float32);x[:,n:]=0
  with torch.no_grad():
   text=clip_model.encode_text(clip.tokenize([caption],truncate=True).to(dev)).float()
   z=ae.encode(x);dec=ae.decode(z)
   if dec.shape[1]==67:dec=dec.transpose(1,2)
   elif dec.shape[-1]!=67:raise ValueError(f'bad AE output {tuple(dec.shape)}')
   dec=dec.float();dec[:,n:]=0
  route_grads={}
  for route,base in (('gt',x),('ae',dec)):
   phys0=(base*std[None,None]+mean[None,None])[0].detach()
   j0=recover_from_ric(phys0[None],22)
   if n<j0.shape[1]:j0[:,n:]=j0[:,n-1:n]
   ank0=torch.stack((j0[:,:,7],j0[:,:,8]),dim=1).reshape(2,196,3)
   toe0=torch.stack((j0[:,:,10],j0[:,:,11]),dim=1).reshape(2,196,3)
   lens=torch.full((2,),n,device=dev,dtype=torch.long);sides=torch.tensor([0,1],device=dev)
   with torch.no_grad():qmu,qchol=p3.geometry_encoder(ank0,toe0,lens,sides)
   flat_grads={name:[] for name in ('fixed_posterior_marginals','exact_state_marginal')}
   state_identity_errors=[]
   for draw in range(a.draws):
    gen=torch.Generator(device=dev).manual_seed(SEED+pi*1000+draw)
    eps=torch.randn(qmu.shape,device=dev,dtype=qmu.dtype,generator=gen)
    with torch.no_grad():
     geom=qmu+torch.matmul(qchol,eps.unsqueeze(-1)).squeeze(-1)
     frame0,edge0=p3.compatibility(ank0,toe0,geom,lens)
     init,edge_prior=p3.contact_prior(text.expand(2,-1),geom,sides,196)
     gamma,xi=exact_edge_marginals(init,frame0,edge_prior+edge0,lens)
    leaf=phys0.clone().detach().requires_grad_(True)
    jj=recover_from_ric(leaf[None],22)
    ank=torch.stack((jj[:,:,7],jj[:,:,8]),dim=1).reshape(2,196,3)
    toe=torch.stack((jj[:,:,10],jj[:,:,11]),dim=1).reshape(2,196,3)
    frame,edge=p3.compatibility(ank,toe,geom,lens)
    valid_f=(torch.arange(196,device=dev)[None,:]<n)
    valid_e=(torch.arange(195,device=dev)[None,:]+1<n)
    fixed_nll=-((gamma*frame*valid_f[...,None]).sum()+(xi*edge*valid_e[...,None,None]).sum())
    exact_nll=-chain_log_partition_forward(init,frame,edge_prior+edge,lens).sum()
    gfixed=torch.autograd.grad(fixed_nll,leaf,retain_graph=True)[0][:n].detach()
    gexact=torch.autograd.grad(exact_nll,leaf)[0][:n].detach()
    identity_rel=float(((gfixed-gexact).norm()/gexact.norm().clamp_min(1e-30)).cpu())
    identity_cos=cosine(gfixed,gexact)
    state_identity_errors.append(identity_rel)
    flat_grads['fixed_posterior_marginals'].append(gfixed);flat_grads['exact_state_marginal'].append(gexact)
    for name,loss,g in (('fixed_posterior_marginals',fixed_nll,gfixed),('exact_state_marginal',exact_nll,gexact)):
     root=g[:,:4].reshape(-1);feet=g[:,4:].reshape(-1)
     per_draw.append(dict(source_id=item['source_id'],dataset_key=item['dataset_key'],route=route,draw=draw,objective=name,score=float(loss.detach().cpu()),grad_norm=float(g.norm().cpu()),root_feature_grad_norm=float(root.norm().cpu()),local_joint_feature_grad_norm=float(feet.norm().cpu()),paired_state_gradient_cosine=identity_cos,paired_state_gradient_relative_l2=identity_rel,valid_frames=n,geometry_sample_sha256=hashlib.sha256(geom.detach().cpu().numpy().tobytes()).hexdigest()))
   for name,grads in flat_grads.items():
    # Aggregate reliability statistics on valid physical RIC features.
    norms=torch.stack([g.norm() for g in grads]);mean_g=torch.stack(grads).mean(0)
    pair=[]
    for i in range(len(grads)):
     for k in range(i+1,len(grads)):pair.append(cosine(grads[i],grads[k]))
    half=len(grads)//2;first=torch.stack(grads[:half]).mean(0);second=torch.stack(grads[half:]).mean(0)
    route_grads[name]=dict(grad_norm_mean=float(norms.mean().cpu()),grad_norm_cv=float((norms.std(unbiased=False)/norms.mean().clamp_min(1e-30)).cpu()),pairwise_cosine_mean=float(np.mean(pair)),pairwise_cosine_median=float(np.median(pair)),split_half_cosine=cosine(first,second),mean_gradient_norm=float(mean_g.norm().cpu()))
   per_motion.append(dict(source_id=item['source_id'],dataset_key=item['dataset_key'],route=route,draws=a.draws,state_gradient_identity_max_relative_l2=float(max(state_identity_errors)),state_gradient_identity_mean_relative_l2=float(np.mean(state_identity_errors)),state_gradient_identity_mean_cosine=float(np.mean([r['paired_state_gradient_cosine'] for r in per_draw if r['source_id']==item['source_id'] and r['route']==route])),**{f'{name}_{k}':v for name,d in route_grads.items() for k,v in d.items()}))
  if (pi+1)%4==0:print(f'completed {pi+1}/{len(panel)} sources',flush=True)
 def write_csv(path,rows):
  with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write_csv(out/'per_draw_gradients.csv',per_draw);write_csv(out/'per_motion_reliability.csv',per_motion)
 rng=np.random.default_rng(SEED+77);summary=[]
 for route in ('gt','ae'):
  identity_rows=[r for r in per_motion if r['route']==route]
  identity_vals=np.array([float(r['state_gradient_identity_mean_relative_l2']) for r in identity_rows])
  identity_cos=np.array([float(r['state_gradient_identity_mean_cosine']) for r in identity_rows])
  for metric,vals in (('state_gradient_identity_relative_l2',identity_vals),('state_gradient_identity_cosine',identity_cos)):
   boots=np.array([rng.choice(vals,len(vals),replace=True).mean() for _ in range(a.bootstrap)])
   summary.append(dict(route=route,objective='fixed_vs_exact_same_geometry_draw',metric=metric,n_motions=len(vals),n_draws=len(vals)*a.draws,mean=float(vals.mean()),median=float(np.median(vals)),ci95_low=float(np.quantile(boots,.025)),ci95_high=float(np.quantile(boots,.975)),bootstrap_unit='source motion cluster',bootstrap_replicates=a.bootstrap,bootstrap_seed=SEED+77,interpretation='Numerical consistency diagnostic; fixed marginals and exact state-marginal score have the same analytic derivative at the posterior base point.'))
  for objective in ('fixed_posterior_marginals','exact_state_marginal'):
   for metric in ('grad_norm_mean','grad_norm_cv','pairwise_cosine_mean','split_half_cosine'):
    vals=np.array([float(r[f'{objective}_{metric}']) for r in per_motion if r['route']==route]);boots=np.array([rng.choice(vals,len(vals),replace=True).mean() for _ in range(a.bootstrap)])
    summary.append(dict(route=route,objective=objective,metric=metric,n_motions=len(vals),mean=float(vals.mean()),median=float(np.median(vals)),ci95_low=float(np.quantile(boots,.025)),ci95_high=float(np.quantile(boots,.975)),bootstrap_replicates=a.bootstrap,bootstrap_seed=SEED+77))
 write_csv(out/'source_bootstrap_summary.csv',summary)
 manifest=dict(device=str(dev),gpu=torch.cuda.get_device_name(dev),python_torch=torch.__version__,seed=SEED,motions=len(panel),draws_per_motion=a.draws,routes=['recorded_gt','frozen_ae_reconstruction'],split='HumanML3D validation',test_partition_accessed=False,source_panel='exact first N records from existing posterior_corruption manifest; dataset caption and frame length rechecked',posterior_checkpoint=str(P3_CKPT),posterior_sha256=conditioner.checkpoint_sha256,posterior_config=str(P3_CONFIG),ae_checkpoint=str(AE_CKPT),ae_sha256=sha(AE_CKPT),frame_rate_hz=20,gradient_units='derivative of sequence-summed P3 measurement compatibility with respect to denormalized 67D RIC physical features; no decoder gradient',geometry='reparameterized q(g|x) samples, common epsilon seeds paired between GT and AE routes, g held fixed during each motion derivative',objectives={'fixed_posterior_marginals':'negative expected frame/edge measurement log compatibility under baseline exact state marginals held fixed','exact_state_marginal':'negative seven-state chain log partition including text/geometry state prior and measurement factors'},limitations=['Neither score is a normalized density over full motion.','Geometry posterior sampling is conditional on each route baseline and gradients do not propagate through q(g|x).','Eight geometry draws estimate local reliability only, not training generalization or generated-motion outcomes.','Fixed-marginal and exact state-marginal derivatives are analytically identical at the posterior base point; their observed discrepancy is recorded as a float32 numerical diagnostic, with a separate float64 reference test.'])
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(dict(status='complete',output=str(out),summary=summary),indent=2))
if __name__=='__main__':main()
