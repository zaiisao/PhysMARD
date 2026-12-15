#!/usr/bin/env python3
"""Matched Scheme 1 / Scheme 2 MARDM joint-objective campaign.

Minimizes A + B - C + D. Contact paths are exact FFBS samples without
gradients; geometry uses Gaussian pathwise reparameterization. The selected
per-foot KL floor is documented in CONFIG.json.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data._utils.collate import default_collate

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import physmard_manuscript, PhysMARD
from models.foot_contact.p3_conditioner import P3PosteriorConditioner, sha256_file
from models.foot_contact.manuscript_posterior import ffbs_sample, full_covariance_kl
from models.foot_contact.source.model import chain_log_partition_forward
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric

P0='/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt'
BASE='/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar'
P3='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt'
P3CFG='configs/physmard_p3_scheme2_adaptation.json'
AE='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'
DATA='/disk4/jaehoon/HumanML3D'
KL_FLOOR_NATS=0.1
CPIDM=2.6145e-9

def seed_all(seed,device):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True

def model_state_from_p0(model):
    base=torch.load(BASE,map_location='cpu',weights_only=False)
    state={k:v.clone() for k,v in base['ema_mardm'].items()}
    for k,v in base['mardm'].items():
        if k.startswith('contact_adapter.state_') or k.startswith('contact_adapter.ordered_state_') or '.contact_cross_attn.' in k:state[k]=v.clone()
    p0=torch.load(P0,map_location='cpu',weights_only=False);state.update(p0['ema_contact'])
    incompatible=model.load_state_dict(state,strict=False)
    invalid=[k for k in incompatible.missing_keys if not k.startswith('clip_model.') and 'ordered_state_projection.' not in k]
    if invalid or incompatible.unexpected_keys:raise RuntimeError(f'P0 EMA loading mismatch {invalid} {incompatible.unexpected_keys}')
    return p0

def split_world_ankle_toe(motion,lengths,mean,std):
    physical=motion*std[None,None,:]+mean[None,None,:];joints=recover_from_ric(physical,22)
    for b,n in enumerate(lengths.tolist()):
        if n<joints.shape[1]:joints[b,n:]=joints[b,n-1:n]
    ankle=joints[:,:,[7,8]].transpose(1,2).contiguous();toe=joints[:,:,[10,11]].transpose(1,2).contiguous()
    return ankle.reshape(-1,joints.shape[1],3),toe.reshape(-1,joints.shape[1],3)

def joint_terms(posterior,ankle,toe,lengths,text,geom_rng,path_rng):
    b=lengths.shape[0];t=ankle.shape[1];sides=torch.arange(2,device=ankle.device).repeat(b);flat_lengths=lengths[:,None].expand(-1,2).reshape(-1);txt=text.repeat_interleave(2,0)
    mu,chol=posterior.geometry_encoder(ankle,toe,flat_lengths,sides)
    eps=torch.randn(mu.shape,device=mu.device,dtype=mu.dtype,generator=geom_rng)
    geom=mu+torch.matmul(chol,eps.unsqueeze(-1)).squeeze(-1)
    p_mu,p_chol=posterior.geometry_population(txt,sides);kl=full_covariance_kl(mu,chol,p_mu,p_chol)
    frame,edge_ll=posterior.compatibility(ankle,toe,geom,flat_lengths);init,prior_edge=posterior.contact_prior(txt,geom,sides,t);edge=prior_edge+edge_ll
    with torch.no_grad():path=ffbs_sample(init.detach(),frame.detach(),edge.detach(),flat_lengths,1,generator=path_rng)[0]
    logz=chain_log_partition_forward(init,frame,edge,flat_lengths)
    c_loss=-logz.mean();d_loss=F.relu(kl-KL_FLOOR_NATS).mean()
    return geom.reshape(b,2,6).reshape(b,12),path.reshape(b,2,t),c_loss,d_loss,{
        'measurement_logz':logz.detach().mean(),'kl_raw':kl.detach().mean(),'kl_charged':d_loss.detach(),
        'state_occupancy':torch.bincount(path.reshape(-1),minlength=7).float()/path.numel()}

def physics_loss(model,ae,latent,captions,token_lengths,frame_lengths,geometry,states,mean,std,posterior,aux_rng):
    b,l,d=latent.shape;global_state=torch.cuda.get_rng_state(latent.device);torch.cuda.set_rng_state(aux_rng.get_state(),latent.device)
    try:
        t=torch.randint(model.DiffMLPs.train_diffusion.num_timesteps,(b,),device=latent.device)
        indices,noisy,token_t,token_cond=model.full_mask_probe(latent,captions,token_lengths,t,geometry,states)
        x0_tokens=model.DiffMLPs.ddim_x0(noisy,token_t,token_cond,reduced_steps=0)
        clean=latent.reshape(b*l,d).index_copy(0,indices,x0_tokens).reshape(b,l,d)
        decoded=PhysMARD.decoder_time_major(ae.decode(clean.permute(0,2,1))).float()
        val,metrics=model.physics_nll(decoded,None,frame_lengths,mean,std,sequence_t=t,geometry=geometry,
            contact_states=states,contact_calibration=posterior.scales())
        next_aux=torch.cuda.get_rng_state(latent.device)
    finally:torch.cuda.set_rng_state(global_state,latent.device)
    aux_rng.set_state(next_aux);return val,metrics

def grad_norms(loss,params):
    grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    acc=[g.detach().float().square().sum() for g in grads if g is not None]
    return float(torch.sqrt(sum(acc,torch.zeros((),device=loss.device))).cpu())

def flat_grad(loss,params):
    ps=[p for p in params if p.requires_grad]
    if not ps or not loss.requires_grad:return None
    gs=torch.autograd.grad(loss,ps,retain_graph=True,allow_unused=True)
    return torch.cat([g.detach().float().reshape(-1) for g in gs if g is not None]) if any(g is not None for g in gs) else None

def cosine(a,b):
    if a is None or b is None:return float('nan')
    den=a.norm()*b.norm()
    return float((torch.dot(a,b)/den.clamp_min(1e-30)).cpu())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['J0','J1','J2','J3'],required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--output',required=True)
    ap.add_argument('--updates',type=int,default=1000);ap.add_argument('--batch-size',type=int,default=4);ap.add_argument('--seed',type=int,default=2026121601)
    ap.add_argument('--lr-generator',type=float,default=1e-4);ap.add_argument('--lr-posterior',type=float,default=1e-5);ap.add_argument('--lr-tolerance',type=float,default=1e-6)
    ap.add_argument('--save-steps',type=int,nargs='+',default=[100,300,1000]);ap.add_argument('--resume',default=None);a=ap.parse_args()
    device=torch.device(a.device)
    if device.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA is required; refusing CPU fallback')
    seed_all(a.seed,device);torch.set_num_threads(2);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    mean_np=np.load(Path(DATA)/'Mean.npy').astype(np.float32);std_np=np.load(Path(DATA)/'Std.npy').astype(np.float32);mean=torch.as_tensor(mean_np,device=device);std=torch.as_tensor(std_np,device=device)
    ds=Text2MotionDataset(mean_np,std_np,str(Path(DATA)/'train.txt'),'t2m',str(Path(DATA)/'new_joint_vecs'),str(Path(DATA)/'texts'),4,196,20,evaluation=False)
    data_rng=torch.Generator(device='cpu').manual_seed(a.seed+19);order=torch.randperm(len(ds),generator=data_rng).tolist();cursor=0
    ae=AE_models['AE_Model'](input_width=67);aept=torch.load(AE,map_location='cpu',weights_only=False);ae.load_state_dict(aept['ae'],strict=True);ae.to(device).eval().requires_grad_(False);del aept
    model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local',
        physics_weighting='inverse_variance',physics_mask='full',physics_ddim_steps=0,c_pidm=CPIDM,use_penetration=False).to(device)
    p0=model_state_from_p0(model);p3=P3PosteriorConditioner(P3,P3CFG,device);posterior=p3.posterior
    joint=a.arm in ('J2','J3')
    for p in posterior.parameters():p.requires_grad_(joint)
    names=list(p0['metadata']['trainable_names']);named=dict(model.named_parameters())
    for n,p in named.items():p.requires_grad_(n in names)
    ema=copy.deepcopy(model).to(device).eval().requires_grad_(False);gparams=[named[n] for n in names]
    pgroups={'geometry_posterior':list(posterior.geometry_encoder.parameters()),'geometry_population':list(posterior.geometry_population.parameters()),
      'contact_prior':list(posterior.contact_prior.parameters()),'physical_tolerances':[posterior.raw_air_mean,posterior.raw_air_sd,posterior.raw_contact_sd,posterior.raw_flat_pitch_sd,posterior.other_pitch_mean,posterior.raw_other_pitch_sd,posterior.raw_stick_sd,posterior.raw_slide_increment,posterior.raw_free_increment]}
    train_groups=[('generator',gparams,a.lr_generator)]
    if joint:train_groups += [(k,v,a.lr_tolerance if k=='physical_tolerances' else a.lr_posterior) for k,v in pgroups.items()]
    opt=AdamW([{'params':v,'lr':lr,'initial_lr':lr,'group_name':n} for n,v,lr in train_groups],betas=(.9,.99),weight_decay=1e-5)
    geom_rng=torch.Generator(device=device).manual_seed(a.seed+101);path_rng=torch.Generator(device=device).manual_seed(a.seed+202);aux_rng=torch.Generator(device=device).manual_seed(a.seed+303)
    history=[];start=0
    if a.resume:
        ck=torch.load(a.resume,map_location='cpu',weights_only=False);model.load_state_dict(ck['model_trainable'],strict=False);ema.load_state_dict(ck['ema_trainable'],strict=False);posterior.load_state_dict(ck['posterior']);opt.load_state_dict(ck['optimizer']);start=ck['step'];order=ck['order'];cursor=ck['cursor'];data_rng.set_state(ck['data_rng']);geom_rng.set_state(ck['geom_rng']);path_rng.set_state(ck['path_rng']);aux_rng.set_state(ck['aux_rng']);history=ck['history'];torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'],device)
    manifest={'arm':a.arm,'objective':{'J0':'A','J1':'A+B','J2':'A-C+D','J3':'A+B-C+D'}[a.arm],
      'generator_initializer':P0,'generator_initializer_sha256':sha256_file(P0),'generator_base_checkpoint':BASE,'generator_base_sha256':sha256_file(BASE),
      'posterior_initializer':P3,'posterior_sha256':p3.checkpoint_sha256,'autoencoder':AE,'autoencoder_sha256':sha256_file(AE),
      'data_split':'HumanML3D train only','test_partition_accessed':False,'device':torch.cuda.get_device_name(device),'seed':a.seed,'batch_size':a.batch_size,
      'updates':a.updates,'trainable_generator_parameters':names,'posterior_trainable':joint,
      'learning_rates':{n:lr for n,_,lr in train_groups},'optimizer':'AdamW betas=(0.9,0.99), weight_decay=1e-5',
      'physics_estimator':'all-valid-token all-masked Eq.108 clean estimate, Eq.51 residual, inverse posterior-variance weight c_PIDM/(2 Sigma_k)',
      'c_PIDM':CPIDM,'geometry_sampling':'full-covariance pathwise reparameterization','contact_sampling':'exact FFBS; no pathwise gradient through discrete states',
      'measurement':'exact log-space forward recursion, one geometry draw per foot and clip','kl_floor_nats_per_foot':KL_FLOOR_NATS,
      'kl_floor_note':'Manuscript requires a non-annealed floor but does not numerically specify it; 0.1 nat per foot is this campaign choice.',
      'optimizer_state':'fresh identical AdamW initialization across arms; P0 artifact stores EMA deltas and raw-parameter moments, so moments were not paired with EMA weights.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(out/'configuration.json').write_text(json.dumps(vars(a),indent=2)+'\n')
    save_steps=sorted(set(a.save_steps+[a.updates]));t0=time.time();model.train();posterior.train()
    params_by_group={'generator':gparams,**pgroups}
    if not a.resume:
        payload={'step':0,'model_trainable':{k:v.detach().cpu() for k,v in model.state_dict().items() if k in names},
          'ema_trainable':{k:v.detach().cpu() for k,v in ema.state_dict().items() if k in names},
          'raw_contact':{k:v.detach().cpu() for k,v in model.state_dict().items() if k in names},
          'ema_contact':{k:v.detach().cpu() for k,v in ema.state_dict().items() if k in names},
          'posterior':{k:v.detach().cpu() for k,v in posterior.state_dict().items()},'optimizer':opt.state_dict(),
          'history':[],'order':order,'cursor':cursor,'data_rng':data_rng.get_state(),'geom_rng':geom_rng.get_state(),
          'path_rng':path_rng.get_state(),'aux_rng':aux_rng.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(device)}
        torch.save(payload,out/'checkpoint_000000.pt')
    for step in range(start+1,a.updates+1):
        if cursor+a.batch_size>len(order):order=torch.randperm(len(ds),generator=data_rng).tolist();cursor=0
        ids=order[cursor:cursor+a.batch_size];cursor+=a.batch_size;batch=default_collate([ds[i] for i in ids]);captions,motion,lengths=batch
        motion=motion.to(device,dtype=torch.float32);lengths=lengths.to(device,dtype=torch.long);tl=lengths//4
        with torch.no_grad():latent=ae.encode(motion);text=model.encode_text(captions)
        ankle,toe=split_world_ankle_toe(motion,lengths,mean,std)
        # All arms use the same pathwise geometry and exact FFBS draws from
        # their matched P3 initialization. Dedicated RNG streams preserve
        # identical native diffusion draws despite the added joint terms.
        geom,states,c,d,pm=joint_terms(posterior,ankle,toe,lengths,text,geom_rng,path_rng)
        if not joint:c=torch.zeros((),device=device);d=torch.zeros((),device=device)
        opt.zero_grad(set_to_none=True)
        la=MARDM.forward_loss(model,latent,captions,tl,geometry=geom,contact_states=states)
        lb=torch.zeros((),device=device);physical_metrics={}
        if a.arm in ('J1','J3'):lb,physical_metrics=physics_loss(model,ae,latent.permute(0,2,1),captions,tl,lengths,geom,states,mean,std,posterior,aux_rng)
        lc=c if joint else torch.zeros_like(la);ld=d if joint else torch.zeros_like(la);total=la+lb+lc+ld
        if not torch.isfinite(total):raise FloatingPointError(f'{a.arm} nonfinite objective at update {step}')
        active_groups={k:v for k,v in params_by_group.items() if any(p.requires_grad for p in v)};diag={}
        expected={'A':['generator','geometry_posterior'],
                  'B':['generator','geometry_posterior'],
                  'C':['geometry_posterior','contact_prior','physical_tolerances'],
                  'D':['geometry_posterior','geometry_population']}
        for label,obj in [('A',la),('B',lb),('C',lc),('D',ld)]:
            for gn in active_groups:diag[f'grad_{label}_{gn}']=0.
            if obj.requires_grad:
                for gn in expected[label]:
                    if gn in active_groups:diag[f'grad_{label}_{gn}']=grad_norms(obj,active_groups[gn])
        a_gen=flat_grad(la,gparams);b_gen=flat_grad(lb,gparams)
        diag['cos_A_B_generator']=cosine(a_gen,b_gen)
        if joint:
            a_q=flat_grad(la,pgroups['geometry_posterior']);b_q=flat_grad(lb,pgroups['geometry_posterior'])
            diag['cos_A_B_geometry_posterior']=cosine(a_q,b_q)
        else:diag['cos_A_B_geometry_posterior']=float('nan')
        # Reset the global stream to the post-native state after auxiliary draws
        # so each arm sees identical native stochastic inputs on the next batch.
        total.backward()
        # Log per-block norms without clipping. A global norm clip would let
        # measurement/KL gradients rescale the generator's native update and
        # would alter the P0 optimizer policy.
        gn_by_group={name:torch.nn.utils.clip_grad_norm_(ps,float('inf')) for name,ps,_ in train_groups}
        gn=torch.linalg.vector_norm(torch.stack([v.detach().float() for v in gn_by_group.values()]))
        if not torch.isfinite(gn):raise FloatingPointError(f'{a.arm} nonfinite gradient at update {step}')
        for pg in opt.param_groups:pg['lr']=pg['initial_lr']*min(1.,step/75.)
        opt.step()
        with torch.no_grad():
            ema_params=dict(ema.named_parameters())
            for n,p in model.named_parameters():
                if n in names:ema_params[n].mul_(.99).add_(p,alpha=.01)
        row={'step':step,'A_native':float(la.detach()),'B_physics':float(lb.detach()),'C_negative_measurement':float(lc.detach()),'D_KL_floor':float(ld.detach()),
          'total':float(total.detach()),'gradient_norm_preclip':float(gn.detach()),
          'gradient_norms_preclip_by_group':{k:float(v.detach()) for k,v in gn_by_group.items()},
          'measurement_logz':float(pm['measurement_logz']),'geometry_kl_raw':float(pm['kl_raw']),
          'geometry_kl_charged':float(pm['kl_charged']),'state_occupancy':pm['state_occupancy'].detach().cpu().tolist(),
          'tolerance_scales':{k:float(v.detach()) for k,v in posterior.scales().items()},'elapsed_s':time.time()-t0,
          **{k:float(v.detach()) for k,v in physical_metrics.items() if torch.is_tensor(v) and v.numel()==1},**diag}
        history.append(row)
        if step%10==0:print(json.dumps(row),flush=True)
        if step in save_steps:
            payload={'step':step,'model_trainable':{k:v.detach().cpu() for k,v in model.state_dict().items() if k in names},'ema_trainable':{k:v.detach().cpu() for k,v in ema.state_dict().items() if k in names},
              'raw_contact':{k:v.detach().cpu() for k,v in model.state_dict().items() if k in names},'ema_contact':{k:v.detach().cpu() for k,v in ema.state_dict().items() if k in names},
              'posterior':{k:v.detach().cpu() for k,v in posterior.state_dict().items()},'optimizer':opt.state_dict(),'history':history,
              'order':order,'cursor':cursor,'data_rng':data_rng.get_state(),'geom_rng':geom_rng.get_state(),'path_rng':path_rng.get_state(),'aux_rng':aux_rng.get_state(),
              'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(device)}
            torch.save(payload,out/f'checkpoint_{step:06d}.pt');
            with (out/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(f'{a.arm}: saved update {step}',flush=True)
    manifest['status']='complete';manifest['elapsed_seconds']=time.time()-t0;(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':'complete','arm':a.arm,'step':a.updates,'output':str(out),'elapsed':time.time()-t0}),flush=True)

if __name__=='__main__':main()
