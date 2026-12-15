#!/usr/bin/env python3
"""Matched P0 training with the original Eq. 51 likelihood on one-step or sampled motions."""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, math, random, sys, time
import importlib.util
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data._utils.collate import default_collate

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
_base_path=ROOT/'experiments/coordination_sample_based_supervision/campaign.py'
_base_spec=importlib.util.spec_from_file_location('coordination_campaign_base',_base_path)
C=importlib.util.module_from_spec(_base_spec);_base_spec.loader.exec_module(C)
from models.MARDM import MARDM
from models.PhysMARD import PhysMARD
from models.foot_contact.source.geometry import FOOT_JOINTS
from models.foot_contact.source.model import GEOMETRY_DIM, support_point_positions
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric
from utils.train_utils import lengths_to_mask

HERE=Path(__file__).resolve().parent
OUT_DEFAULT=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/manuscript_sampled_likelihood_20261215')
DEFAULT_C_PIDM=0.0003890523122530724
FPS=20.;EPS=1e-12

def aux_rng(seed,device):
    """Fork global RNG so auxiliary draws cannot perturb the matched native stream."""
    idx=device.index if device.index is not None else torch.cuda.current_device()
    return torch.random.fork_rng(devices=[idx],enabled=True),seed

@contextmanager
def isolated_aux_rng(seed,device):
    ctx,_=aux_rng(seed,device)
    with ctx:
        torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
        yield

def model_init(device):
    model,ema,opt,names,p0=C.make_model(device,C.INIT)
    model.c_pidm=DEFAULT_C_PIDM
    model.physics_mask='full';model.physics_ddim_steps=0;model.use_penetration=False
    return model,ema,opt,names,p0

def decode_normalized(ae,z):
    """Frozen AE output in normalized 67D feature units, matching PhysMARD.physics_nll."""
    return PhysMARD.decoder_time_major(ae.decode(z.transpose(1,2).contiguous())).float()

def fullmask_one_step(model,ae,captions,latent_lengths,geom,states,clean_sequence,mean,std,seed):
    b,L,d=clean_sequence.shape
    tmax=model.DiffMLPs.train_diffusion.num_timesteps
    device=clean_sequence.device
    with isolated_aux_rng(seed,device):
        t=torch.randint(tmax,(b,),device=device)
        indices,noisy,token_t,token_cond=model.full_mask_probe(
            clean_sequence,captions,latent_lengths,t,geom,states)
        zhat=model.DiffMLPs.ddim_x0(noisy,token_t,token_cond,reduced_steps=0)
        pred=clean_sequence.reshape(b*L,d).index_copy(0,indices,zhat).reshape(b,L,d)
        decoded=decode_normalized(ae,pred)
    return decoded,t,indices

def fullmask_sampled(model,ae,captions,geom,states,latent_lengths,frame_lengths,mean,std,K,seed,
                     *,tail_checkpoint=True,grad=True):
    """One completed all-mask DDPM sample with detached prefix and exactly K gradient steps."""
    b=geom.shape[0];L=states.shape[-1]//4;d=model.ae_dim;device=geom.device
    if states.shape[-1] != 4*L or int(latent_lengths.max()) > L:
        raise ValueError('contact frames and padded latent-token dimensions do not align')
    with isolated_aux_rng(seed,device):
        pad,cond,contact,h,valid_ix=C.full_context(model,captions,geom,states,latent_lengths,L)
        xT=torch.randn((len(valid_ix),d),device=device)
        if grad:
            zflat=C.reverse_chain(model.DiffMLPs.gen_diffusion,model.DiffMLPs.net,xT,
                h.reshape(b*L,-1)[valid_ix],total_k=K,checkpoint_tail=tail_checkpoint)
        else:
            with torch.no_grad():
                zflat=C.reverse_chain(model.DiffMLPs.gen_diffusion,model.DiffMLPs.net,xT,
                    h.reshape(b*L,-1)[valid_ix],total_k=int(model.DiffMLPs.gen_diffusion.num_timesteps),
                    checkpoint_tail=False)
        full=torch.zeros((b*L,d),device=device).index_copy(0,valid_ix,zflat).reshape(b,L,d)
        decoded=decode_normalized(ae,full)
    return decoded,full,valid_ix

def eq51_velocity_groups(joints,geometry,states,lengths,calibration):
    """Diagnostic partition of the authoritative Eq. 51 velocity term, without changing it."""
    b,F=joints.shape[:2];dev=joints.device;dtype=joints.dtype
    geom=geometry.detach().reshape(b*2,GEOMETRY_DIM)
    ankle=torch.stack((joints[:,:,FOOT_JOINTS['left'][0]],joints[:,:,FOOT_JOINTS['right'][0]]),dim=1)
    toe=torch.stack((joints[:,:,FOOT_JOINTS['left'][1]],joints[:,:,FOOT_JOINTS['right'][1]]),dim=1)
    valid=torch.arange(F,device=dev)[None,None,:] < lengths[:,None,None]
    ankle=torch.where(valid[...,None],ankle,torch.zeros_like(ankle))
    unit=torch.zeros_like(ankle);unit[...,0]=1.
    toe=torch.where(valid[...,None],toe,ankle+unit)
    points=support_point_positions(ankle.reshape(b*2,F,3),toe.reshape(b*2,F,3),geom).reshape(b,2,F,3,3)
    prev,cur=states[:,:,:-1],states[:,:,1:]
    dest=torch.where(cur>=5,2,1)
    ix=dest[...,None,None].expand(-1,-1,-1,1,3)
    p1=points[:,:,1:].gather(3,ix).squeeze(3);p0=points[:,:,:-1].gather(3,ix).squeeze(3)
    vel=(p1[...,(0,2)]-p0[...,(0,2)])*FPS
    same_region=((((prev>=1)&(prev<=2))&((cur>=1)&(cur<=2))) |
                 (((prev>=3)&(prev<=4))&((cur>=3)&(cur<=4))) | ((prev>=5)&(cur>=5)))
    sticking=(prev==cur)&((cur==1)|(cur==3)|(cur==5));sliding=same_region&~sticking
    free=~(sticking|sliding)
    validstep=(valid[:,:,1:]&valid[:,:,:-1])
    scales={k:torch.as_tensor(calibration[k],device=dev,dtype=dtype).detach()
            for k in ('stick_speed_sd','slide_speed_sd','free_speed_sd')}
    masks={'stick_velocity':sticking,'slide_velocity':sliding,'free_velocity':free}
    sd={'stick_velocity':scales['stick_speed_sd'],'slide_velocity':scales['slide_speed_sd'],
        'free_velocity':scales['free_speed_sd']}
    return {name:((vel/scale[...,None]).square().sum(-1)*mask*validstep).sum((1,2))
            for (name,mask),scale in zip(masks.items(),sd.values())}

def residual_components(pred_norm,geom,states,frame_lengths,mean,std,calibration):
    physical=pred_norm.float()*std[None,None]+mean[None,None]
    joints=recover_from_ric(physical,22)
    raw=PhysMARD.contact_sticking_residual(joints,geom.reshape(len(geom),2,6),states,
        frame_lengths,contact_calibration=calibration,return_terms=True)
    split=eq51_velocity_groups(joints,geom,states,frame_lengths,calibration)
    return raw,split,joints

def physics_loss(model,pred_norm,reference_motion,frame_lengths,mean,std,geometry,states,
                 calibration,weighting,sequence_t=None):
    prior_weighting=model.physics_weighting
    model.physics_weighting=weighting
    try:
        loss,_=model.physics_nll(pred_norm,reference_motion,frame_lengths,mean,std,
            sequence_t=sequence_t,geometry=geometry,contact_states=states,
            contact_calibration=calibration)
    finally:model.physics_weighting=prior_weighting
    return loss,{}

def grads(loss,params,retain=False):
    got=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
    return [torch.zeros_like(p) if g is None else g.detach() for p,g in zip(params,got)]

def gradnorm(gs):
    if not gs:return 0.
    return float(torch.sqrt(sum(g.float().square().sum() for g in gs)).detach().cpu())

def dotcos(a,b):
    dot=sum((x.float()*y.float()).sum() for x,y in zip(a,b))
    na=torch.sqrt(sum(x.float().square().sum() for x in a));nb=torch.sqrt(sum(y.float().square().sum() for y in b))
    return float((dot/(na*nb+EPS)).detach().cpu())

def gradient_budget(native_g,physics_g,alpha_nominal,*,target=.10,max_alpha=10.,min_norm=1e-10,smoothing=.90):
    nn=gradnorm(native_g);pn=gradnorm(physics_g)
    if nn<min_norm or pn<min_norm:
        return 0.,alpha_nominal,nn,pn,0.,dotcos(native_g,physics_g)
    instant=min(max_alpha,target*nn/pn)
    nominal=smoothing*alpha_nominal+(1-smoothing)*instant
    alpha=min(nominal,instant,max_alpha)
    ratio=alpha*pn/max(nn,EPS)
    return alpha,nominal,nn,pn,ratio,dotcos(native_g,physics_g)

def clone_parameters(model,names):
    ps=dict(model.named_parameters());return {n:ps[n].detach().clone() for n in names}

def restore_parameters(model,names,saved):
    ps=dict(model.named_parameters())
    with torch.no_grad():
        for n in names:ps[n].copy_(saved[n])

def set_grads(model,names,gs):
    ps=dict(model.named_parameters())
    for p in ps.values():p.grad=None
    for n,g in zip(names,gs):ps[n].grad=g.clone()

def update_metrics(model,opt,names,native_g,total_g):
    before=clone_parameters(model,names);opt_state=copy.deepcopy(opt.state_dict())
    set_grads(model,names,native_g);opt.step()
    native_delta=torch.cat([(dict(model.named_parameters())[n].detach()-before[n]).float().reshape(-1) for n in names])
    restore_parameters(model,names,before);opt.load_state_dict(copy.deepcopy(opt_state));C.optimizer_state_to_parameters(opt)
    set_grads(model,names,total_g);opt.step()
    actual=torch.cat([(dict(model.named_parameters())[n].detach()-before[n]).float().reshape(-1) for n in names])
    incr=actual-native_delta
    return float(native_delta.norm()),float(actual.norm()),float(incr.norm())

def ema_update(model,ema,names):
    mp=dict(model.named_parameters());ep=dict(ema.named_parameters())
    with torch.no_grad():
        for n in names:
            decay=.99 if ('contact_adapter.' in n or '.contact_cross_attn.' in n) else .999
            ep[n].mul_(decay).add_(mp[n],alpha=1-decay)

def batch_digest(captions,motion,frames):
    return hashlib.sha256(('\n'.join(captions)).encode()+motion.detach().cpu().numpy().tobytes()+
                          frames.detach().cpu().numpy().tobytes()).hexdigest()

def calc_aux(model,ae,details,captions,latent_lengths,frame_lengths,motion,geometry,states,
             mean,std,calibration,arm,step,K,aux_seed):
    dev=motion.device
    if arm=='B':
        with isolated_aux_rng(aux_seed,dev):
            physics_t=torch.randint(model.DiffMLPs.train_diffusion.num_timesteps,(len(captions),),device=dev)
            indices,noisy,token_t,token_cond=model.full_mask_probe(details['clean_sequence'],captions,
                latent_lengths,physics_t,geometry,states)
            ptoken=model.DiffMLPs.ddim_x0(noisy,token_t,token_cond,reduced_steps=0)
            b,L,d=details['clean_sequence'].shape
            z=details['clean_sequence'].reshape(b*L,d).index_copy(0,indices,ptoken).reshape(b,L,d)
            pred=decode_normalized(ae,z)
        loss,_=physics_loss(model,pred,motion,frame_lengths,mean,std,geometry,states,
            calibration,'inverse_variance',sequence_t=physics_t)
        return loss,pred,dict(physics_t=physics_t,valid_token_count=int(indices.numel()),
                              total_valid_tokens=int((latent_lengths).sum().item()),sample_seconds=0.)
    start=time.time()
    pred,latent,indices=fullmask_sampled(model,ae,captions,geometry,states,latent_lengths,
        frame_lengths,mean,std,K,aux_seed,tail_checkpoint=True,grad=True)
    loss,_=physics_loss(model,pred,motion,frame_lengths,mean,std,geometry,states,
        calibration,'uniform',sequence_t=None)
    return loss,pred,dict(physics_t=None,valid_token_count=int(indices.numel()),
        total_valid_tokens=int(latent_lengths.sum().item()),sample_seconds=time.time()-start)

def train_update(args,model,ema,opt,names,ae,p3,mean,std,batch,step,alpha_nominal):
    captions,motion,frames=batch;dev=next(model.parameters()).device
    motion=motion.to(dev,dtype=torch.float32);frames=frames.to(dev,dtype=torch.long);latent_lengths=frames//4
    with torch.no_grad():lat=ae.encode(motion);txt=model.encode_text(captions);geom,states=p3.sample(motion,frames,txt,mean,std)
    details=C.batch_native(model,lat,captions,latent_lengths,geom,states)
    native=details['loss'];params=[p for n,p in model.named_parameters() if n in names]
    native_g=grads(native,params)
    aux_loss,pred,meta=calc_aux(model,ae,details,captions,latent_lengths,frames,motion,geom,states,
        mean,std,p3.calibration,args.arm,step,args.K,args.seed+2000000+step)
    physics_g=grads(aux_loss,params)
    alpha,alpha_nominal,nn,pn,ratio,cosine=gradient_budget(native_g,physics_g,alpha_nominal,
        target=args.gradient_budget,max_alpha=args.max_alpha,smoothing=args.alpha_smoothing)
    total_g=[g+alpha*q for g,q in zip(native_g,physics_g)]
    update_norms=(None,None,None)
    if step%100==0:
        update_norms=update_metrics(model,opt,names,native_g,total_g)
    else:
        set_grads(model,names,total_g);opt.step()
    ema_update(model,ema,names)
    raw,split,_=residual_components(pred,geom,states,frames,mean,std,p3.calibration)
    term_vals={k:float(v.detach().mean().cpu()) for k,v in raw.items()}
    term_vals.update({k:float(v.detach().mean().cpu()) for k,v in split.items()})
    row=dict(arm=args.arm,update=step,native_loss=float(native.detach()),physics_likelihood=float(aux_loss.detach()),
        alpha=float(alpha),alpha_nominal=float(alpha_nominal),native_grad_norm=nn,physics_grad_norm=pn,
        weighted_physics_native_grad_ratio=ratio,gradient_cosine=cosine,
        native_adamw_update_norm=update_norms[0],combined_adamw_update_norm=update_norms[1],
        incremental_adamw_update_norm=update_norms[2],valid_tokens=meta['valid_token_count'],
        total_valid_tokens=meta['total_valid_tokens'],differentiable_token_fraction=meta['valid_token_count']/max(1,meta['total_valid_tokens']),
        sampled_prefix_seconds=meta['sample_seconds'],physics_t_mean=(float(meta['physics_t'].float().mean()) if meta['physics_t'] is not None else None),
        raw_eq51_terms=term_vals,batch_sha256=batch_digest(captions,motion,frames))
    if not math.isfinite(row['native_loss']) or not math.isfinite(row['physics_likelihood']) or not math.isfinite(nn+pn+ratio):
        raise FloatingPointError(f'nonfinite loss/gradient at {args.arm} update {step}')
    return row,alpha_nominal

def save_delta(path,model,ema,opt,names,global_step,local_step,history,metadata,order,cursor,gen,rngstates,alpha_nominal):
    ps=dict(model.named_parameters());ep=dict(ema.named_parameters())
    payload=dict(step=global_step,campaign_update=local_step,raw_contact={n:ps[n].detach().cpu().clone() for n in names},
        ema_contact={n:ep[n].detach().cpu().clone() for n in names},optimizer=opt.state_dict(),
        optimizer_param_names=names,history=history,metadata=metadata,order=order,cursor=cursor,
        order_rng=gen.get_state(),rng=rngstates,alpha_nominal=alpha_nominal)
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(payload,tmp);tmp.replace(path)

def run_train(args,device):
    out=Path(args.output)/args.arm;out.mkdir(parents=True,exist_ok=True)
    C.seed_all(args.seed,device);model,ema,opt,names,p0=model_init(device);ae,p3,mean,std,meann,stdn=C.load_frozen(device)
    ds=Text2MotionDataset(meann,stdn,str(C.DATA/'train.txt'),'t2m',str(C.DATA/'new_joint_vecs'),str(C.DATA/'texts'),4,196,20,evaluation=False)
    gen=torch.Generator(device='cpu');order=p0['order'];cursor=int(p0['cursor']);gen.set_state(p0['order_rng'])
    hist=[];start=time.time();model.train();ema.eval();alpha_nominal=args.alpha_initial
    metadata=dict(arm=args.arm,estimator={'B':'original Eq. 51 one-step estimate, all-mask context, manuscript inverse-posterior-variance weighting plus bounded gradient budget',
        'C':f'original Eq. 51 completed all-mask native DDPM sample, detached prefix and final K={args.K} reverse steps differentiated, uniform residual reduction plus bounded gradient budget'}[args.arm],
        initializer=str(C.INIT),initializer_sha256=C.sha256_file(C.INIT),base=str(C.BASE),base_sha256=C.sha256_file(C.BASE),
        p3=str(C.P3),p3_sha256=C.sha256_file(C.P3),p3_calibration=p3.calibration,ae=str(C.AE_PATH),ae_sha256=C.sha256_file(C.AE_PATH),
        train_split_sha256=C.sha256_file(C.DATA/'train.txt'),device=torch.cuda.get_device_name(device),trainable_names=names,
        optimizer='inherited P0 AdamW; betas=(0.9,0.99), weight_decay=1e-5; grouped LR=1e-4/1e-5',
        fixed_aux_gradient_budget=args.gradient_budget,max_alpha=args.max_alpha,alpha_initial=args.alpha_initial,
        alpha_smoothing=args.alpha_smoothing,per_update_gradient_computation=True,
        c_pidm=DEFAULT_C_PIDM,Eq51_reduction='mean over batch of per-sequence summed standardized Gaussian residual terms',
        auxiliary_rng=f'isolated seed {args.seed+2000000}+step; native stream reseeded by seed+step')
    (out/'CONFIG.json').write_text(json.dumps(metadata,indent=2)+'\n')
    save_delta(out/'checkpoint_plus0000.pt',model,ema,opt,names,int(p0['step']),0,hist,metadata,order,cursor,gen,p0['rng'],alpha_nominal)
    milestones={100,300,1000}
    for step in range(1,args.updates+1):
        C.seed_all(args.seed+step,device)
        if cursor+args.batch_size>len(order):order=torch.randperm(len(ds),generator=gen).tolist();cursor=0
        ids=order[cursor:cursor+args.batch_size];cursor+=args.batch_size
        batch=default_collate([ds[i] for i in ids])
        row,alpha_nominal=train_update(args,model,ema,opt,names,ae,p3,mean,std,batch,step,alpha_nominal)
        row['elapsed_seconds']=time.time()-start;hist.append(row)
        if step%10==0:print(json.dumps(row),flush=True)
        if step in milestones:
            rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device))
            save_delta(out/f'checkpoint_plus{step:04d}.pt',model,ema,opt,names,int(p0['step'])+step,step,hist,metadata,order,cursor,gen,rng,alpha_nominal)
            (out/'training.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in hist))
            print(f'SAVED {args.arm} +{step}',flush=True)
    (out/'completion.json').write_text(json.dumps(dict(status='complete',updates=args.updates,seconds=time.time()-start),indent=2)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=('B','C'),required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',default=str(OUT_DEFAULT));p.add_argument('--seed',type=int,default=2026121601)
    p.add_argument('--K',type=int,default=3);p.add_argument('--updates',type=int,default=1000);p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--gradient-budget',type=float,default=.10);p.add_argument('--max-alpha',type=float,default=10.)
    p.add_argument('--alpha-initial',type=float,default=1.);p.add_argument('--alpha-smoothing',type=float,default=.90)
    args=p.parse_args();dev=torch.device(args.device)
    if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA device required')
    torch.cuda.set_device(dev);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    run_train(args,dev)

if __name__=='__main__':main()
