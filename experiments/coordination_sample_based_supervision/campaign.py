#!/usr/bin/env python3
"""Matched P0 continuation with native, one-step, or truncated sampled coordination loss."""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.checkpoint import checkpoint
from torch.utils.data._utils.collate import default_collate

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'experiments/contact_conditioning_recovery'))
from models.AE import AE_models
from models.MARDM import MARDM
from models.PhysMARD import PhysMARD, physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner, sha256_file
from models.foot_contact.source.model import support_point_positions
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric
from utils.train_utils import lengths_to_mask, cosine_schedule

ART=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215')
INIT=ART/'checkpoints/P0_checkpoint_005000.pt'
BASE=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204')/'runs/t2m/S2-B/model/it003000.tar'
P3=Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
PCONF=ROOT/'configs/physmard_p3_scheme2_adaptation.json'
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA=Path('/disk4/jaehoon/HumanML3D')
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
COND=BASE.parents[4]/'evaluation_teacher_conditioned_dev256_v3/p3_conditions.npz'
FPS=20.; EPS=1e-12

def seed_all(s,device):
    random.seed(s);np.random.seed(s%(2**32));torch.manual_seed(s);torch.cuda.manual_seed_all(s)

def state_digest(model,names):
    h=hashlib.sha256()
    ps=dict(model.named_parameters())
    for n in names:h.update(n.encode());h.update(ps[n].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def make_model(device, init, variant='raw'):
    p0=torch.load(init,map_location='cpu',weights_only=False)
    base=torch.load(BASE,map_location='cpu',weights_only=False)
    rawbase={k:v.clone() for k,v in base['ema_mardm'].items()}
    for k,v in base['mardm'].items():
        if k.startswith(('contact_adapter.state_','contact_adapter.ordered_state_')) or '.contact_cross_attn.' in k:rawbase[k]=v.clone()
    ema_base={k:v.clone() for k,v in rawbase.items()}
    rawbase.update(p0['raw_contact']);ema_base.update(p0['ema_contact'])
    model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,
        contact_conditioning=True,contact_attention_mode='aligned_local',physics_weighting='inverse_variance',
        physics_mask='full',physics_ddim_steps=0,c_pidm=0.,use_penetration=False)
    res=model.load_state_dict(rawbase,strict=False)
    bad=[k for k in res.missing_keys if not k.startswith('clip_model.') and 'ordered_state_projection.' not in k]
    if bad or res.unexpected_keys:raise RuntimeError(f'base/model mismatch {bad} {res.unexpected_keys}')
    ema=copy.deepcopy(model)
    ema.load_state_dict(ema_base,strict=False)
    names=list(p0['optimizer_param_names']); ps=dict(model.named_parameters())
    if len(names)!=18 or any(n not in ps for n in names):raise RuntimeError('P0 trainable parameter identity mismatch')
    for n,p in ps.items():p.requires_grad_(n in names)
    for p in ema.parameters():p.requires_grad_(False)
    groups=[];at=0
    for saved_group in p0['optimizer']['param_groups']:
        count=len(saved_group['params']);gnames=names[at:at+count];at+=count
        groups.append({'params':[ps[n] for n in gnames],'lr':saved_group['lr'],'lr_scale':saved_group.get('lr_scale',1.)})
    if at!=len(names):raise RuntimeError('AdamW parameter group/name mismatch')
    opt=AdamW(groups,lr=1e-4,betas=(.9,.99),weight_decay=1e-5)
    opt.load_state_dict(p0['optimizer'])
    optimizer_state_to_parameters(opt)
    model.to(device);ema.to(device);optimizer_state_to_parameters(opt)
    return model,ema,opt,names,p0

def load_frozen(device):
    mean=np.load(DATA/'Mean.npy').astype(np.float32);std=np.load(DATA/'Std.npy').astype(np.float32)
    ck=torch.load(AE_PATH,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(ck['ae'],strict=True);del ck
    ae.to(device).eval().requires_grad_(False)
    p3=P3PosteriorConditioner(str(P3),str(PCONF),device)
    return ae,p3,torch.as_tensor(mean,device=device),torch.as_tensor(std,device=device),mean,std

def valid_contact_mask(states,lengths,device):
    b,feet,frames=states.shape
    if frames<2:return torch.zeros((b,feet,0),dtype=torch.bool,device=device)
    prev,cur=states[:,:,:-1],states[:,:,1:]
    t=torch.arange(frames-1,device=device)[None,None,:]
    valid=t<(lengths[:,None,None]-1)
    return valid&(prev==cur)&((cur==1)|(cur==3)|(cur==5))

def physical_parts(physical_motion,geom,states,lengths):
    """Recover coordinates from already-denormalized 67D features."""
    b,frames,_=physical_motion.shape;dev=physical_motion.device
    physical=physical_motion.float()
    joints=recover_from_ric(physical,22)
    ankle=torch.stack((joints[:,:,7],joints[:,:,8]),dim=1)
    toe=torch.stack((joints[:,:,10],joints[:,:,11]),dim=1)
    pts=support_point_positions(ankle.reshape(b*2,frames,3),toe.reshape(b*2,frames,3),geom.reshape(b*2,6)).reshape(b,2,frames,3,3)
    point_idx=torch.where(states[:,:,1:]>=5,2,1)
    ix=point_idx[...,None,None].expand(-1,-1,-1,1,3)
    p1=pts[:,:,1:].gather(3,ix).squeeze(3);p0=pts[:,:,:-1].gather(3,ix).squeeze(3)
    w=(p1[...,(0,2)]-p0[...,(0,2)])*FPS
    root=joints[:,:,0,(0,2)]
    u=torch.diff(root,dim=1)[:,None].expand_as(w)*FPS
    v=w-u
    st=valid_contact_mask(states,lengths,dev)
    return joints,u,v,w,st

def coord_stats(pred_physical,ref_norm,geom,states,lengths,mean,std):
    """Score physical decoder output against normalized reference exactly once."""
    ref_physical=ref_norm.float()*std[None,None]+mean[None,None]
    _,u,v,w,st=physical_parts(pred_physical,geom,states,lengths)
    _,ur,vr,wr,_=physical_parts(ref_physical,geom,states,lengths)
    rows=[];losses=[]
    for b in range(pred_physical.shape[0]):
        m=st[b]
        if not bool(m.any()):continue
        sq=lambda x:x.square().sum(-1)
        we=sq(w[b])[m].mean();ue=sq(u[b])[m].mean();ve=sq(v[b])[m].mean()
        ref_e=(sq(ur[b])+sq(vr[b]))[m].mean().detach()
        den=ue+ve+0.01*ref_e+1e-5
        loss=we/den
        losses.append(loss)
        rows.append(dict(coord=float(loss.detach()),stick_world_energy=float(we.detach()),
          stick_root_energy=float(ue.detach()),stick_relative_energy=float(ve.detach()),
          reference_component_energy=float(ref_e),denominator=float(den.detach()),
          valid_sticking_transitions=int(m.sum().detach())))
    if not losses:return None,{}
    vals={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='valid_sticking_transitions'}
    vals['valid_sticking_transitions']=sum(r['valid_sticking_transitions'] for r in rows)
    return torch.stack(losses).mean(),vals

def decode(ae,z,mean,std):
    d=PhysMARD.decoder_time_major(ae.decode(z.transpose(1,2).contiguous())).float()
    return d*std[None,None]+mean[None,None]

def full_context(model,captions,geom,states,lengths,L):
    b=len(captions);dev=geom.device
    if states.shape!=(b,2,4*L):
        raise ValueError(f'frame/contact/latent alignment mismatch: states={tuple(states.shape)} latent_tokens={L} frame_lengths={lengths.tolist()}')
    pad=~lengths_to_mask(lengths,L)
    with torch.no_grad():cond=model.encode_text(captions)
    contact=model.contact_tokens(geom,states,pad)
    x=torch.where(pad[...,None],torch.zeros((b,L,model.ae_dim),device=dev),model.mask_latent.expand(b,L,-1))
    h=model.forward(x,cond,pad,contact=contact)
    ix=(~pad).reshape(-1).nonzero(as_tuple=True)[0]
    return pad,cond,contact,h,ix

def reverse_chain(diff,net,x,h,*,total_k,checkpoint_tail):
    T=int(diff.num_timesteps)
    if total_k>T:raise ValueError('K exceeds reverse schedule')
    differentiable_steps=0
    for step in range(T-1,-1,-1):
        t=torch.full((x.shape[0],),step,device=x.device,dtype=torch.long)
        if step>=total_k:
            with torch.no_grad():x=diff.p_sample(net,x,t,clip_denoised=False,model_kwargs={'c':h})['sample']
            x=x.detach()
        else:
            if torch.is_grad_enabled():differentiable_steps+=1
            def fn(xx,hh,tt=t):return diff.p_sample(net,xx,tt,clip_denoised=False,model_kwargs={'c':hh})['sample']
            if checkpoint_tail:x=checkpoint(fn,x,h,use_reentrant=False,preserve_rng_state=True)
            else:x=fn(x,h)
    expected=min(total_k,T) if torch.is_grad_enabled() else 0
    if differentiable_steps!=expected:
        raise AssertionError(f'expected {expected} differentiable reverse steps, got {differentiable_steps}')
    return x

def sampled_motion(model,ae,captions,geom,states,lengths,ref_latents,mean,std,K,outer=2,grad=True,tail_checkpoint=True):
    b,L,d=ref_latents.shape;pad,cond,contact,h,valid_ix=full_context(model,captions,geom,states,lengths,L)
    diff=model.DiffMLPs.gen_diffusion;net=model.DiffMLPs.net
    xT=torch.randn((len(valid_ix),d),device=ref_latents.device)
    if grad:
        with torch.no_grad():zflat=reverse_chain(diff,net,xT,h.reshape(b*L,-1)[valid_ix],total_k=K,checkpoint_tail=False)
    else:
        with torch.no_grad():zflat=reverse_chain(diff,net,xT,h.reshape(b*L,-1)[valid_ix],total_k=int(diff.num_timesteps),checkpoint_tail=False)
    full=torch.zeros((b*L,d),device=ref_latents.device).index_copy(0,valid_ix,zflat).reshape(b,L,d).detach()
    if outer<=1 or not grad:
        return decode(ae,full,mean,std),full
    # Fixed final-iteration MAR reveal set. Discrete choices are held constant through differentiation.
    keep=torch.zeros((b,L),dtype=torch.bool,device=ref_latents.device)
    schedule=cosine_schedule(torch.tensor(17./18.,device=ref_latents.device))
    for bi in range(b):
        n=int(lengths[bi]);count=max(1,int(torch.round(schedule*lengths[bi]).item()))
        order=torch.randperm(n,device=ref_latents.device);keep[bi,order[:count]]=True
    keep &= ~pad
    xctx=torch.where(keep[...,None],model.mask_latent.expand(b,L,-1),full)
    h2=model.forward(xctx,cond,pad,contact=contact)
    ix=keep.reshape(-1).nonzero(as_tuple=True)[0]
    init=torch.randn((len(ix),d),device=ref_latents.device)
    zsel=reverse_chain(diff,net,init,h2.reshape(b*L,-1)[ix],total_k=K,checkpoint_tail=tail_checkpoint)
    out=full.reshape(b*L,d).index_copy(0,ix,zsel).reshape(b,L,d)
    return decode(ae,out,mean,std),out

def manual_full_sample(model,h,noise):
    diff=model.DiffMLPs.gen_diffusion;x=noise.clone()
    for step in range(int(diff.num_timesteps)-1,-1,-1):
        t=torch.full((len(x),),step,device=x.device,dtype=torch.long)
        x=diff.p_sample(model.DiffMLPs.net,x,t,clip_denoised=False,model_kwargs={'c':h})['sample']
    return x

def batch_native(model,latent,captions,toklen,geom,states):
    return MARDM.forward_loss(model,latent,captions,toklen,return_details=True,geometry=geom,
        contact_states=states,conditioning_demanding_probability=.25)

def one_step_coord(model,ae,details,geom,states,lengths,ref_norm,mean,std):
    clean=details['clean_sequence'];b,L,d=clean.shape;n=details['num_selected'];idx=details['sequence_mask'].reshape(-1).nonzero(as_tuple=True)[0]
    zpred=clean.reshape(-1,d).index_copy(0,idx,details['predicted_tokens'][:n]).reshape(b,L,d)
    pred=decode(ae,zpred,mean,std)
    return coord_stats(pred,ref_norm,geom,states,lengths,mean,std)

def two_call_coord(model,ae,details,geom,states,lengths,ref_norm,mean,std):
    clean=details['clean_sequence'];b,L,d=clean.shape;n=details['num_selected'];idx=details['sequence_mask'].reshape(-1).nonzero(as_tuple=True)[0]
    predtok=model.DiffMLPs.ddim_x0(details['noisy_tokens'][:n],details['token_t'][:n],details['token_cond'][:n],reduced_steps=0)
    zpred=clean.reshape(-1,d).index_copy(0,idx,predtok).reshape(b,L,d)
    return coord_stats(decode(ae,zpred,mean,std),ref_norm,geom,states,lengths,mean,std)

def trainable_grads(loss,model,names,retain=False):
    ps=dict(model.named_parameters());params=[ps[n] for n in names]
    grads=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
    return [torch.zeros_like(p) if g is None else g.detach() for p,g in zip(params,grads)]

def norm(gs):return float(torch.sqrt(sum((g.float().square().sum() for g in gs),torch.tensor(0.,device=gs[0].device))))

def optimizer_state_to_parameters(optimizer):
    # Saved moments may remain on CPU after a map_location='cpu' load.
    for p,state in optimizer.state.items():
        for key,value in list(state.items()):
            if torch.is_tensor(value) and value.device != p.device and key != 'step':
                state[key]=value.to(device=p.device)

def model_set_grads(model,names,gs):
    ps=dict(model.named_parameters())
    for p in ps.values():p.grad=None
    for n,g in zip(names,gs):ps[n].grad=g.clone()

def snapshot(model,ema,opt,names):
    ps=dict(model.named_parameters());ep=dict(ema.named_parameters())
    return ({n:ps[n].detach().clone() for n in names},{n:ep[n].detach().clone() for n in names},copy.deepcopy(opt.state_dict()))

def restore(model,ema,opt,names,snap):
    ps=dict(model.named_parameters());ep=dict(ema.named_parameters())
    with torch.no_grad():
        for n in names:ps[n].copy_(snap[0][n]);ep[n].copy_(snap[1][n])
    opt.load_state_dict(copy.deepcopy(snap[2]))
    optimizer_state_to_parameters(opt)
    for p in ps.values():p.grad=None

def train_batch(args,model,ema,opt,names,ae,p3,mean,std,batch,step,coef):
    captions,motion,frames=batch;device=next(model.parameters()).device
    motion=motion.to(device,dtype=torch.float32);frames=frames.to(device,dtype=torch.long);tl=(frames//4).long()
    with torch.no_grad():latent=ae.encode(motion);txt=model.encode_text(captions);geom,states=p3.sample(motion,frames,txt,mean,std)
    details=batch_native(model,latent,captions,tl,geom,states);native=details['loss']
    closs=None;cstats={};sample_cost=0.
    if args.arm=='B':closs,cstats=one_step_coord(model,ae,details,geom,states,frames,motion,mean,std)
    elif args.arm=='C':
        start=time.time();pred,_=sampled_motion(model,ae,captions,geom,states,tl,details['clean_sequence'],mean,std,args.K,outer=2,grad=True)
        closs,cstats=coord_stats(pred,motion,geom,states,frames,mean,std);sample_cost=time.time()-start
    # Contact-free batches are valid native examples and contribute zero auxiliary loss.
    loss=native+(coef*closs if closs is not None and args.arm in ('B','C') else 0.)
    native_grad_norm=aux_grad_norm=weighted_aux_grad_norm=aux_native_cosine=aux_native_ratio=None
    # Periodically measure the actual component gradients on the live training batch.
    # This is diagnostic only and leaves the combined backward/update unchanged.
    if closs is not None and args.arm in ('B','C') and step%100==0:
        ps=[p for n,p in model.named_parameters() if n in names]
        ng=torch.autograd.grad(native,ps,retain_graph=True,allow_unused=True)
        ag=torch.autograd.grad(closs,ps,retain_graph=True,allow_unused=True)
        ng=[torch.zeros_like(p) if g is None else g for p,g in zip(ps,ng)]
        ag=[torch.zeros_like(p) if g is None else g for p,g in zip(ps,ag)]
        native_grad_norm=float(torch.sqrt(sum(g.float().square().sum() for g in ng)))
        aux_grad_norm=float(torch.sqrt(sum(g.float().square().sum() for g in ag)))
        weighted_aux_grad_norm=coef*aux_grad_norm
        weighted=[coef*g for g in ag]
        aux_native_cosine=float(sum((a.float()*n.float()).sum() for a,n in zip(weighted,ng))/
            (torch.sqrt(sum(a.float().square().sum() for a in weighted))*
             torch.sqrt(sum(n.float().square().sum() for n in ng))+EPS))
        aux_native_ratio=weighted_aux_grad_norm/(native_grad_norm+EPS)
    opt.zero_grad(set_to_none=True);loss.backward()
    ps=[p for n,p in model.named_parameters() if n in names]
    gn=torch.nn.utils.clip_grad_norm_(ps,float('inf'))
    if not torch.isfinite(loss) or not torch.isfinite(gn):raise FloatingPointError(f'nonfinite update {step}')
    opt.step()
    with torch.no_grad():
        for n,p in model.named_parameters():
            if n not in names:continue
            decay=.99 if ('contact_adapter.' in n or '.contact_cross_attn.' in n) else .999
            dict(ema.named_parameters())[n].mul_(decay).add_(p,alpha=1-decay)
    row=dict(arm=args.arm,update=step,native_loss=float(native.detach()),coord_loss=float(closs.detach()) if closs is not None else None,
      weighted_coord=float((coef*closs).detach()) if closs is not None else 0.,coord_coefficient=coef,
      gradient_norm=float(gn),coord_component_ratio=cstats.get('coord'),
      root_energy=cstats.get('stick_root_energy'),relative_energy=cstats.get('stick_relative_energy'),
      world_energy=cstats.get('stick_world_energy'),denominator=cstats.get('denominator'),
      valid_sticking_transitions=cstats.get('valid_sticking_transitions'),sampled_forward_seconds=sample_cost,
      native_grad_norm=native_grad_norm,aux_grad_norm=aux_grad_norm,
      weighted_aux_grad_norm=weighted_aux_grad_norm,weighted_aux_native_grad_ratio=aux_native_ratio,
      weighted_aux_native_cosine=aux_native_cosine,
      batch_size=len(captions),lr=[g['lr'] for g in opt.param_groups],
      batch_sha256=hashlib.sha256(('\n'.join(captions)).encode()+motion.detach().cpu().numpy().tobytes()+frames.detach().cpu().numpy().tobytes()).hexdigest())
    return row

def save_delta(path,model,ema,opt,names,global_step,local_step,history,metadata,order,cursor,gen,rngstates):
    ps=dict(model.named_parameters());ep=dict(ema.named_parameters());payload=dict(step=global_step,campaign_update=local_step,
      raw_contact={n:ps[n].detach().cpu().clone() for n in names},ema_contact={n:ep[n].detach().cpu().clone() for n in names},
      optimizer=opt.state_dict(),optimizer_param_names=names,history=history,metadata=metadata,order=order,cursor=cursor,
      order_rng=gen.get_state(),rng=rngstates)
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(payload,tmp);tmp.replace(path)

def run_train(args,device):
    out=Path(args.output)/args.arm;out.mkdir(parents=True,exist_ok=True)
    seed_all(args.seed,device);model,ema,opt,names,p0=make_model(device,INIT)
    ae,p3,mean,std,meann,stdn=load_frozen(device)
    ds=Text2MotionDataset(meann,stdn,str(DATA/'train.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
    gen=torch.Generator(device='cpu');order=p0['order'];cursor=int(p0['cursor']);gen.set_state(p0['order_rng'])
    hist=[];start=time.time();model.train();ema.eval();local_start=0
    metadata=dict(arm=args.arm,objective={'A':'native MARDM direct-xstart objective only','B':'native objective + normalized persistent-sticking coordination on one-step clean estimate','C':f'native objective + normalized coordination on sampled motion, final K={args.K} reverse DDPM steps differentiated, two MAR passes; prefix detached'}[args.arm],
      initializer=str(INIT),initializer_sha256=sha256_file(INIT),base=str(BASE),base_sha256=sha256_file(BASE),initialization='matched raw P0 trainable deltas with inherited AdamW moments; H2 base retained',
      model_initialization_sha256=state_digest(model,names),ema_initialization_sha256=state_digest(ema,names),ae=str(AE_PATH),ae_sha256=sha256_file(AE_PATH),
      p3=str(P3),p3_sha256=sha256_file(P3),p3_config=str(PCONF),train_split_sha256=sha256_file(DATA/'train.txt'),device=torch.cuda.get_device_name(device),
      trainable_names=names,optimizer='inherited P0 AdamW, betas (0.9,0.99), weight_decay 1e-5, grouped contact/head learning rates 1e-4/1e-5',
      contact_ema=.99,head_ema=.999,coefficient=args.coefficient,K=args.K,conditioning_demanding_probability=.25,
      objective_details='valid same-state sticking transitions only; 20 fps; rotation-aware relative support velocity; reference stabilizer 0.01*reference component energy + 1e-5; epsilon=1e-12')
    (out/'CONFIG.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if args.resume:
        ck=torch.load(args.resume,map_location='cpu',weights_only=False);model.load_state_dict(ck['raw_contact'],strict=False);ema.load_state_dict(ck['ema_contact'],strict=False);opt.load_state_dict(ck['optimizer']);optimizer_state_to_parameters(opt);hist=list(ck['history']);local_start=int(ck['campaign_update']);order=ck['order'];cursor=ck['cursor'];gen.set_state(ck['order_rng']);
    else:
        ck=p0;save_delta(out/'checkpoint_plus0000.pt',model,ema,opt,names,int(ck['step']),0,hist,metadata,order,cursor,gen,ck['rng'])
    milestones={100,300,1000,3000,args.updates}
    while local_start<args.updates:
        step=local_start+1;seed_all(args.seed+step,device)
        if cursor+args.batch_size>len(order):order=torch.randperm(len(ds),generator=gen).tolist();cursor=0
        ids=order[cursor:cursor+args.batch_size];cursor+=args.batch_size
        batch=default_collate([ds[i] for i in ids])
        row=train_batch(args,model,ema,opt,names,ae,p3,mean,std,batch,step,args.coefficient);row['elapsed_seconds']=time.time()-start;hist.append(row)
        if step%10==0:print(json.dumps(row),flush=True)
        if step in milestones:
            snap={'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(device)}
            save_delta(out/f'checkpoint_plus{step:04d}.pt',model,ema,opt,names,int(p0['step'])+step,step,hist,metadata,order,cursor,gen,snap)
            with (out/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(f'SAVED {args.arm} +{step}',flush=True)
        local_start=step
    (out/'completion.json').write_text(json.dumps(dict(status='complete',updates=local_start,seconds=time.time()-start),indent=2)+'\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('preflight','train'),required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--arm',choices=('A','B','C'));ap.add_argument('--output',required=True);ap.add_argument('--seed',type=int,default=2026121601);ap.add_argument('--K',type=int,default=3);ap.add_argument('--coefficient',type=float,default=0.);ap.add_argument('--updates',type=int,default=1000);ap.add_argument('--batch-size',type=int,default=4);ap.add_argument('--resume');args=ap.parse_args()
    device=torch.device(args.device)
    if device.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA device required')
    torch.cuda.set_device(device);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    if args.mode=='train':
        if args.arm is None:raise ValueError('--arm is required for training')
        run_train(args,device)
    else:raise NotImplementedError('Run preflight.py for the reversible implementation gate')
if __name__=='__main__':main()
