"""Endpoint-only PhysMARD objective with normalized trajectory and B6 likelihoods.

This declares an augmented observation model. It is not an ELBO for the original
motion-only MARDM model and native MAR sampling is not conditional on Y=0.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from models.MARDM import lengths_to_mask, cosine_schedule, get_mask_subset_prob, uniform
from models.endpoint_reconstruction import (compute_ddpm_vlb_terms, recover_from_ric_torch,
    LEFT_ANKLE, LEFT_TOE, RIGHT_ANKLE, RIGHT_TOE, support_point_positions_torch,
    velocity_residual, gaussian_episode_nll)
from models.probabilistic_trajectory import trajectory_nll

class ProbabilisticEndpointObjective(nn.Module):
    """A=VLB, B=VLB+physics, C=VLB+trajectory, D=VLB+trajectory+physics,
    E=intermediate KLs + trajectory/physics observations replacing latent L0.
    """
    def __init__(self,mardm,ae,train_mean,train_std,*,mode='D',alpha=129.76040575127476,
                 beta=92720.4348400563,sigma_vel_sq=8.793241e-7,endpoint_subset_size=8,norm_scale=10240.):
        super().__init__()
        if mode not in 'ABCDE':raise ValueError(mode)
        if alpha<=0 or beta<=0 or sigma_vel_sq<=0:raise ValueError('precisions and variance must be positive')
        self.mardm=mardm;self.ae=ae;self.mode=mode;self.alpha=float(alpha);self.beta=float(beta)
        self.sigma_vel_sq=float(sigma_vel_sq);self.endpoint_subset_size=int(endpoint_subset_size);self.norm_scale=float(norm_scale)
        self.register_buffer('train_mean',train_mean.float());self.register_buffer('train_std',train_std.float())
        self.ae.eval()
        for p in self.ae.parameters():p.requires_grad_(False)

    def forward(self,latents,y,m_lens,*,recorded_motion,supervision=None,t_seq=None,noise_seq=None,timestep_probs=None):
        x=latents.permute(0,2,1);b,l,d=x.shape;dev=x.device;diff=self.mardm.DiffMLPs.train_diffusion;T=diff.num_timesteps
        valid=lengths_to_mask(m_lens,l);target=torch.where(valid[...,None],x,torch.zeros_like(x));inp=target.clone()
        force=False
        if self.mardm.cond_mode=='text':
            with torch.no_grad():cond=self.mardm.encode_text(y)
        elif self.mardm.cond_mode=='action':cond=self.mardm.enc_action(y).to(dev).float()
        else:cond=torch.zeros(b,self.mardm.latent_dim,device=dev);force=True
        # Preserve the current MAR masking and replacement distribution.
        rt=uniform((b,),device=dev);nmask=(l*cosine_schedule(rt)).round().clamp(min=1)
        ranks=torch.rand((b,l),device=dev).argsort(dim=-1);mask=(ranks<nmask[:,None])&valid
        mr=get_mask_subset_prob(mask,.1);inp=torch.where(mr[...,None],torch.randn_like(inp),inp)
        mm=get_mask_subset_prob(mask&~mr,.88);inp=torch.where(mm[...,None],self.mardm.mask_latent.repeat(b,l,1),inp)
        zcond=self.mardm.forward(inp,cond,~valid,force_mask=force)
        if t_seq is None:
            k=min(self.endpoint_subset_size,b)
            if k and k<b:
                order=torch.randperm(b,device=dev);ep=order[:k];inter=order[k:]
                t_seq=torch.empty((b,),dtype=torch.long,device=dev);t_seq[ep]=0;t_seq[inter]=torch.randint(1,T,(b-k,),device=dev)
                mc=torch.empty((b,),dtype=x.dtype,device=dev);mc[ep]=b/k;mc[inter]=(b/(b-k))*(T-1)
            elif k==b:t_seq=torch.zeros((b,),dtype=torch.long,device=dev);mc=torch.ones((b,),dtype=x.dtype,device=dev)
            else:t_seq=torch.randint(0,T,(b,),device=dev);mc=torch.full((b,),float(T),device=dev,dtype=x.dtype)
        elif timestep_probs is None:mc=torch.full((b,),float(T),device=dev,dtype=x.dtype)
        else:mc=1./timestep_probs[t_seq]
        tt=t_seq[:,None].expand(b,l);noise_seq=torch.randn_like(target) if noise_seq is None else noise_seq
        xt=diff.q_sample(target.reshape(b*l,d),tt.reshape(b*l),noise=noise_seq.reshape(b*l,d))
        pred=self.mardm.DiffMLPs.net(xt,tt.reshape(b*l),c=zcond.reshape(b*l,-1)).reshape(b,l,d)
        vlb=compute_ddpm_vlb_terms(diff,target.reshape(b*l,d),xt,pred.reshape(b*l,d),tt.reshape(b*l))
        lt=vlb['L_T'].reshape(b,l);step=vlb['step_nll'].reshape(b,l)
        seq_vlb=((lt+mc[:,None]*step)*mask.float()).sum(dim=1)
        ep=torch.nonzero(t_seq==0,as_tuple=False).flatten();seq_motion=torch.zeros(b,device=dev,dtype=x.dtype);seq_phys=torch.zeros_like(seq_motion)
        if ep.numel():
            if self.mode in 'BCDE':
                coherent=torch.where(mask[...,None],pred,target);coherent=torch.where(valid[...,None],coherent,torch.zeros_like(coherent))
                decoded=self.ae.decode(coherent[ep].permute(0,2,1))*self.train_std+self.train_mean
                joints=recover_from_ric_torch(decoded)
                target_motion=recorded_motion[ep].to(device=dev,dtype=decoded.dtype)*self.train_std+self.train_mean
                target_joints=recover_from_ric_torch(target_motion)
                for loc,bi in enumerate(ep.tolist()):
                    nframes=int(m_lens[bi].item())*4
                    if self.mode in 'CDE':
                        seq_motion[bi]=trajectory_nll(target_joints[loc,:nframes]-joints[loc,:nframes],nframes,self.alpha,self.beta)['nll']
                    if self.mode in 'BDE':
                        if supervision is None or supervision[bi] is None:raise ValueError('B6 supervision required for physical objective')
                        sup=supervision[bi];geom=sup['geom'].to(device=dev,dtype=joints.dtype);j=joints[loc]
                        val=j.new_zeros(())
                        for side,ai,ti,key in [(0,LEFT_ANKLE,LEFT_TOE,'episodes_left'),(1,RIGHT_ANKLE,RIGHT_TOE,'episodes_right')]:
                            pts=support_point_positions_torch(j[None,:,ai],j[None,:,ti],geom[side:side+1]).squeeze(0)
                            for lm,a,e in sup[key]:
                                if e-a>1:
                                    r=velocity_residual(pts[a:e,lm][:,[0,2]])
                                    val=val+gaussian_episode_nll(r,e-a,self.sigma_vel_sq)
                        seq_phys[bi]=val
        if self.mode=='E' and ep.numel():
            # Replace only the latent endpoint L0; retain the prior and every intermediate KL.
            latent_endpoint=(mc[:,None]*step*mask.float()).sum(dim=1)
            seq_vlb=seq_vlb-(t_seq==0).to(seq_vlb.dtype)*latent_endpoint
        obs=(seq_motion if self.mode in 'CDE' else 0.)+(seq_phys if self.mode in 'BDE' else 0.)
        seq_total=seq_vlb+mc*obs
        loss=seq_total.mean()/self.norm_scale
        return loss,{'loss':loss.detach(),'vlb_nats':seq_vlb.mean().detach(),'trajectory_nll':seq_motion.mean().detach(),
                     'physics_nll':seq_phys.mean().detach(),'n_endpoint_seqs':torch.tensor(ep.numel(),device=dev),
                     't_seq':t_seq.detach(),'mask':mask.detach(),'noise_seq':noise_seq.detach(),
                     'endpoint_inverse_probability':mc[ep].detach() if ep.numel() else mc[:0].detach()}
