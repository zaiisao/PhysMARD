"""Archived pre-authoritative-draft diagnostic; not used by the live training path.

The canonical Scheme 2 path uses models.PhysMARD.PhysMARD and its Eq. (51)
four-coordinate residual for native HumanML3D 67D RIC.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

from models.MARDM import MARDM
from models.foot_contact.source.geometry import FOOT_JOINTS
from models.foot_contact.source.model import support_point_positions, foot_frame
from utils.train_utils import lengths_to_mask
from utils.motion_process import recover_from_ric

PITCH_TARGETS=(0.0,0.0,0.0,0.35,0.35,0.65,0.65)
SUPPORT_BY_STATE=((0,0,0),(1,1,0),(1,1,0),(0,1,0),(0,1,0),(0,0,1),(0,0,1))
STICKING=(1,3,5)

class ContactPairAttention(nn.Module):
    """One independent eight-head cross-attention module with a zero output gate."""
    def __init__(self,width=256,heads=8):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.attention=nn.MultiheadAttention(width,heads,dropout=0.0,batch_first=True)
        self.output=nn.Linear(width,width)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,query,keys,key_padding_mask=None):
        q=self.norm(query)
        attended,_=self.attention(q,keys,keys,key_padding_mask=key_padding_mask,need_weights=False)
        return query+self.output(attended)

class ProfessorContactTokens(nn.Module):
    """Paper token construction: 2 anatomy keys and 2L pooled frame-state keys."""
    def __init__(self,width=256,max_motion_tokens=196):
        super().__init__();self.width=width
        self.geometry_side=nn.Embedding(2,16)
        self.geometry_projection=nn.Linear(22,width)
        self.state_embedding=nn.Embedding(7,32)
        self.state_position_side=nn.Embedding(2*max_motion_tokens,16)
        self.state_projection=nn.Linear(48,width)
    def forward(self,geometry,states,latent_length,valid_latent):
        b=states.shape[0]
        if geometry.shape==(b,12):geometry=geometry.reshape(b,2,6)
        if geometry.shape!=(b,2,6):raise ValueError('geometry must be [B,2,6]')
        if states.dtype!=torch.long or states.shape!=(b,2,4*latent_length):raise ValueError('states must be [B,2,4L]')
        side=torch.arange(2,device=states.device)
        geo=torch.cat((geometry,self.geometry_side(side)[None].expand(b,-1,-1)),dim=-1)
        geo=self.geometry_projection(geo)
        state=self.state_embedding(states).reshape(b,2,latent_length,4,32).mean(3)
        state=state.permute(0,2,1,3).reshape(b,2*latent_length,32)
        position=self.state_position_side(torch.arange(2*latent_length,device=states.device))[None]
        contact=self.state_projection(torch.cat((state,position.expand(b,-1,-1)),dim=-1))
        contact_pad=(~valid_latent).repeat_interleave(2,dim=1)
        return geo,contact,contact_pad

class ProfessorContactMARDM(MARDM):
    """MARDM with separate geometry/contact attention after each inherited block."""
    def __init__(self,*args,**kwargs):
        kwargs['contact_conditioning']=False
        super().__init__(*args,**kwargs)
        if self.latent_dim!=256 or len(self.MARTransformer)!=8:
            raise ValueError('Manuscript initial attention configuration expects 8 blocks of width 256')
        self.condition_token_encoder=ProfessorContactTokens(self.latent_dim)
        self.geometry_attention=nn.ModuleList([ContactPairAttention(self.latent_dim,8) for _ in self.MARTransformer])
        self.contact_attention=nn.ModuleList([ContactPairAttention(self.latent_dim,8) for _ in self.MARTransformer])
    def contact_tokens(self,geometry,contact_states,padding_mask):
        if geometry is None and contact_states is None:return None
        if geometry is None or contact_states is None:raise ValueError('geometry and states must be supplied together')
        return self.condition_token_encoder(geometry,contact_states,padding_mask.shape[1],~padding_mask)
    def forward(self,latents,cond,padding_mask,force_mask=False,mask=None,contact=None):
        cond=self.mask_cond(cond,force_mask=force_mask)
        x=self.position_enc(self.input_process(latents));cond=self.cond_emb(cond)
        if contact is not None:
            geo_keys,state_keys,state_pad=contact
        else:geo_keys=state_keys=state_pad=None
        x=x.permute(1,0,2)
        if mask is not None:
            sort_indices=torch.argsort(mask.to(torch.float),dim=1)
            x=torch.gather(x,1,sort_indices.unsqueeze(-1).expand(-1,-1,x.size(-1)))
            inverse_indices=torch.argsort(sort_indices,dim=1)
            padding_mask=torch.gather(padding_mask,1,sort_indices)
        for i,block in enumerate(self.MARTransformer):
            x=block(x,cond,padding_mask)
            if contact is not None:
                q=x.permute(1,0,2)
                q=self.geometry_attention[i](q,geo_keys)
                q=self.contact_attention[i](q,state_keys,state_pad)
                x=q.permute(1,0,2)
        if mask is not None:x=torch.gather(x,1,inverse_indices.unsqueeze(-1).expand(-1,-1,x.size(-1)))
        return x
    def estimate_clean_latents(self,z0,text,lengths,geometry,states,noise_t,noise,*,decoder,train_mean,train_std,eval_mean,eval_std):
        """Full-mask physics estimate; z0/return are [B,L,D], noise_t is zero based."""
        b,l,d=z0.shape;valid=lengths_to_mask(lengths,l);padding=~valid
        if noise_t.shape!=(b,) or noise.shape!=z0.shape:raise ValueError('physics timestep/noise shape mismatch')
        if torch.any(noise_t<0) or torch.any(noise_t>=50):raise ValueError('timestep must be in [0,49]')
        cond=self.encode_text(text)
        context_in=torch.where(valid[...,None],self.mask_latent.expand(b,l,d),torch.zeros_like(z0))
        contact=self.contact_tokens(geometry,states,padding)
        hidden=self.forward(context_in,cond,padding,contact=contact)
        diffusion=self.DiffMLPs.train_diffusion
        alpha=torch.as_tensor(diffusion.alphas_cumprod,device=z0.device,dtype=z0.dtype)[noise_t]
        zt=alpha[:,None,None].sqrt()*z0+(1-alpha[:,None,None]).sqrt()*noise
        zt=torch.where(valid[...,None],zt,torch.zeros_like(zt))
        tt=noise_t[:,None].expand(b,l).reshape(-1)
        pred=self.DiffMLPs.net(zt.reshape(b*l,d),tt,c=hidden.reshape(b*l,self.latent_dim)).reshape(b,l,d)
        # xstart head is direct-clean-latent prediction: do not reinterpret it as epsilon.
        z0_hat=torch.where(valid[...,None],pred,torch.zeros_like(pred))
        decoded=decoder(z0_hat.permute(0,2,1))
        phys=decoded*train_std[None,None,:]+train_mean[None,None,:]
        eval_norm=(phys-eval_mean[None,None,:])/eval_std[None,None,:]
        joints=recover_from_ric(phys,22)
        residual=eq9_contact_residual_ric(joints,geometry,states,lengths*4)
        sigma_array=torch.as_tensor(diffusion.posterior_variance,device=z0.device,dtype=z0.dtype)
        sigma=sigma_array[noise_t.clamp_min(1)]
        return {'z0_hat':z0_hat,'decoded_eval_normalized':eval_norm[...,:67],'joints':joints,'residual':residual,'sigma':sigma,'context_input':context_in}

def eq9_contact_residual_ric(joints,geometry,states,frame_lengths,*,dt=.05,ground_height=0.,sigma_height=.02,sigma_pitch=.20,sigma_velocity=.15):
    """Archived residual from the superseded draft; not the active Scheme 2 objective."""
    b,t=joints.shape[:2];device=joints.device;dtype=joints.dtype
    valid=torch.arange(t,device=device)[None,None,:]<frame_lengths[:,None,None]
    an=torch.stack((joints[:,:,FOOT_JOINTS['left'][0]],joints[:,:,FOOT_JOINTS['right'][0]]),1)
    toe=torch.stack((joints[:,:,FOOT_JOINTS['left'][1]],joints[:,:,FOOT_JOINTS['right'][1]]),1)
    vfeet=valid.expand(b,2,t);length=torch.linalg.vector_norm(toe-an,dim=-1)
    if torch.any(vfeet&(length<1e-6)):raise ValueError('zero-length valid ankle-to-toe proxy')
    safe_an=torch.where(vfeet[...,None],an,torch.zeros_like(an));unit=torch.zeros_like(safe_an);unit[...,0]=1
    safe_toe=torch.where(vfeet[...,None],toe,safe_an+unit)
    points=support_point_positions(safe_an.reshape(b*2,t,3),safe_toe.reshape(b*2,t,3),geometry.reshape(b*2,6)).reshape(b,2,t,3,3)
    table=torch.as_tensor(SUPPORT_BY_STATE,device=device,dtype=dtype);active=table[states]*valid[...,None]
    h=(((points[...,1]-ground_height)/sigma_height).square()*active).sum((1,2,3))
    pitch=foot_frame(safe_an.reshape(b*2,t,3),safe_toe.reshape(b*2,t,3))[3].reshape(b,2,t)
    targets=torch.as_tensor(PITCH_TARGETS,device=device,dtype=dtype)[states]
    err=torch.atan2(torch.sin(pitch-targets),torch.cos(pitch-targets));pa=(states!=0)&valid
    p=((err/sigma_pitch).square()*pa).sum((1,2))
    horizontal=points[...,(0,2)];vel=torch.zeros_like(horizontal)
    if t>1:vel[:,:,1:]=(horizontal[:,:,1:]-horizontal[:,:,:-1])/dt
    stick=torch.as_tensor(STICKING,device=device,dtype=states.dtype)
    same=(states[:,:,1:]==states[:,:,:-1])&torch.isin(states[:,:,1:],stick)&valid[:,:,1:]&valid[:,:,:-1]
    vgate=torch.zeros_like(active)
    if t>1:vgate[:,:,1:]=table[states[:,:,1:]]*same[...,None]
    v=(vgate[...,None]*(vel/sigma_velocity).square()).sum((1,2,3,4))
    return {'total':h+p+v,'height':h,'pitch':p,'sticking_velocity':v,
            'active_height_points':active.sum((1,2,3)),'active_pitch_frames':pa.sum((1,2)),'active_velocity_points':vgate.sum((1,2,3))}

def combine_objective(native_loss,physics_outputs,c_pidm):
    """Eq. (43), with independent per-sequence physics timesteps/noise supplied by caller."""
    resid=physics_outputs['residual']['total']
    physics=(float(c_pidm)*resid/(2*physics_outputs['sigma'])).mean()
    return native_loss+physics,physics

def sample_physics_draws(z0,*,generator=None):
    """Fresh sequence-level t and independent Gaussian noise for Eq. (39)."""
    b=z0.shape[0]
    t=torch.randint(0,50,(b,),device=z0.device,generator=generator)
    noise=torch.randn(z0.shape,device=z0.device,dtype=z0.dtype,generator=generator)
    return t,noise
