#!/usr/bin/env python3
"""P0 frozen model diagnostics: parameter VJPs and conditional DDPM completion risk.
Run from the contact-conditioning-recovery repository checkout, in its working CUDA env.
No optimizer, parameter updates, new native MAR generation, or test split access.
Uses existing validation reference and P3 condition archives; outputs compact CSV/JSON.
"""
import argparse, csv, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()))
from models.AE import AE_models
from models.PhysMARD import PhysMARD, physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric

ROOT=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215')
BASE=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204')
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
COND=BASE/'evaluation_teacher_conditioned_dev256_v3/p3_conditions.npz'
DATA=Path('/disk4/jaehoon/HumanML3D')
P3=Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
AE=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
COEF=2.6145414873273006e-9
FPS=20.; EPS=1e-12

def seed(s):
    torch.manual_seed(s);torch.cuda.manual_seed_all(s)

def mean_mask(x,m):
    if not bool(m.any()):return None
    return x[m].mean()

def vec2(x):return x.square().sum(-1)

def world(ae,z,mean,std):
    d=PhysMARD.decoder_time_major(ae.decode(z.transpose(1,2).contiguous())).float()
    return d,recover_from_ric(d*std[None,None]+mean[None,None],22)

def signals(j,g,s):
    # All examples are cropped to their true valid length (one motion per case).
    n=j.shape[1]; a=j[:, :, [7,8]].transpose(1,2).reshape(2,n,3)
    b=j[:, :, [10,11]].transpose(1,2).reshape(2,n,3)
    pts=support_point_positions(a,b,g.reshape(2,6)).reshape(1,2,n,3,3)
    idx=torch.where(s[:,:,1:]>=5,2,1)[...,None,None].expand(-1,-1,-1,1,3)
    w=(pts[:,:,1:].gather(3,idx).squeeze(3)[...,[0,2]]-pts[:,:,:-1].gather(3,idx).squeeze(3)[...,[0,2]])*FPS
    root=j[:,:,0,[0,2]]; u=torch.diff(root,dim=1)[:,None].expand_as(w)*FPS; v=w-u
    st=(s[:,:,1:]==s[:,:,:-1])&((s[:,:,1:]==1)|(s[:,:,1:]==3)|(s[:,:,1:]==5))
    air=(s[:,:,1:]==0)&(s[:,:,:-1]==0)
    return u,v,w,st,air

def measures(j,g,s,ref):
    u,v,w,st,air=signals(j,g,s);ru,rv,rw,_,_=signals(ref,g,s)
    root=vec2(u[:,0]); relative=vec2(v); R=vec2(w)
    m={'root_energy':root.mean(),'relative_energy':relative.mean(),
       'world_position_mse':vec2(j-ref).mean(),
       'world_velocity_mse':vec2(torch.diff(j-ref,dim=1)*FPS).mean(),
       'root_velocity_mse':vec2(u[:,0]-ru[:,0]).mean(),
       'relative_velocity_mse':vec2(v-rv).mean(),
       'pose_velocity_mse':vec2(torch.diff((j-j[:,:,0:1])-(ref-ref[:,:,0:1]),dim=1)*FPS).mean(),
       'root_path':torch.linalg.vector_norm(u[:,0],dim=-1).sum()/FPS}
    if bool(st.any()):
        e=(vec2(u)+vec2(v))[st].mean(); r=R[st].mean()
        m.update(stick_energy=r,stick_component_energy=e,stick_normalized_risk=r/(e+EPS),
                 stick_root_energy=vec2(u)[st].mean(),stick_relative_energy=relative[st].mean(),
                 stick_cross=(2*(u*v).sum(-1))[st].mean())
    if bool(air.any()):m['air_energy']=R[air].mean()
    return m

def flatten(grads,params):
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1).float() for p,g in zip(params,grads)])

def value(x):return float(x.detach().cpu())
def finite(x):return x if math.isfinite(x) else None

def grad(x,params,retain=True):
    return flatten(torch.autograd.grad(x,params,retain_graph=retain,allow_unused=True),params)

def csvout(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def context(model,clean,caption,g,s,mask):
    b,l,d=clean.shape; pad=torch.zeros((b,l),dtype=torch.bool,device=clean.device)
    x=torch.where(mask[...,None],model.mask_latent.expand(b,l,-1),clean)
    with torch.no_grad(): text=model.encode_text([caption])
    c=model.contact_tokens(g,s,pad)
    h=model.forward(x,text,pad,contact=c)
    ix=mask.reshape(-1).nonzero(as_tuple=True)[0]
    return ix,clean.reshape(-1,d)[ix],h.reshape(b*l,-1)[ix]

def assemble(clean,ix,pred):return clean.reshape(-1,clean.shape[-1]).index_copy(0,ix,pred).reshape_as(clean)

def norms(g):return float(torch.linalg.vector_norm(g))
def cosine(a,b):return float(torch.dot(a,b)/(torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b)).clamp_min(EPS))

def first_order(model,ae,params,clean,ref_j,caption,g,s,mean,std,cal,t,mask_mode,drawseed):
    device=clean.device; l=clean.shape[1]; mask=torch.ones((1,l),device=device,dtype=torch.bool)
    if mask_mode=='partial':mask[:,1::2]=False
    ix,target,h=context(model,clean,caption,g,s,mask)
    tt=torch.full((len(ix),),t,device=device,dtype=torch.long);seed(drawseed)
    native,pred,noisy=model.DiffMLPs(z=h,target=target,t=tt)
    z_one=assemble(clean,ix,pred);d_one,j_one=world(ae,z_one,mean,std)
    # Eq.111 branch uses two-call deterministic estimator, same q draw and hidden context.
    z_two=assemble(clean,ix,model.DiffMLPs.ddim_x0(noisy,tt,h,reduced_steps=0));d_two,j_two=world(ae,z_two,mean,std)
    lens=torch.tensor([j_two.shape[1]],device=device)
    raw=PhysMARD.contact_sticking_residual(j_two,g,s,lens,contact_calibration=cal,return_terms=True)
    sigma=float(model.DiffMLPs.train_diffusion.posterior_variance[max(t,1)])
    parts={k:v.mean()*(COEF/(2*sigma)) for k,v in raw.items()}
    m1=measures(j_one,g,s,ref_j);m2=measures(j_two,g,s,ref_j)
    # Temporal objective is a diagnostic world velocity MSE, NOT the historical calibrated likelihood.
    rec={'native':native,'world_pos':m1['world_position_mse'],'world_vel':m1['world_velocity_mse'],
         'separate_vel':m1['root_velocity_mse']+m1['relative_velocity_mse'],**parts}
    gs={k:grad(v,params) for k,v in rec.items()}
    gs['physics']=gs['height']+gs['pitch']+gs['velocity']
    ng=max(norms(gs['native']),EPS)
    # Norm-match auxiliary directions to a fixed fraction of native gradient for geometric comparisons.
    # This is NOT a proposed training coefficient. Actual weighted Eq.111 norms retained above.
    for k in ('world_pos','world_vel','separate_vel'):
        gs['native_plus_'+k]=gs['native']+gs[k]*(.10*ng/max(norms(gs[k]),EPS))
        gs['native_physics_plus_'+k]=gs['native']+gs['physics']+gs[k]*(.10*ng/max(norms(gs[k]),EPS))
    gs['native_plus_physics']=gs['native']+gs['physics']
    # Parameter-space VJP dot products: exact first-order derivative of each decoded statistic
    # along a unit negative parameter-gradient direction. No optimizer step or parameter changes.
    gnorm={k:norms(v) for k,v in gs.items()}; rows=[]
    for est,metrics in [('one_call',m1),('two_call',m2)]:
        keep=('stick_energy','stick_normalized_risk','stick_component_energy','root_energy','air_energy','root_path','world_velocity_mse','root_velocity_mse','relative_velocity_mse')
        for k in keep:
            if k not in metrics:continue
            mg=grad(metrics[k],params); mn=norms(mg)
            for obj,og in gs.items():
                rows.append(dict(estimate=est,metric=k,objective=obj,metric_value=value(metrics[k]),metric_grad_norm=mn,
                                 objective_grad_norm=gnorm[obj],objective_native_cosine=cosine(og,gs['native']),
                                 direction_derivative=-float(torch.dot(mg,og))/max(gnorm[obj],EPS),
                                 cosine_metric=cosine(mg,og),native_norm=ng))
            del mg
    # Directly capture conflict among physical components, native and reconstruction.
    pair=[]
    keys=list(rec)+['physics']
    for i,k in enumerate(keys):
        for q in keys[i+1:]:pair.append(dict(a=k,b=q,cosine=cosine(gs[k],gs[q]),norm_a=gnorm[k],norm_b=gnorm[q]))
    losses={k:value(v) for k,v in rec.items()}
    return rows,pair,losses

@torch.no_grad()
def conditional_risk(model,ae,clean,caption,g,s,mean,std,t,drawseed,k):
    device=clean.device; mask=torch.ones(clean.shape[:2],device=device,dtype=torch.bool)
    ix,target,h=context(model,clean,caption,g,s,mask);diff=model.DiffMLPs.train_diffusion
    tt=torch.full((len(ix),),t,device=device,dtype=torch.long);seed(drawseed)
    _,pred,noisy=model.DiffMLPs(z=h,target=target,t=tt)
    two=model.DiffMLPs.ddim_x0(noisy,tt,h,reduced_steps=0)
    def uv(p):
        _,j=world(ae,assemble(clean,ix,p),mean,std);u,v,w,st,air=signals(j,g,s);return u[st],v[st],w[st]
    u0,v0,w0=uv(pred);u2,v2,w2=uv(two)
    if not len(w0):return None
    U=[];V=[]
    for i in range(k):
        seed(drawseed+1000+i);x=noisy.clone()
        for step in range(t,-1,-1):
            ts=torch.full((len(ix),),step,device=device,dtype=torch.long)
            x=diff.p_sample(model.DiffMLPs.net,x,ts,clip_denoised=False,model_kwargs={'c':h})['sample']
        u,v,w=uv(x);U.append(u.cpu().double().numpy());V.append(v.cpu().double().numpy())
    U=np.stack(U);V=np.stack(V);W=U+V
    mu=U.mean(0);mv=V.mean(0);du=U-mu;dv=V-mv
    e=lambda a:float(np.mean(np.sum(a*a,axis=-1)))
    risk=e(W);meanrisk=e(mu+mv);vr=e(du);vf=e(dv);cross=float(2*np.mean(np.sum(du*dv,axis=-1)))
    if not np.isclose(risk,meanrisk+vr+vf+cross,rtol=1e-8,atol=1e-10):raise ValueError('covariance identity failed')
    sham=e(U+V);perm=np.mean([e(U+np.roll(V,i,axis=0)) for i in range(1,k)])
    return dict(samples=k,transitions=len(w0),risk=risk,mean_velocity_risk=meanrisk,root_variance=vr,relative_variance=vf,cross_covariance_twice=cross,variance_fraction=(risk-meanrisk)/max(risk,EPS),permuted_risk=float(perm),sham_risk=sham,one_call_risk=value(vec2(w0).mean()),two_call_risk=value(vec2(w2).mean()))

def summary_table(rows,group_keys,metrics):
    groups={};rng=np.random.default_rng(20261215);out=[]
    for r in rows:groups.setdefault(tuple(r[k] for k in group_keys),[]).append(r)
    for key,rs in groups.items():
        for metric in metrics:
            cluster={}
            for r in rs:
                v=r.get(metric)
                if v is not None and math.isfinite(v):cluster.setdefault(r['motion_id'],[]).append(v)
            v=np.array([np.mean(x) for x in cluster.values()]);n=len(v)
            if not n:continue
            ci=np.quantile(v[rng.integers(0,n,(2000,n))].mean(1),[.025,.975]) if n>1 else [np.nan,np.nan]
            out.append(dict(zip(group_keys,key),metric=metric,n=n,mean=float(v.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),negative=int((v<0).sum())))
    return out

@torch.no_grad()
def condition_geometry_probe(model,ae,clean,caption,g,s,mean,std,cal,drawseed):
    # Fixed noisy latent and same full-mask context; geometry effects on residual and
    # conditioning separated. This is a finite perturbation, not a learned Jacobian.
    device=clean.device;l=clean.shape[1];mask=torch.ones((1,l),device=device,dtype=torch.bool)
    ix,target,h=context(model,clean,caption,g,s,mask);tt=torch.full((len(ix),),24,device=device,dtype=torch.long)
    seed(drawseed);_,_,noisy=model.DiffMLPs(z=h,target=target,t=tt)
    def decode(hh):
        return world(ae,assemble(clean,ix,model.DiffMLPs.ddim_x0(noisy,tt,hh,reduced_steps=0)),mean,std)[1]
    baseline=decode(h);n=baseline.shape[1];lens=torch.tensor([n],device=device)
    loss=lambda j,gg:PhysMARD.contact_sticking_residual(j,gg,s,lens,contact_calibration=cal,return_terms=True)
    base=loss(baseline,g);start=n//4;end=3*n//4
    options=[]
    for foot in (0,1):
        for state in (0,1,2):
            edited=s.clone();edited[:,foot,start:end]=state
            options.append((f'foot{foot}_state{state}',g,edited,False))
        for sign in (-1,1):
            gg=g.clone().reshape(1,2,3,2);gg[:,foot,:,1]+=sign*.03
            options.append((f'foot{foot}_normal_offset{sign:+d}',gg.reshape_as(g),s,True))
    results=[]
    for name,gg,ss,geom in options:
        _,_,hh=context(model,clean,caption,gg,ss,mask);j=decode(hh);dr=j-baseline
        drel=(j-j[:,:,0:1])-(baseline-baseline[:,:,0:1]);inside=drel[:,start:end]
        outside=torch.cat((drel[:,:start],drel[:,end:]),1)
        row=dict(intervention=name,changed_frames=int((ss!=s).sum()),root_rms=value(vec2(dr[:,:,0]).mean().sqrt()),
                 left_relative_inside_rms=value(vec2(inside[:,:,[7,10]]).mean().sqrt()),right_relative_inside_rms=value(vec2(inside[:,:,[8,11]]).mean().sqrt()),
                 left_relative_outside_rms=value(vec2(outside[:,:,[7,10]]).mean().sqrt()),right_relative_outside_rms=value(vec2(outside[:,:,[8,11]]).mean().sqrt()))
        fixed=loss(j,g)
        for k in base:row[k+'_fixed_plan_delta']=value(fixed[k]-base[k])
        if geom:
            direct=loss(baseline,gg)
            for k in base:row[k+'_residual_geometry_only_delta']=value(direct[k]-base[k])
        results.append(row)
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='cuda:0');p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/P0_checkpoint_005000.pt');p.add_argument('--variant',choices=['ema','raw'],default='ema');p.add_argument('--n-motions',type=int,default=4);p.add_argument('--mc-motions',type=int,default=4);p.add_argument('--mc-samples',type=int,default=8);p.add_argument('--timesteps',type=int,nargs='+',default=[4,24,44]);p.add_argument('--mode',choices=['all','gradient','risk'],default='all');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);device=torch.device(a.device);torch.cuda.set_device(device);torch.set_num_threads(4);seed(20261215)
    print('Loading fixed P0 model and validation archives',flush=True)
    with np.load(REF,allow_pickle=False) as z:ref={k:z[k] for k in ('normalized_motions','motion_ids','captions','lengths')}
    with np.load(COND,allow_pickle=False) as z:co={k:z[k] for k in ('motion_ids','geometry','contact_states','lengths')}
    if not np.array_equal(ref['motion_ids'],co['motion_ids']) or not np.array_equal(ref['lengths'],co['lengths']):raise ValueError('Reference/condition panel mismatch')
    # Fixed panel rule, choose unique motion identities before seeing results.
    candidates=[];seen=set()
    for i in range(len(ref['motion_ids'])):
        mid=str(ref['motion_ids'][i]).lstrip('M')
        if mid not in seen:candidates.append(i);seen.add(mid)
    count=max(a.n_motions,a.mc_motions)
    if len(candidates)<count:raise ValueError('Insufficient unique source motions')
    ids=[candidates[i] for i in np.linspace(0,len(candidates)-1,count,dtype=int)]
    mean=torch.as_tensor(np.load(DATA/'Mean.npy'),device=device,dtype=torch.float32);std=torch.as_tensor(np.load(DATA/'Std.npy'),device=device,dtype=torch.float32)
    ae=AE_models['AE_Model'](input_width=67);ck=torch.load(AE,map_location='cpu',weights_only=False);ae.load_state_dict(ck['ae'],strict=True);del ck;ae.eval().requires_grad_(False).to(device)
    posterior=P3PosteriorConditioner(str(P3),'configs/physmard_p3_scheme2_adaptation.json',device);cal=posterior.calibration
    model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local',physics_weighting='inverse_variance',physics_mask='full',physics_ddim_steps=0,c_pidm=0.,use_penetration=False)
    base=torch.load(BASE/'runs/t2m/S2-B/model/it003000.tar',map_location='cpu',weights_only=False);state=dict(base['ema_mardm'])
    for key,v in base['mardm'].items():
        if key.startswith(('contact_adapter.state_','contact_adapter.ordered_state_')) or '.contact_cross_attn.' in key:state[key]=v
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);state.update(ck[a.variant+'_contact']);names=set(ck['optimizer_param_names']);step=int(ck['step'])
    bad=model.load_state_dict(state,strict=False);missing=[k for k in bad.missing_keys if not k.startswith('clip_model.') and 'ordered_state_projection.' not in k]
    if missing or bad.unexpected_keys:raise ValueError(f'Checkpoint mismatch: {missing}, {bad.unexpected_keys}')
    del ck,base,state;model.to(device).eval();params=[];param_names=[]
    for name,x in model.named_parameters():
        x.requires_grad_(name in names)
        if name in names:params.append(x);param_names.append(name)
    if set(param_names)!=names:raise ValueError('Trainable parameter identities mismatch')
    manifest=dict(checkpoint=str(a.checkpoint),step=step,variant=a.variant,device=str(device),mode=a.mode,indices=ids,trainable_names=param_names,timesteps=a.timesteps,mc_samples=a.mc_samples,coef=COEF,limitations=['Frozen evaluation-mode, one noise draw per motion and time; not training-mode dropout or actual AdamW response.','Single-call and two-call share a masked context; full-mask two-call is the manuscript proxy. Partial two-call is diagnostic only.','Directions use unit Euclidean parameter-gradient norm; not actual optimizer updates.','Temporal MSE diagnostic not historical calibrated E3 NLL.','Conditional DDPM completions hold outer context fixed; not native MAR generations; no stochastic parameter-gradient reference.','Small descriptive validation panel; no training or test access.'])
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));rows=[];pairs=[];losses=[];risk=[];probes=[];started=time.time()
    for k,i in enumerate(ids):
        n=int(ref['lengths'][i]);n=n//4*4
        motion=torch.as_tensor(ref['normalized_motions'][i:i+1,:n],device=device,dtype=torch.float32);g=torch.as_tensor(co['geometry'][i:i+1],device=device,dtype=torch.float32);s=torch.as_tensor(co['contact_states'][i:i+1,:,:n],device=device,dtype=torch.long);caption=str(ref['captions'][i]);meta=dict(panel_index=i,motion_id=str(ref['motion_ids'][i]),length=n)
        with torch.no_grad():clean=ae.encode(motion).transpose(1,2).contiguous();_,rj=world(ae,clean,mean,std)
        if a.mode in ('all','gradient') and k<a.n_motions:
            for t in a.timesteps:
                for m in ('full','partial'):
                    z=dict(meta,timestep=t,mask=m);print('gradient',z,flush=True)
                    rr,pp,ll=first_order(model,ae,params,clean,rj,caption,g,s,mean,std,cal,t,m,123000+i*100+t)
                    rows.extend(dict(z,**r) for r in rr);pairs.extend(dict(z,**r) for r in pp);losses.append(dict(z,**ll))
                    csvout(a.out/'parameter_response.csv',rows);csvout(a.out/'gradient_cosines.csv',pairs);csvout(a.out/'losses.csv',losses)
        if a.mode in ('all','gradient') and k<min(4,a.n_motions):
            print('geometry and contact sensitivity',i,flush=True)
            probes.extend(dict(meta,**r) for r in condition_geometry_probe(model,ae,clean,caption,g,s,mean,std,cal,123400+i));csvout(a.out/'condition_geometry_probe.csv',probes)
        if a.mode in ('all','risk') and k<a.mc_motions:
            for t in (24,40):
                print('conditional risk',i,t,flush=True);r=conditional_risk(model,ae,clean,caption,g,s,mean,std,t,97300+i*100+t,a.mc_samples)
                if r:risk.append(dict(meta,timestep=t,**r));csvout(a.out/'conditional_risk.csv',risk)
    csvout(a.out/'parameter_response_summary.csv',summary_table(rows,('timestep','mask','estimate','metric','objective'),('direction_derivative','objective_native_cosine','objective_grad_norm','cosine_metric')))
    csvout(a.out/'gradient_cosines_summary.csv',summary_table(pairs,('timestep','mask','a','b'),('cosine','norm_a','norm_b')))
    csvout(a.out/'conditional_risk_summary.csv',summary_table(risk,('timestep',),('risk','mean_velocity_risk','root_variance','relative_variance','cross_covariance_twice','variance_fraction','permuted_risk','one_call_risk','two_call_risk')))
    manifest.update(status='complete',elapsed_seconds=time.time()-started,gradient_records=len(rows),risk_records=len(risk));(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('DONE',a.out,flush=True)

if __name__=='__main__':main()
