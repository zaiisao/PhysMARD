#!/usr/bin/env python3
"""Physically valid support-pivot test for B6, P3, Eq. 51, and the frozen AE."""
import argparse, csv, hashlib, json, sys, importlib.util, subprocess, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from torch.distributions import Normal
from models.AE import AE_models
from models.PhysMARD import PhysMARD
from models.foot_contact.manuscript_posterior import ManuscriptContactPosterior
from models.foot_contact.source.geometry import FOOT_JOINTS, load_support_geometry
from models.foot_contact.source.model import FootState, flat_ankle_to_toe_angle, foot_frame, support_point_positions
from utils.motion_process import recover_from_ric

FPS=20.0

def make_schedule(name, geom, length, T, device):
    flat=flat_ankle_to_toe_angle(geom.reshape(1,6))[0]
    gpoints=geom.view(3,2); pad=gpoints[1]; tip=gpoints[2]
    transition=torch.atan(-(tip[1]-pad[1])/(tip[0]-pad[0]))
    t=torch.arange(T,device=device,dtype=torch.float32)
    state=torch.full((T,),1,device=device,dtype=torch.long)
    pivot=torch.ones(T,device=device,dtype=torch.long) # pad index
    theta=torch.full((T,),float(flat),device=device)
    ax=torch.full((T,),-.08,device=device); ay=torch.zeros(T,device=device)
    if name=='flat_stance': pass
    elif name=='heel_lift':
        theta=flat+.48*((t-16).clamp(0,24)/24); state[16:]=3
    elif name=='forefoot_pivot':
        theta=flat+.10+.42*t/(T-1); state[:]=3
    elif name=='toe_pivot':
        theta=transition+.50*t/(T-1); state[:]=5; pivot[:]=2
        # Offset preserves the toe-tip world anchor at the initial pose.
        d=torch.stack((transition.cos(),transition.sin(),transition.new_zeros(())))
        n=torch.stack((-transition.sin(),transition.cos(),transition.new_zeros(())))
        off=length*((tip[0]-pad[0])*d+(tip[1]-pad[1])*n)
        ax+=off[0]; ay+=off[1]
    elif name=='toe_transition_push_off':
        theta[:24]=transition; theta[24:48]=transition+.45*(t[24:48]-24)/23; theta[48:]=theta[47]
        state[:24]=3; state[24:48]=5; state[48:]=0
        pivot[:24]=1; pivot[24:]=2
        d=torch.stack((transition.cos(),transition.sin(),transition.new_zeros(())))
        n=torch.stack((-transition.sin(),transition.cos(),transition.new_zeros(())))
        off=length*((tip[0]-pad[0])*d+(tip[1]-pad[1])*n)
        toe_ax=ax[23]+off[0]; toe_ay=ay[23]+off[1]
        ax[24:]=toe_ax; ay[24:]=toe_ay
        # At toe-to-air transition use the current pad position as a moving air reference.
        th=theta[47]
        d2=torch.stack((th.cos(),th.sin(),th.new_zeros(()))); n2=torch.stack((-th.sin(),th.cos(),th.new_zeros(())))
        pad_from_tip=length*((pad[0]-tip[0])*d2+(pad[1]-tip[1])*n2)
        air_ax=toe_ax+pad_from_tip[0]; air_ay=toe_ay+pad_from_tip[1]
        ax[48:]=air_ax; ay[48:]=air_ay+torch.linspace(0,.12,T-48,device=device)
        pivot[48:]=1
    else: raise KeyError(name)
    states=torch.stack((state,torch.full_like(state,1)))
    return theta,pivot,ax,ay,states

def skeleton(theta,pivot,ax,ay,geom,length,T,device,geom_right=None,length_right=None):
    th=theta
    d=torch.stack((th.cos(),th.sin(),torch.zeros_like(th)),-1)
    n=torch.stack((-th.sin(),th.cos(),torch.zeros_like(th)),-1)
    coeff=geom.view(3,2)[pivot]
    anchor=torch.stack((ax,ay,torch.full_like(th,-.11)),-1)
    ank=anchor-length*(coeff[:,:1]*d+coeff[:,1:]*n); toe=ank+length*d
    # Other foot is flat, pad-supported, and stationary.
    gR=geom if geom_right is None else geom_right
    length_right=length if length_right is None else length_right
    fr=flat_ankle_to_toe_angle(gR[None])[0]
    dr=torch.stack((fr.cos(),fr.sin(),fr.new_zeros(())))
    nr=torch.stack((-fr.sin(),fr.cos(),fr.new_zeros(())))
    cr=gR.view(3,2)[1]
    ar=torch.tensor([.18,0.,.11],device=device).expand(T,3)
    ankR=ar-length_right*(cr[0]*dr+cr[1]*nr); toeR=ankR+length_right*dr
    j=torch.zeros(T,22,3,device=device); j[:,0]=torch.tensor([0.,.95,0.],device=device)
    fixed={3:(0,1.08,0),6:(0,1.28,0),9:(0,1.48,0),12:(0,1.66,0),15:(0,1.79,0),
      13:(.10,1.62,0),16:(.21,1.48,0),18:(.30,1.32,0),20:(.35,1.18,0),
      14:(-.10,1.62,0),17:(-.21,1.48,0),19:(-.30,1.32,0),21:(-.35,1.18,0)}
    for k,v in fixed.items(): j[:,k]=torch.tensor(v,device=device)
    hips=[torch.tensor([-.10,.88,-.11],device=device).expand(T,3),torch.tensor([.10,.88,.11],device=device).expand(T,3)]
    ankles=[ank,ankR]
    def knee(h,a,sign=1.):
        v=a[:,:2]-h[:,:2]; dist=torch.linalg.vector_norm(v,dim=-1).clamp_min(1e-6)
        hh=(.45**2-(dist/2)**2).clamp_min(1e-8).sqrt(); p=torch.stack((-v[:,1],v[:,0]),-1)/dist[:,None]
        xy=(h[:,:2]+a[:,:2])/2+sign*hh[:,None]*p
        return torch.cat((xy, h[:,2:3]),-1)
    j[:,1],j[:,2]=hips; j[:,4]=knee(hips[0],ank); j[:,5]=knee(hips[1],ankR)
    j[:,7],j[:,10]=ank,toe; j[:,8],j[:,11]=ankR,toeR
    return j

def ric_encode(j):
    T=len(j); x=torch.zeros(T,67,device=j.device); root=j[:,0]
    if T>1: x[:-1,1:3]=root[1:,[0,2]]-root[:-1,[0,2]]
    x[:,3]=root[:,1]; q=j[:,1:].clone(); q[...,0]-=root[:,None,0]; q[...,2]-=root[:,None,2]; x[:,4:]=q.reshape(T,63)
    return x

def selected_edge(edge,states,lengths):
    b,t=states.shape; bi=torch.arange(b,device=states.device)[:,None]; ti=torch.arange(t-1,device=states.device)[None,:]
    val=edge[bi,ti,states[:,:-1],states[:,1:]]
    return val*(ti+1<lengths[:,None])

def terms(model,kind,ank,toe,geom,states,lengths):
    if kind=='B6':
        fr,ed=model.emission(ank,toe,geom,lengths); em=model.emission
        p=support_point_positions(ank,toe,geom); ids=em.support_point[states]
        chosen=p.gather(2,ids[...,None,None].expand(-1,-1,1,3)).squeeze(2); h=chosen[...,1]
        air=states==0; sc=em
        floor=sc.floor_height.to(device=ank.device,dtype=ank.dtype)
        hlog=torch.where(air,Normal(floor+sc.air_mean,torch.nn.functional.softplus(sc.raw_air_sd)).log_prob(h),Normal(floor,torch.nn.functional.softplus(sc.raw_contact_sd)).log_prob(h))
        _,_,_,pitch=foot_frame(ank,toe); pitch=pitch.squeeze(-1); flat=(states==1)|(states==2); target=flat_ankle_to_toe_angle(geom)
        plog=torch.where(flat,Normal(target[:,None],torch.nn.functional.softplus(sc.raw_flat_pitch_sd)).log_prob(pitch),Normal(sc.pitch_mean,torch.nn.functional.softplus(sc.raw_pitch_sd)).log_prob(pitch))
        support=ids
    else:
        fr,ed=model.compatibility(ank,toe,geom,lengths); p=support_point_positions(ank,toe,geom)
        support=torch.where(states>=5,2,1); chosen=p.gather(2,support[...,None,None].expand(-1,-1,1,3)).squeeze(2); h=chosen[...,1]
        air=states==0; sc=model.scales()
        hlog=torch.where(air,Normal(sc['air_height_mean'],sc['air_height_sd']).log_prob(h),Normal(0.,sc['contact_height_sd']).log_prob(h))
        _,_,_,pitch=foot_frame(ank,toe); pitch=pitch.squeeze(-1); flat=(states==1)|(states==2); target=flat_ankle_to_toe_angle(geom)
        plog=torch.where(flat,Normal(target[:,None],sc['flat_pitch_sd']).log_prob(pitch),Normal(sc['other_pitch_mean'],sc['other_pitch_sd']).log_prob(pitch))
    valid=torch.arange(fr.shape[1],device=fr.device)[None]<lengths[:,None]
    fr_pick=fr.gather(-1,states[...,None]).squeeze(-1)
    parity=(fr_pick-(hlog+plog)*valid).abs().max()
    return {'height':-(hlog*valid).sum(1),'pitch':-(plog*valid).sum(1),'velocity':-selected_edge(ed,states,lengths).sum(1),
            'factor_parity':parity,'support':support}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/synthetic_support_pivots'); ap.add_argument('--frames',type=int,default=64); a=ap.parse_args()
    dev=torch.device(a.device)
    if dev.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('requested CUDA is unavailable')
    if dev.type=='cuda': torch.cuda.set_device(dev)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); dat=Path('/disk4/jaehoon/HumanML3D')
    mn=torch.tensor(np.load(dat/'Mean.npy').astype('float32'),device=dev); sd=torch.tensor(np.load(dat/'Std.npy').astype('float32'),device=dev)
    support=load_support_geometry(); gm=torch.tensor(np.stack([support[s]['mean'] for s in ('left','right')]).astype('float32'),device=dev)
    L=float(support['left']['length_m']); LR=float(support['right']['length_m']); T=a.frames; names=['flat_stance','heel_lift','forefoot_pivot','toe_pivot','toe_transition_push_off']
    ckpt_ae=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False)
    ae=AE_models['AE_Model'](input_width=67).to(dev); ae.load_state_dict(ckpt_ae['ae'],strict=True); ae.eval().requires_grad_(False)
    b6path=Path('/disk4/jaehoon/MARDM/analysis/joint_contact_physics/checkpoints/best.pt')
    # This checkpoint predates the current five-feature loader. Load the exact historical
    # nine-feature implementation from its recorded source commit without changing repo code.
    b6_source_commit='b87b2bdf6af961ac8eec5ed476af36d4842dc161'
    legacy_dir=Path(tempfile.mkdtemp(prefix='physmard_legacy_b6_'))
    for rel in ('models/foot_contact_vae/source/model.py','models/foot_contact_vae/source/geometry.py','models/foot_contact_vae/source/support_geometry.json'):
        dest=legacy_dir/Path(rel).name
        dest.write_bytes(subprocess.check_output(['git','show',f'{b6_source_commit}:{rel}']))
    sys.path.insert(0,str(legacy_dir))
    spec=importlib.util.spec_from_file_location('physmard_legacy_b6_model',legacy_dir/'model.py')
    legacy=importlib.util.module_from_spec(spec); spec.loader.exec_module(legacy)
    b6state=torch.load(b6path,map_location='cpu',weights_only=True)
    b6=legacy.StructuredFootVAE(context_dim=4,geometry=support,hidden=64,
        init_air_mean=float(b6state['emission.air_mean']),init_pitch_mean=float(b6state['emission.pitch_mean']),
        fixed_floor_height=float(b6state['emission.floor_height'])).to(dev)
    incompatible=b6.load_state_dict(b6state,strict=False)
    if incompatible.missing_keys or set(incompatible.unexpected_keys)!={'geometry_prior_cholesky','encoder_input_mean','encoder_input_sd'}:
        raise RuntimeError(f'Unexpected historical B6 checkpoint schema: {incompatible}')
    b6.eval().requires_grad_(False)
    expected_support=torch.tensor([1,1,1,1,1,2,2],device=dev)
    if not torch.equal(b6.emission.support_point,expected_support):
        raise AssertionError(f'Historical B6 state/support mapping differs: {b6.emission.support_point.tolist()}')
    p3path=Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
    ps=torch.load(p3path,map_location='cpu',weights_only=True)['state_dict']
    p3=ManuscriptContactPosterior(ps['geometry_encoder.feature_mean'],ps['geometry_encoder.feature_sd'],gm.cpu(),torch.tensor([support[s]['covariance'] for s in ('left','right')])).to(dev)
    p3.load_state_dict(ps,strict=True); p3.eval().requires_grad_(False)
    calibration={k:float(v.detach().cpu()) for k,v in p3.scales().items()}
    joint_list=[]; state_list=[]; theta_list=[]; pivot_list=[]; ax_list=[]; ay_list=[]; ric_list=[]
    for n in names:
        theta,pivot,ax,ay,states=make_schedule(n,gm[0],L,T,dev); j=skeleton(theta,pivot,ax,ay,gm[0],L,T,dev,gm[1],LR); ric=ric_encode(j)
        recovered=recover_from_ric(ric[None],22)[0]
        if float((recovered-j).abs().max())>2e-5: raise AssertionError('RIC encode/recover parity failed')
        joint_list.append(j); state_list.append(states)
        theta_list.append(theta); pivot_list.append(pivot); ax_list.append(ax); ay_list.append(ay); ric_list.append(ric)
    joints=torch.stack(joint_list); states=torch.stack(state_list); theta0=torch.stack(theta_list); pivots=torch.stack(pivot_list); axs=torch.stack(ax_list); ays=torch.stack(ay_list); ric=torch.stack(ric_list)
    B=len(names); lens=torch.full((B,),T,device=dev,dtype=torch.long); lens2=lens.repeat_interleave(2)
    ai=[FOOT_JOINTS[s][0] for s in ('left','right')]; ti=[FOOT_JOINTS[s][1] for s in ('left','right')]
    geomfeet=gm[None].expand(B,-1,-1).reshape(B*2,6); st=states.reshape(B*2,T)
    ae_in=(ric-mn[None,None])/sd[None,None]; z=ae.encode(ae_in).detach(); ae_norm=ae.decode(z).float(); ae_phys=ae_norm*sd[None,None]+mn[None,None]; ae_j=recover_from_ric(ae_phys,22)
    rows=[]; gradrows=[]; max_ric=0.
    for src,jbatch in [('synthetic',joints),('frozen_ae_roundtrip',ae_j)]:
        ankle=jbatch[:,:,ai].permute(0,2,1,3).reshape(B*2,T,3); toe=jbatch[:,:,ti].permute(0,2,1,3).reshape(B*2,T,3)
        for kind,model in [('B6',b6),('P3',p3)]:
            c=terms(model,kind,ankle,toe,geomfeet,st,lens2)
            if float(c['factor_parity'].detach().cpu()) > 2e-5:
                raise AssertionError(f'{kind} component factors do not match the model emission: {float(c["factor_parity"])}')
            eq=PhysMARD.contact_sticking_residual(jbatch,gm.reshape(1,12).expand(B,-1),states,lens,contact_calibration=calibration,return_terms=True)
            p=support_point_positions(ankle,toe,geomfeet); ids=c['support']; chosen=p.gather(2,ids[...,None,None].expand(-1,-1,1,3)).squeeze(2)
            vel=torch.linalg.vector_norm((chosen[:,1:,(0,2)]-chosen[:,:-1,(0,2)])*FPS,dim=-1)
            for i,name in enumerate(names):
                for f,foot in enumerate(('left','right')):
                    k=i*2+f; ss=st[k]; mask=(ss[1:]==ss[:-1])&torch.isin(ss[1:],torch.tensor([1,3,5],device=dev))
                    rows.append(dict(case=name,source=src,model=kind,foot=foot,
                        selected_support_speed_m_s=float(vel[k][mask].mean().detach().cpu()) if mask.any() else np.nan,
                        height_nll_nats=float(c['height'][k].detach().cpu()),pitch_nll_nats=float(c['pitch'][k].detach().cpu()),
                        velocity_nll_nats=float(c['velocity'][k].detach().cpu()),
                        Eq51_height=float(eq['height'][i].detach().cpu()),Eq51_pitch=float(eq['pitch'][i].detach().cpu()),Eq51_velocity=float(eq['velocity'][i].detach().cpu()),
                        factor_parity_max=float(c['factor_parity'].detach().cpu()),
                        max_support_speed_m_s=float(vel[k][mask].max().detach().cpu()) if mask.any() else np.nan,
                        state_changes=int((ss[1:]!=ss[:-1]).sum().cpu())))
            if src=='synthetic':
                theta=theta0.detach().clone().requires_grad_(True); rebuilt=[]
                for i in range(B): rebuilt.append(skeleton(theta[i],pivots[i],axs[i],ays[i],gm[0],L,T,dev,gm[1],LR))
                jvar=torch.stack(rebuilt); av=jvar[:,:,ai].permute(0,2,1,3).reshape(B*2,T,3); tv=jvar[:,:,ti].permute(0,2,1,3).reshape(B*2,T,3)
                for obj in ('height','pitch','velocity'):
                    cv=terms(model,kind,av,tv,geomfeet,st,lens2)[obj].reshape(B,2).sum(1)
                    gg=torch.autograd.grad(cv.sum(),theta,retain_graph=True)[0]
                    for i,name in enumerate(names):
                        rotation_direction=theta[i]-theta[i,0]
                        denominator=gg[i].norm()*rotation_direction.norm()
                        rotation_alignment=float(((gg[i]*rotation_direction).sum()/denominator.clamp_min(1e-12)).detach().cpu()) if denominator>0 else 0.0
                        directional_derivative=float((gg[i]*rotation_direction).sum().detach().cpu())
                        gradrows.append(dict(case=name,source=src,model=kind,objective=obj,
                        grad_l2=float(gg[i].norm().detach().cpu()),grad_mean_abs=float(gg[i].abs().mean().detach().cpu()),
                        grad_signed_sum=float(gg[i].sum().detach().cpu()),rotation_directional_derivative=directional_derivative,
                        grad_alignment_with_rotation=rotation_alignment,grad_finite=bool(torch.isfinite(gg[i]).all().cpu())))
    # Test live frozen-AE gradient through the actual decoder for every learned measurement component and Eq.51.
    zvar=z.detach().clone().requires_grad_(True); dec=ae.decode(zvar).float()*sd[None,None]+mn[None,None]; dj=recover_from_ric(dec,22)
    da=dj[:,:,ai].permute(0,2,1,3).reshape(B*2,T,3); dt=dj[:,:,ti].permute(0,2,1,3).reshape(B*2,T,3)
    for kind,model in [('B6',b6),('P3',p3)]:
        c=terms(model,kind,da,dt,geomfeet,st,lens2)
        for obj in ('height','pitch','velocity'):
            val=c[obj].sum(); g=torch.autograd.grad(val,zvar,retain_graph=True)[0]
            for i,name in enumerate(names): gradrows.append(dict(case=name,source='ae_latent',model=kind,objective=obj,
                grad_l2=float(g[i].norm().detach().cpu()),grad_mean_abs=float(g[i].abs().mean().detach().cpu()),grad_finite=bool(torch.isfinite(g[i]).all().cpu())))
    eq=PhysMARD.contact_sticking_residual(dj,gm.reshape(1,12).expand(B,-1),states,lens,contact_calibration=calibration)
    geq=torch.autograd.grad(eq.sum(),zvar)[0]
    for i,name in enumerate(names): gradrows.append(dict(case=name,source='ae_latent',model='Eq51',objective='all',grad_l2=float(geq[i].norm().cpu()),grad_mean_abs=float(geq[i].abs().mean().cpu()),grad_finite=bool(torch.isfinite(geq[i]).all().cpu())))
    def write(name,rr):
        with (out/name).open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    write('components.csv',rows);write('gradients.csv',gradrows)
    np.savez_compressed(out/'synthetic_motions.npz',joints_world=joints.cpu().numpy().astype('float32'),ric_physical=ric.cpu().numpy().astype('float32'),states=states.cpu().numpy().astype('int16'),
        ae_latents=z.detach().cpu().numpy().astype('float32'),ae_reconstruction_physical=ae_phys.cpu().numpy().astype('float32'),ae_reconstruction_joints=ae_j.cpu().numpy().astype('float32'),lengths=lens.cpu().numpy(),case_names=np.array(names))
    # Point-stationarity is verified independently of the likelihood implementation.
    checks={}
    for i,name in enumerate(names):
        j=joints[i:i+1]; an=j[:,:,ai[0]]; to=j[:,:,ti[0]]; p=support_point_positions(an,to,gm[0:1])[0]
        sid=torch.where(states[i,0]>=5,2,1); stick=(states[i,0,1:]==states[i,0,:-1])&torch.isin(states[i,0,1:],torch.tensor([1,3,5],device=dev))
        selected_t=p[1:].gather(1,sid[1:,None,None].expand(-1,1,3)).squeeze(1)
        selected_prev=p[:-1].gather(1,sid[1:,None,None].expand(-1,1,3)).squeeze(1)
        horiz=torch.linalg.vector_norm(selected_t[:,(0,2)]-selected_prev[:,(0,2)],dim=-1)
        checks[name]={'sticking_edges':int(stick.sum().cpu()),'max_selected_support_horizontal_step_m':float(horiz[stick].max().cpu()) if stick.any() else None,
            'max_selected_support_horizontal_speed_m_s':float((horiz[stick]*FPS).max().cpu()) if stick.any() else None,
            'ankle_excursion_from_start_m':float(torch.linalg.vector_norm(j[0,:,ai[0]]-j[0,0,ai[0]],dim=-1).max().cpu()),
            'toe_joint_excursion_from_start_m':float(torch.linalg.vector_norm(j[0,:,ti[0]]-j[0,0,ti[0]],dim=-1).max().cpu())}
        if checks[name]['max_selected_support_horizontal_speed_m_s'] is not None and checks[name]['max_selected_support_horizontal_speed_m_s']>2e-5:
            raise AssertionError(f'{name}: designed support point is not stationary')
        if name in ('heel_lift','forefoot_pivot','toe_pivot') and checks[name]['ankle_excursion_from_start_m']<0.02:
            raise AssertionError(f'{name}: rotation did not move the non-support ankle landmark')
    manifest={'device':str(dev),'gpu':torch.cuda.get_device_name(dev) if dev.type=='cuda' else None,'frames':T,'fps':FPS,'joint_shape':list(joints.shape),
      'latent_shape':list(z.shape),'normalization':'AE input normalized by Mean.npy and Std.npy; AE output denormalized once before recover_from_ric',
      'b6_source_commit':b6_source_commit,'checkpoints':{'AE':'/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar','B6':str(b6path),'P3':str(p3path)},
      'checkpoint_sha256':{'AE':hashlib.sha256(Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar').read_bytes()).hexdigest(),
        'B6':hashlib.sha256(b6path.read_bytes()).hexdigest(),'P3':hashlib.sha256(p3path.read_bytes()).hexdigest()},
      'state_order':['airborne','flat_sticking','flat_sliding','forefoot_sticking','forefoot_sliding','toe_tip_sticking','toe_tip_sliding'],
      'support_selection':'states 0-4 select pad index 1; states 5-6 select toe-tip index 2',
      'known_geometry':gm.cpu().tolist(),'p3_calibration':calibration,'stationarity_checks':checks,
      'limitation':'Synthetic two-link IK trajectories test support-point/loss semantics, not full human realism; AE effects use fixed known geometry/states and do not re-infer contact.',
      'interpretation':'The fixed support velocity factor is tested separately from state-dependent pitch. A stationary anatomical support point can coexist with ankle/toe motion during pivots; pitch penalties therefore must be interpreted separately.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':'complete','output':str(out),'gpu':manifest['gpu'],'stationarity':checks},indent=2),flush=True)

if __name__=='__main__': main()
