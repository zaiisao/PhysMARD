#!/usr/bin/env python3
"""Offline matrix-free decoder projection and temporally faithful teachers.

This is a diagnostic, not a training recipe. It runs on recorded AE outputs
from the fixed 32-motion panel, solves small latent-space damped least-squares
systems with JVP/VJP products, and saves paired per-motion measures.
"""
import argparse,csv,json,sys,copy
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch,recover_from_ric_root_detached,sticking_velocity_nll
from experiments.arm_e_correction_transfer import run_coordinate_transfer as coord
from models.foot_contact.inference import load_model as load_b6_model

FOOT=[7,8,10,11]
OTHER=[i for i in range(22) if i not in [0,*FOOT]]
FPS=20.

def getj(ae,z,mu,sd,n):
    x=ae.decode(z)[0,:n]*sd+mu
    return recover_from_ric_torch(x),x

def speed(j,sup,n):
    return coord.contact_speed(j,sup,n)

def cg_solve(A,b,iters=18,tol=1e-5):
    x=torch.zeros_like(b);r=b-A(x);p=r.clone();rr=torch.dot(r.flatten(),r.flatten())
    start=float(rr.sqrt().detach())+1e-30
    for _ in range(iters):
        ap=A(p);den=torch.dot(p.flatten(),ap.flatten()).clamp_min(1e-30)
        alpha=rr/den;x=x+alpha*p;r=r-alpha*ap;rr_new=torch.dot(r.flatten(),r.flatten())
        if float(rr_new.sqrt().detach()) <= tol*start:break
        p=r+(rr_new/rr.clamp_min(1e-30))*p;rr=rr_new
    return x,float((A(x)-b).norm().detach()/(b.norm().detach()+1e-12))

def fd_check(fn_double,z,direction):
    # Compare the local derivative in float64 so small decoder outputs are not
    # overwhelmed by float32 subtraction noise.
    zd=z.double();vd=direction.double()/(direction.double().norm()+1e-30)
    _,jvp=torch.func.jvp(fn_double,(zd,),(vd,));vals=[]
    for eps in (1e-2,1e-3,1e-4):
        with torch.no_grad():fd=(fn_double(zd+eps*vd)-fn_double(zd-eps*vd))/(2*eps)
        vals.append(float((fd-jvp).norm()/(jvp.norm()+1e-12)))
    return vals

def output_weights(like,alpha,beta):
    w=like.new_ones(like.shape);w[:,0,:]=alpha;w[:,OTHER,:]=beta
    return w

def compute_projection(fn,fn_double,z,delta_x,weights,gamma=.01,iters=18):
    # Matrix-free normal equation: (J'WJ + gamma I) dz = J'W delta_x.
    zvar=z.detach().requires_grad_(True);x=fn(zvar)
    _,rhs=torch.autograd.functional.vjp(fn,zvar,v=weights*delta_x,create_graph=False,strict=False)
    rhs=rhs.detach()
    def A(v):
        _,jv=torch.autograd.functional.jvp(fn,z.detach(),v,create_graph=False,strict=False)
        q=torch.autograd.grad(x,zvar,grad_outputs=weights*jv,retain_graph=True)[0]
        return q.detach()+gamma*v
    dz,residual=cg_solve(A,rhs,iters=iters)
    _,jv=torch.autograd.functional.jvp(fn,z.detach(),dz,create_graph=False,strict=False)
    fd=fd_check(fn_double,z.detach(),dz)
    return dz,jv,residual,fd

def target_scale(z,dz,fn,ae,mu,sd,n,sup,base_speed,fraction,max_rms=.005):
    if not np.isfinite(base_speed) or float(base_speed)<=1e-10:return z,0.,float('nan'),False
    desired=base_speed*(1-fraction)
    rms=float(dz.square().mean().sqrt().detach())
    dz=dz*min(1.,max_rms/max(rms,1e-30))
    # Search small scales first. A correction direction that leaves the local
    # regime is never accepted just because its endpoint improves the metric.
    scales=[0.]+[2.**(-k) for k in range(1,15)]
    samples=[]
    with torch.no_grad():
        for scale in scales:
            j,_=getj(ae,z+scale*dz,mu,sd,n);samples.append(float(speed(j,sup,n)))
    # Pick the first crossing on an improving local branch, then bisect it.
    crossing=next((k for k in range(1,len(scales)) if np.isfinite(samples[k]) and samples[k]<=desired and samples[k-1]>desired),None)
    if crossing is None:
        best=min(range(1,len(scales)),key=lambda k:samples[k] if np.isfinite(samples[k]) else float('inf'))
        return z+scales[best]*dz,scales[best]*min(1.,max_rms/max(rms,1e-30)),samples[best],False
    lo,hi=scales[crossing-1],scales[crossing]
    for _ in range(16):
        mid=(lo+hi)/2
        with torch.no_grad():jm,_=getj(ae,z+mid*dz,mu,sd,n);sm=float(speed(jm,sup,n))
        if np.isfinite(sm) and sm<=desired:hi=mid
        else:lo=mid
    with torch.no_grad():j,_=getj(ae,z+hi*dz,mu,sd,n);s=float(speed(j,sup,n))
    return z+hi*dz,hi*min(1.,max_rms/max(rms,1e-30)),s,True

def measure(j,j0,teacher,sup,n,z,z0):
    feet=torch.as_tensor(FOOT,device=j.device);other=torch.as_tensor(OTHER,device=j.device)
    diff=torch.diff(j,dim=0)*FPS;diff0=torch.diff(j0,dim=0)*FPS;difft=torch.diff(teacher,dim=0)*FPS
    root=float((j[:,0]-j0[:,0]).square().sum(-1).mean().sqrt())
    foot=float((j[:,feet]-j0[:,feet]).square().mean().sqrt())
    othermove=float((j[:,other]-j0[:,other]).square().mean().sqrt())
    target_delta=teacher[:,feet]-j0[:,feet]
    out_delta=j[:,feet]-j0[:,feet]
    alignment=float((target_delta.flatten()@out_delta.flatten()/(target_delta.norm()*out_delta.norm()+1e-12)))
    vtarget=difft[:,feet]-diff0[:,feet];vout=diff[:,feet]-diff0[:,feet]
    valign=float((vtarget.flatten()@vout.flatten()/(vtarget.norm()*vout.norm()+1e-12)))
    bones=[(0,1),(0,2),(1,4),(4,7),(7,10),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),(9,12),(12,15),(9,14),(14,17),(17,19),(19,21),(9,13),(13,16),(16,18),(18,20)]
    b0=torch.stack([torch.linalg.vector_norm(j0[:,a]-j0[:,b],dim=-1) for a,b in bones],-1)
    b=torch.stack([torch.linalg.vector_norm(j[:,a]-j[:,b],dim=-1) for a,b in bones],-1)
    pen=float(torch.relu(-j[:,FOOT,1]).mean())
    return {'fixed_contact_speed_m_s':float(speed(j,sup,n)),'root_displacement_rmse_m':root,'foot_displacement_rmse_m':foot,'other_displacement_rmse_m':othermove,'root_to_foot_displacement_ratio':root/(foot+1e-12),'position_correction_cosine':alignment,'foot_velocity_correction_cosine':valign,'foot_velocity_change_rms_m_s':float(vout.square().mean().sqrt()),'bone_length_change_rms_m':float((b-b0).square().mean().sqrt()),'bone_length_change_max_m':float((b-b0).abs().max()),'foot_penetration_proxy_m':pen,'latent_delta_rms':float((z-z0).square().mean().sqrt())}

def teacher_opt(ae,zinit,z0,j0,jtarget,mu,sd,n,sup,kind,steps=35):
    z=torch.nn.Parameter(zinit.detach().clone());opt=torch.optim.Adam([z],lr=.003)
    feet=torch.as_tensor(FOOT,device=z.device);other=torch.as_tensor(OTHER,device=z.device)
    # Normalize each term by the requested correction scale, avoiding direct
    # comparisons between metres, metres/second, and latent units.
    pscale=(jtarget[:,feet]-j0[:,feet]).square().mean().sqrt().clamp_min(1e-4)
    vtarget=torch.diff(jtarget[:,feet],dim=0)*FPS;vbase=torch.diff(j0[:,feet],dim=0)*FPS
    vscale=(vtarget-vbase).square().mean().sqrt().clamp_min(1e-4)
    zscale=z0.square().mean().sqrt().clamp_min(1e-4)
    init=zinit.detach().clone()
    trust=.005
    for _ in range(steps):
        opt.zero_grad(set_to_none=True);j,_=getj(ae,z,mu,sd,n)
        lp=((j[:,feet]-jtarget[:,feet])/pscale).square().mean()
        loss=lp
        if kind in ('position_velocity','preserve'):
            vv=torch.diff(j[:,feet],dim=0)*FPS
            loss=loss+((vv-vtarget)/vscale).square().mean()
        if kind=='preserve':
            loss=loss+10*((j[:,0]-j0[:,0]).square().mean()/pscale.square())
            loss=loss+10*((j[:,other]-j0[:,other]).square().mean()/pscale.square())
        loss=loss+.01*((z-z0).square().mean()/zscale.square())
        loss.backward();opt.step()
        with torch.no_grad():
            delta=z-init;rms=delta.square().mean().sqrt()
            if float(rms)>trust:z.copy_(init+delta*(trust/float(rms)))
    return z.detach()

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/coordinate_transfer/coordinate_transfer_arrays.npz'));p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:2');p.add_argument('--max-motion',type=int,default=0);p.add_argument('--cg-iters',type=int,default=40);p.add_argument('--gamma',type=float,default=.001);a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2)
    arr=np.load(a.source,allow_pickle=False);mu=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype('float32'),device=d);sd=torch.as_tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype('float32'),device=d)
    ck=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(ck['ae'],strict=True);ae.to(d).eval().requires_grad_(False)
    ae_double=copy.deepcopy(ae).to(device=d,dtype=torch.float64).eval().requires_grad_(False);mu_double=mu.double();sd_double=sd.double()
    b6=load_b6_model(d,checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval().requires_grad_(False);coord.DEVICE=d
    ids=np.arange(len(arr['lengths']));
    if a.max_motion:ids=ids[:a.max_motion]
    rows=[];saved={}
    for ix in ids:
        n=int(arr['lengths'][ix]);split=str(arr['split'][ix]);base=torch.as_tensor(arr['B0_features'][ix,:n],device=d);direct_feat=torch.as_tensor(arr['B1_coord25_features'][ix,:n],device=d)
        z0=ae.encode(((base-mu)/sd)[None]).detach();zE=ae.encode(((direct_feat-mu)/sd)[None]).detach()
        with torch.no_grad():j0,_=getj(ae,z0,mu,sd,n);jE,_=getj(ae,zE,mu,sd,n)
        jtarget_direct=torch.as_tensor(arr['B1_coord25_joints'][ix,:n],device=d)
        deltaE=jE-j0
        sup={'geometry':arr['geometry'][ix].reshape(12),'contact_states':arr['contact_states'][ix,:,:n],'support_heights':arr['support_heights'][ix,:,:n]}
        base_speed=float(speed(j0,sup,n));
        # For F1/F2 paths are exactly the saved contact sequence and geometry.
        methods={}
        for name,detach in [('F1_unrestricted_B6',False),('F2_detached_B6',True)]:
            zvar=z0.detach().requires_grad_(True);dec=ae.decode(zvar)[0,:n]*sd+mu;jj=(recover_from_ric_root_detached(dec) if detach else recover_from_ric_torch(dec));loss,_=sticking_velocity_nll(jj,sup,n)
            if torch.isfinite(loss) and loss.requires_grad:
                gz=torch.autograd.grad(loss,zvar)[0].detach();methods[name]=-gz
            else:methods[name]=torch.zeros_like(z0)
        fn=lambda zz:getj(ae,zz,mu,sd,n)[0]
        fn_double=lambda zz:recover_from_ric_torch(ae_double.decode(zz)[0,:n]*sd_double+mu_double)
        wfull=torch.ones_like(j0)
        dz3,jv3,res3,fd3=compute_projection(fn,fn_double,z0,deltaE,wfull,a.gamma,a.cg_iters)
        dz4,jv4,res4,fd4=compute_projection(fn,fn_double,z0,deltaE,output_weights(j0,25.,25.),a.gamma,a.cg_iters)
        methods['F3_full_DLS']=dz3;methods['F4_output_preserving_DLS']=dz4
        methods['F0_direct_encoded']=zE-z0
        # G1-G3 teacher optimization starts from the directly encoded corrected
        # motion. Use direct coordinate target, but preserve its desired velocity.
        for name,kind in [('G1_position','position'),('G2_position_velocity','position_velocity'),('G3_preserve','preserve')]:
            methods[name]=teacher_opt(ae,zE,z0,j0,jtarget_direct,mu,sd,n,sup,kind)-z0
        for method,dz in methods.items():
            for frac in (.05,.10,.15,.25):
                zcand,scale,pred_speed,met=target_scale(z0,dz,fn,ae,mu,sd,n,sup,base_speed,frac)
                with torch.no_grad():
                    jc,fc=getj(ae,zcand,mu,sd,n);_,fbase=getj(ae,z0,mu,sd,n)
                out=measure(jc,j0,jE,sup,n,zcand,z0)
                yaw_base=torch.cat([fbase[:1,0]*0,fbase[:-1,0]]).cumsum(0)
                yaw_candidate=torch.cat([fc[:1,0]*0,fc[:-1,0]]).cumsum(0)
                dyaw=torch.atan2(torch.sin(yaw_candidate-yaw_base),torch.cos(yaw_candidate-yaw_base))
                out['heading_change_rmse_rad']=float(dyaw.square().mean().sqrt())
                out.update({'panel_index':int(arr['panel_indices'][ix]),'motion_id':str(arr['motion_ids'][ix]),'category':str(arr['categories'][ix]),'split':split,'method':method,'target_reduction_fraction':frac,'target_met':bool(met),'applied_scale':scale,'base_contact_speed_m_s':base_speed,'predicted_contact_speed_m_s':pred_speed})
                if method in ('F3_full_DLS','F4_output_preserving_DLS'):
                    out.update({'linear_system_relative_residual':res3 if method=='F3_full_DLS' else res4,'jvp_fd_relative_eps_1e-2':(fd3 if method=='F3_full_DLS' else fd4)[0],'jvp_fd_relative_eps_1e-3':(fd3 if method=='F3_full_DLS' else fd4)[1],'jvp_fd_relative_eps_1e-4':(fd3 if method=='F3_full_DLS' else fd4)[2]})
                rows.append(out)
                saved.setdefault(method,[]).append({'index':int(ix),'fraction':frac,'joints':jc.detach().cpu().numpy(),'latent':zcand[0].transpose(0,1).detach().cpu().numpy()})
        print(f"{ix}: {arr['motion_ids'][ix]} {split} speed={base_speed:.5g}",flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (a.out/'decoder_teacher_per_motion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
    # Compact numerical projection snapshots keyed by method/record index.
    pad_arrays={}
    maxlen=int(arr['lengths'][ids].max())
    for method,seq in saved.items():
        vals=np.zeros((len(seq),maxlen,22,3),dtype=np.float32)
        for k,r in enumerate(seq):vals[k,:len(r['joints'])]=r['joints']
        pad_arrays[f'{method}_joints']=vals
        pad_arrays[f'{method}_panel_index']=np.asarray([arr['panel_indices'][r['index']] for r in seq],dtype=np.int64)
        pad_arrays[f'{method}_fraction']=np.asarray([r['fraction'] for r in seq],dtype=np.float32)
        maxlatent=max(x['latent'].shape[0] for x in seq);lat=np.zeros((len(seq),maxlatent,512),dtype=np.float32)
        for k,r in enumerate(seq):lat[k,:len(r['latent'])]=r['latent']
        pad_arrays[f'{method}_latents']=lat
    np.savez_compressed(a.out/'decoder_teacher_joints.npz',panel_indices=arr['panel_indices'][ids],motion_ids=arr['motion_ids'][ids],lengths=arr['lengths'][ids],**pad_arrays)
    (a.out/'manifest.json').write_text(json.dumps({'method':'matrix-free latent decoder projection (CG normal equations) plus normalized position/velocity target teachers','source':str(a.source),'device':str(d),'motion_indices':ids.tolist(),'cg_iterations':a.cg_iters,'gamma':a.gamma,'latent_trust_rms':.005,'F4_weights':'foot=1, root=25, noncontact=25 (world-coordinate MSE normalized by sequence elements)','target_fraction_grid':[.05,.10,.15,.25],'G_loss_normalization':'position and velocity residual terms normalized by their respective desired correction RMS; preservation terms normalized by target position correction RMS; latent regularizer normalized by z RMS','split_policy':'all solved with fixed configured weights; summaries must report calibration and heldout separately; no weights fit on heldout','AE_frozen':True,'B6_paths_fixed':True,'limitations':'screen currently uses recorded-reference panel only; generated-motion teacher transfer remains separately required'},indent=2)+'\n')
if __name__=='__main__':main()
