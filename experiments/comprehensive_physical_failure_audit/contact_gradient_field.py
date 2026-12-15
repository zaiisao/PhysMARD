#!/usr/bin/env python3
"""Fixed geometry/state contact-gradient audit on saved P0 EMA generated motions."""
import csv, hashlib, importlib.util, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.PhysMARD import PhysMARD
from models.foot_contact.manuscript_posterior import ManuscriptContactPosterior
from models.foot_contact.source.geometry import FOOT_JOINTS, load_support_geometry
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric

BASE=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215')
ARCHIVE=BASE/'generated/posterior_conditioned/P0_ema_step5000_generated.npz'
B6_PATH=Path('/disk4/jaehoon/MARDM/analysis/joint_contact_physics/checkpoints/best.pt')
P3_PATH=Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
B6_COMMIT='b87b2bdf6af961ac8eec5ed476af36d4842dc161'
FPS=20.0

def load_b6(device, support):
    tmp=Path(tempfile.mkdtemp(prefix='physmard_historical_b6_'))
    for rel in ('models/foot_contact_vae/source/model.py','models/foot_contact_vae/source/geometry.py','models/foot_contact_vae/source/support_geometry.json'):
        (tmp/Path(rel).name).write_bytes(subprocess.check_output(['git','show',f'{B6_COMMIT}:{rel}']))
    sys.path.insert(0,str(tmp))
    spec=importlib.util.spec_from_file_location('physmard_audit_legacy_b6',tmp/'model.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    state=torch.load(B6_PATH,map_location='cpu',weights_only=True)
    model=module.StructuredFootVAE(context_dim=4,geometry=support,hidden=64,
        init_air_mean=float(state['emission.air_mean']),init_pitch_mean=float(state['emission.pitch_mean']),
        fixed_floor_height=float(state['emission.floor_height'])).to(device)
    incompatible=model.load_state_dict(state,strict=False)
    allowed={'geometry_prior_cholesky','encoder_input_mean','encoder_input_sd'}
    if incompatible.missing_keys or set(incompatible.unexpected_keys)!=allowed:
        raise RuntimeError(f'Unexpected B6 schema: {incompatible}')
    if model.emission.support_point.tolist()!=[1,1,1,1,1,2,2]: raise RuntimeError('Historical B6 support map mismatch')
    return model.eval().requires_grad_(False)

def load_p3(device, gm, support):
    payload=torch.load(P3_PATH,map_location='cpu',weights_only=True); sd=payload['state_dict']
    cov=torch.tensor([support[s]['covariance'] for s in ('left','right')])
    model=ManuscriptContactPosterior(sd['geometry_encoder.feature_mean'],sd['geometry_encoder.feature_sd'],gm.cpu(),cov)
    model.load_state_dict(sd,strict=True)
    return model.to(device).eval().requires_grad_(False)

def root_rel_metrics(j, states, lengths):
    # j [B,T,22,3], fixed paired states. Returns per sequence values over persistent sticking edges.
    B,T=j.shape[:2]; dev=j.device
    support=support_point_positions(
        j[:,:,FOOT_JOINTS['left'][0]],j[:,:,FOOT_JOINTS['left'][1]],torch.zeros(B,6,device=dev)) if False else None
    root=j[:,:,0][:,:,(0,2)]
    rows=[]
    for bi in range(B):
        speeds=[]; root_e=[]; rel_e=[]; cross=[]; world_e=[]
        for f,side in enumerate(('left','right')):
            ai,ti=FOOT_JOINTS[side]
            a=j[bi:bi+1,:,ai]; t=j[bi:bi+1,:,ti]
            # The contact states use the saved geometry; caller computes points separately.
            # This routine is completed by passing cached support points below.
        rows.append(None)
    return rows

def metrics(j, points, states, lengths):
    B,T=j.shape[:2]; out=[]
    for b in range(B):
        fvals=[]
        for f in range(2):
            st=states[b,f]
            idx=torch.where(st>=5,2,1)
            p=points[b,f].gather(1,idx[:,None,None].expand(-1,1,3)).squeeze(1)
            pprev=points[b,f,:-1].gather(1,idx[1:,None,None].expand(-1,1,3)).squeeze(1)
            pcur=points[b,f,1:].gather(1,idx[1:,None,None].expand(-1,1,3)).squeeze(1)
            edge=(torch.arange(T-1,device=j.device)<(lengths[b]-1)) & (st[1:]==st[:-1]) & torch.isin(st[1:],torch.tensor([1,3,5],device=j.device))
            root_cur=j[b,1:,0][:,(0,2)]; root_prev=j[b,:-1,0][:,(0,2)]
            u=(root_cur-root_prev)*FPS
            rel=((pcur[:,(0,2)]-root_cur)-(pprev[:,(0,2)]-root_prev))*FPS
            w=rel
            vv=(pcur[:,(0,2)]-pprev[:,(0,2)])*FPS
            identity_error=(vv-(u+w)).abs().max()
            if edge.any():
                ue=u[edge]; we=w[edge]; ve=vv[edge]
                denom=(ue.square().sum()+we.square().sum()).clamp_min(1e-12)
                fvals.append({'sticking_speed':float(ve.norm(dim=-1).mean().detach()),
                    'root_energy':float(ue.square().sum().detach()),'relative_energy':float(we.square().sum().detach()),
                    'world_energy':float(ve.square().sum().detach()),'cross_term':float((2*(ue*we).sum()).detach()),
                    'cancellation_ratio':float((ve.square().sum()/denom).detach()),'velocity_identity_max_abs_m_s':float(identity_error.detach()),'n_edges':int(edge.sum())})
            else: fvals.append({'sticking_speed':float('nan'),'root_energy':float('nan'),'relative_energy':float('nan'),'world_energy':float('nan'),'cross_term':float('nan'),'cancellation_ratio':float('nan'),'n_edges':0})
        out.append(fvals)
    return out

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/contact_gradients'); a=ap.parse_args()
    dev=torch.device(a.device)
    if dev.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    data=np.load(ARCHIVE,allow_pickle=False)
    ids=np.unique(data['motion_ids']); plans=('stick','slide','air')
    selected=[]
    for plan in plans:
        for seed in np.unique(data['seed']):
            for mid in ids:
                hit=np.where((data['plan']==plan)&(data['seed']==seed)&(data['motion_ids']==mid))[0]
                if len(hit)!=1: raise RuntimeError(f'Expected one sample for {plan}/{seed}/{mid}, found {len(hit)}')
                selected.append(int(hit[0]))
    idx=np.asarray(selected,dtype=np.int64)
    lengths=torch.as_tensor(data['lengths'][idx],device=dev,dtype=torch.long)
    xraw=torch.as_tensor(data['generated_physical'][idx],device=dev,dtype=torch.float32)
    frame_mask=torch.arange(xraw.shape[1],device=dev)[None,:]<lengths[:,None]
    last=xraw[torch.arange(len(idx),device=dev),lengths-1]
    # Repeat the last valid feature frame into padding. The historical B6/P3
    # emission computes point geometry before applying its valid-length mask.
    x=torch.where(frame_mask[...,None],xraw,last[:,None]).detach().requires_grad_(True)
    states=torch.as_tensor(data['contact_states'][idx],device=dev,dtype=torch.long)
    geom=torch.as_tensor(data['geometry'][idx],device=dev,dtype=torch.float32)
    B,T=x.shape[:2]
    joints=recover_from_ric(x,22)
    saved=torch.as_tensor(data['world_joints'][idx],device=dev,dtype=torch.float32)
    mask=frame_mask
    diff=(joints-saved).abs().amax(-1)
    parity=float(diff[mask[:,:,None].expand(-1,-1,22)].max().detach().cpu())
    if parity>1e-5: raise RuntimeError(f'Saved world-joint parity on valid frames failed: {parity}')
    support=load_support_geometry(); gm=torch.tensor(np.stack([support[s]['mean'] for s in ('left','right')]).astype('float32'),device=dev)
    b6=load_b6(dev,support); p3=load_p3(dev,gm,support)
    calibration={k:float(v.detach().cpu()) for k,v in p3.scales().items()}
    lens2=lengths.repeat_interleave(2); st=states.reshape(B*2,T); gf=geom.reshape(B*2,6)
    ai=[FOOT_JOINTS[s][0] for s in ('left','right')]; ti=[FOOT_JOINTS[s][1] for s in ('left','right')]
    ank=joints[:,:,ai].permute(0,2,1,3).reshape(B*2,T,3); toe=joints[:,:,ti].permute(0,2,1,3).reshape(B*2,T,3)
    rows=[]; grad_rows=[]
    fixed_eq=PhysMARD.contact_sticking_residual(joints,geom,states,lengths,contact_calibration=calibration,return_terms=True)
    joint_sizes={'root_heading':(0,1),'root_horizontal_translation':(1,3),'root_height':(3,4),'local_all':(4,67)}
    left_features=torch.tensor([4+(joint-1)*3+c for joint in (7,10) for c in range(3)],device=dev)
    right_features=torch.tensor([4+(joint-1)*3+c for joint in (8,11) for c in range(3)],device=dev)
    foot_feature_set=set(left_features.tolist()+right_features.tolist())
    nonfoot_features=torch.tensor([i for i in range(4,67) if i not in foot_feature_set],device=dev)
    for model_name,model in [('B6',b6),('P3',p3)]:
        if model_name=='B6': frame,edge=model.emission(ank,toe,gf,lens2)
        else: frame,edge=model.compatibility(ank,toe,gf,lens2)
        vals={}
        # Keep the component definitions in sync with the emission factors and Eq. 51.
        point=support_point_positions(ank,toe,gf); support_id=torch.where(st>=5,2,1)
        chosen=point.gather(2,support_id[:,:,None,None].expand(-1,-1,1,3)).squeeze(2)
        h=chosen[...,1]; pitch=ank.new_tensor(0)
        from models.foot_contact.source.model import foot_frame, flat_ankle_to_toe_angle
        pitch=foot_frame(ank,toe)[-1].squeeze(-1); flat=(st==1)|(st==2); air=st==0
        if model_name=='B6':
            em=model.emission; floor=em.floor_height.to(device=dev,dtype=ank.dtype)
            hlog=torch.where(air,torch.distributions.Normal(floor+em.air_mean,torch.nn.functional.softplus(em.raw_air_sd)).log_prob(h),torch.distributions.Normal(floor,torch.nn.functional.softplus(em.raw_contact_sd)).log_prob(h))
            target=flat_ankle_to_toe_angle(gf)
            plog=torch.where(flat,torch.distributions.Normal(target[:,None],torch.nn.functional.softplus(em.raw_flat_pitch_sd)).log_prob(pitch),torch.distributions.Normal(em.pitch_mean,torch.nn.functional.softplus(em.raw_pitch_sd)).log_prob(pitch))
        else:
            sc=model.scales(); hlog=torch.where(air,torch.distributions.Normal(sc['air_height_mean'],sc['air_height_sd']).log_prob(h),torch.distributions.Normal(0.,sc['contact_height_sd']).log_prob(h))
            target=flat_ankle_to_toe_angle(gf)
            plog=torch.where(flat,torch.distributions.Normal(target[:,None],sc['flat_pitch_sd']).log_prob(pitch),torch.distributions.Normal(sc['other_pitch_mean'],sc['other_pitch_sd']).log_prob(pitch))
        valid=(torch.arange(T,device=dev)[None,:]<lens2[:,None])
        trans=edge[torch.arange(B*2,device=dev)[:,None],torch.arange(T-1,device=dev)[None,:],st[:,:-1],st[:,1:]]
        vmask=torch.arange(T-1,device=dev)[None,:]<(lens2-1)[:,None]
        vals[f'{model_name}_height']=(-(hlog*valid).sum(1)).reshape(B,2).sum(1)
        vals[f'{model_name}_pitch']=(-(plog*valid).sum(1)).reshape(B,2).sum(1)
        vals[f'{model_name}_velocity']=(-((trans*vmask).sum(1))).reshape(B,2).sum(1)
        for name,value in vals.items():
            grad=torch.autograd.grad(value.sum(),x,retain_graph=True)[0]
            per_norm=grad.flatten(1).norm(dim=1).clamp_min(1e-12)
            for b in range(B):
                row={'model':model_name,'component':name.split('_',1)[1],'index':int(idx[b]),'motion_id':str(data['motion_ids'][idx[b]]),'plan':str(data['plan'][idx[b]]),'seed':int(data['seed'][idx[b]]),'length':int(lengths[b]),'objective':float(value[b].detach().cpu()),'grad_l2':float(per_norm[b].detach().cpu()),'grad_rms':float(grad[b].square().mean().sqrt().detach().cpu())}
                for group,(lo,hi) in joint_sizes.items(): row[f'grad_{group}_l2']=float(grad[b,:,lo:hi].norm().detach().cpu())
                row['grad_left_ankle_toe_l2']=float(grad[b].index_select(-1,left_features).norm().detach().cpu())
                row['grad_right_ankle_toe_l2']=float(grad[b].index_select(-1,right_features).norm().detach().cpu())
                row['grad_nonfoot_local_l2']=float(grad[b].index_select(-1,nonfoot_features).norm().detach().cpu())
                grad_rows.append(row)
        # Eq. 51 uses squared standardized residual sums, not Gaussian log density constants.
    for term,value in fixed_eq.items():
        grad=torch.autograd.grad(value.sum(),x,retain_graph=True)[0]; per_norm=grad.flatten(1).norm(dim=1).clamp_min(1e-12)
        for b in range(B):
            row={'model':'Eq51','component':term,'index':int(idx[b]),'motion_id':str(data['motion_ids'][idx[b]]),'plan':str(data['plan'][idx[b]]),'seed':int(data['seed'][idx[b]]),'length':int(lengths[b]),'objective':float(value[b].detach().cpu()),'grad_l2':float(per_norm[b].detach().cpu()),'grad_rms':float(grad[b].square().mean().sqrt().detach().cpu())}
            for group,(lo,hi) in joint_sizes.items(): row[f'grad_{group}_l2']=float(grad[b,:,lo:hi].norm().detach().cpu())
            row['grad_left_ankle_toe_l2']=float(grad[b].index_select(-1,left_features).norm().detach().cpu())
            row['grad_right_ankle_toe_l2']=float(grad[b].index_select(-1,right_features).norm().detach().cpu())
            row['grad_nonfoot_local_l2']=float(grad[b].index_select(-1,nonfoot_features).norm().detach().cpu())
            grad_rows.append(row)
    # Record fixed-plan base physical metrics independently of optimized objectives.
    support_points=support_point_positions(ank,toe,gf).reshape(B,2,T,3,3)
    mb=metrics(joints,support_points,states,lengths)
    for b in range(B):
        for f,side in enumerate(('left','right')):
            rows.append({'index':int(idx[b]),'motion_id':str(data['motion_ids'][idx[b]]),'plan':str(data['plan'][idx[b]]),'seed':int(data['seed'][idx[b]]),'side':side,'length':int(lengths[b]),'fixed_stick_speed_m_s':mb[b][f]['sticking_speed'],'root_energy':mb[b][f]['root_energy'],'relative_energy':mb[b][f]['relative_energy'],'world_energy':mb[b][f]['world_energy'],'error_cross_term':mb[b][f]['cross_term'],'cancellation_ratio':mb[b][f]['cancellation_ratio'],'velocity_identity_max_abs_m_s':mb[b][f]['velocity_identity_max_abs_m_s'],'sticking_edges':mb[b][f]['n_edges'],'Eq51_height':float(fixed_eq['height'][b].detach().cpu()),'Eq51_pitch':float(fixed_eq['pitch'][b].detach().cpu()),'Eq51_velocity':float(fixed_eq['velocity'][b].detach().cpu())})
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    def write(path,records):
        keys=[]
        for r in records:
            for k in r:
                if k not in keys: keys.append(k)
        with open(path,'w',newline='') as f: w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(records)
    write(out/'per_motion_metrics.csv',rows); write(out/'per_motion_gradients.csv',grad_rows)
    manifest={'device':str(dev),'gpu':torch.cuda.get_device_name(dev) if dev.type=='cuda' else None,'archive':str(ARCHIVE),'archive_sha256':hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),'source_commit':'d73fa6f8a5e02d381a1ba758a462132763aace31','b6_source_commit':B6_COMMIT,'input_samples':int(B),'unique_source_motion_ids':int(len(ids)),'plans':list(plans),'seeds':[int(x) for x in np.unique(data['seed'])],'valid_frame_feature_to_world_joint_max_abs':parity,'normalization':'generated_physical is already denormalized physical HumanML3D feature space; verified against saved world_joints on valid frames only','geometry':'per-sample prescribed geometry from generation archive','states':'per-sample prescribed contact path in generation archive, not inferred posterior labels or ground truth','B6_sha256':hashlib.sha256(B6_PATH.read_bytes()).hexdigest(),'P3_sha256':hashlib.sha256(P3_PATH.read_bytes()).hexdigest(),'method':'fixed-path conditional component gradients through canonical recover_from_ric; no model parameter updates; Gaussian measurement NLL for B6/P3, Eq.51 squared standardized residual sums reported separately','limitations':['Prescribed contact paths are analysis conditions, not known true contacts for unpaired generated motions.','No posterior geometry/state marginalization in this fixed-path gradient experiment.','Saved archive contains no native generated latent, so this does not measure AE-latent or denoiser parameter gradients.','Only stick, slide, and air plan conditions are used, 32 source IDs x 2 saved seeds each.']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':'complete','out':str(out),'n':B,'gpu':manifest['gpu'],'valid_parity':parity},indent=2),flush=True)
if __name__=='__main__': main()
