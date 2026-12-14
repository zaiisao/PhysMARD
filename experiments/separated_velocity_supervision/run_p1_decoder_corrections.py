#!/usr/bin/env python3
"""P1: matched latent velocity corrections through the frozen MARDM decoder."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, re, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch
from experiments.separated_velocity_supervision.velocity_components import components, FEET, FPS

BASE_CKPT = Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar')
AE_CKPT = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL = Path('/disk4/jaehoon/MARDM/temporal_diffusion_head/references/heldout_denoising_inputs.npz')
BUDGETS = (0.005, 0.01, 0.025, 0.05, 0.10)
TIMESTEPS = (0, 4, 9, 24, 40, 49)
MASKS = ('partial_50', 'all')
REPS = (0, 1)
NOISE_BASE = 271214


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def source_cluster(key):
    return re.sub(r'^[A-Z]_', '', str(key))


def split_clusters(keys):
    ids=sorted({source_cluster(k) for k in keys})
    # Stable hash assignment, keeping every caption-segment prefix with its source.
    calibration={x for x in ids if int(hashlib.sha256(x.encode()).hexdigest()[:8],16)%2==0}
    if len(calibration)==0 or len(calibration)==len(ids):
        calibration=set(ids[::2])
    return ['calibration' if source_cluster(k) in calibration else 'heldout' for k in keys]


def deterministic_query(lengths, L, mode, device):
    q=torch.zeros((len(lengths),L),dtype=torch.bool)
    for i,n in enumerate(lengths):
        if mode=='all': q[i,:int(n)]=True
        else:
            rng=np.random.default_rng(8137+1009*i)
            count=max(1,int(np.floor(int(n)*0.5+0.5)))
            q[i,rng.permutation(int(n))[:count]]=True
    return q.to(device)


def mask_mse(error, mask):
    # [B,T,channels] or [B,T,J,channels], mean squared error per motion.
    m=mask
    while m.ndim < error.ndim: m=m.unsqueeze(-1)
    denom=mask.sum(1).clamp_min(1).to(error.dtype)
    n_elements=int(np.prod(error.shape[2:]))
    return ((error.square()*m).reshape(error.shape[0],-1).sum(1)/(denom*n_elements))

def mask_mean(value, mask):
    m=mask
    while m.ndim < value.ndim: m=m.unsqueeze(-1)
    denom=mask.sum(1).clamp_min(1).to(value.dtype)*int(np.prod(value.shape[2:]))
    return (value*m).reshape(value.shape[0],-1).sum(1)/denom


def objective_vectors(joints, reference, lengths):
    pr,pq,pw,mask=components(joints,lengths)
    rr,rq,rw,_=components(reference,lengths)
    er=pr-rr
    eq=pq-rq
    ew=pw-rw
    fidx=[j-1 for j in FEET]
    qf=eq[:,:,fidx]
    wf=ew[:,:,fidx]
    mse_root=mask_mse(er,mask)
    mse_qf=mask_mse(qf,mask)
    mse_wf=mask_mse(wf,mask)
    mse_qall=mask_mse(eq,mask)
    mse_wall=mask_mse(ew,mask)
    objectives={
        'B_world_foot':mse_wf,
        'C_root':mse_root,
        'D_relative_foot':mse_qf,
        'E_root_plus_relative_foot':mse_root+mse_qf,
        'F_hybrid_foot':mse_root+mse_qf+mse_wf,
        'G_root_plus_all_relative':mse_root+mse_qall,
        'H_root_all_relative_all_world':mse_root+mse_qall+mse_wall,
    }
    metrics={'root_err':er,'relative_err':eq,'world_err':ew,'root_mse':mse_root,
             'relative_foot_mse':mse_qf,'world_foot_mse':mse_wf,'relative_all_mse':mse_qall,
             'world_all_mse':mse_wall,'transition_mask':mask,
             'root_pred':pr,'relative_pred':pq,
             'world_pred':pw,'root_ref':rr,
             'relative_ref':rq,'world_ref':rw}
    return objectives,metrics


def fit_calibration(residual_rows):
    """Fit B scalar variance and E nonredundant [root,relative-foot] covariance."""
    bvalues=[]; evalues=[]
    for row in residual_rows:
        r=row['root']  # [N,2]
        q=row['relative']  # [N,4,2]
        w=row['world']  # [N,4,2]
        bvalues.append(w.reshape(-1,2))
        # root residual is one 2-vector per transition; each relative foot has 2.
        evalues.append(np.concatenate([r[:,None,:],q],axis=1).reshape(-1,10))
    b=np.concatenate(bvalues).astype(np.float64)
    e=np.concatenate(evalues).astype(np.float64)
    sigma_b2=float(np.mean(b*b))
    cov=(e.T@e)/len(e)
    ridge=max(float(np.trace(cov)/cov.shape[0])*1e-5,1e-12)
    cov=cov+ridge*np.eye(cov.shape[0])
    sign,logdet=np.linalg.slogdet(cov)
    if sign<=0: raise ValueError('calibration covariance is not positive definite')
    precision=np.linalg.inv(cov)
    # A maps e=[root(2), rel_foot(4x2)] to the four world-foot residuals.
    A=np.zeros((8,10),dtype=np.float64)
    for j in range(4):
        for a in range(2): A[2*j+a,a]=1.; A[2*j+a,2+2*j+a]=1.
    qf=precision+(A.T@A)/max(sigma_b2,1e-12)
    qs, qlogdet=np.linalg.slogdet(qf)
    if qs<=0: raise ValueError('hybrid precision is not positive definite')
    return {'world_foot_variance':sigma_b2,'E_covariance':cov.tolist(),
            'E_precision':precision.tolist(),'E_logdet_covariance':float(logdet),
            'F_precision':qf.tolist(),'F_logdet_precision':float(qlogdet),
            'calibration_transition_vectors':int(len(e)),'covariance_ridge':ridge,
            'method':'source-cluster calibration residual second moments; zero-mean Gaussian, full covariance for nonredundant E vector'},A


def gaussian_objective(metrics, calibration, A, device, dtype):
    r=metrics['root_err']
    q=metrics['relative_err'][:,:, [j-1 for j in FEET]]
    w=metrics['world_err'][:,:, [j-1 for j in FEET]]
    mask=metrics['transition_mask']
    bvar=max(float(calibration['world_foot_variance']),1e-12)
    # B: independent scalar Gaussian coordinates, fully normalized.
    b_nll=0.5*(w.square()/bvar+math.log(2*math.pi*bvar))
    evec=torch.cat([r,q.flatten(-2)],dim=-1)
    cov=torch.as_tensor(calibration['E_covariance'],device=device,dtype=dtype)
    eprec=torch.linalg.inv(cov)
    elogdet=torch.linalg.slogdet(cov).logabsdet
    e_nll=0.5*torch.einsum('bti,ij,btj->bt',evec,eprec,evec)
    e_nll=e_nll+0.5*elogdet+5*math.log(2*math.pi)
    fprec=torch.as_tensor(calibration['F_precision'],device=device,dtype=dtype)
    flogdet=torch.linalg.slogdet(fprec).logabsdet
    f_nll=0.5*torch.einsum('bti,ij,btj->bt',evec,fprec,evec)
    f_nll=f_nll-0.5*flogdet+5*math.log(2*math.pi)
    return {'B_gaussian':(b_nll*mask[...,None,None]).sum((1,2,3)),
            'E_gaussian':(e_nll*mask).sum(1),
            'F_gaussian':(f_nll*mask).sum(1)}


def heading_from_features(physical):
    # HumanML3D feature 0 is root yaw increment; recover_root_rot_pos uses a one-frame shift.
    yaw_inc=physical[...,0]
    shifted=torch.zeros_like(yaw_inc)
    shifted[:,1:]=yaw_inc[:,:-1]
    return shifted.cumsum(1)


def safe_rmse(x, mask=None):
    if mask is not None:
        while mask.ndim<x.ndim: mask=mask.unsqueeze(-1)
        return torch.sqrt((x.square()*mask).sum()/mask.expand_as(x).sum().clamp_min(1))
    return x.square().mean().sqrt()


def metrics_per_motion(jpred, jref, featpred, featref, zpred, zref, query, lengths):
    """Vectorized per-motion metric extraction; all motion/frame masks stay paired."""
    B,T=jpred.shape[:2]; device=jpred.device
    pr,pq,pw,tm=components(jpred,lengths); rr,rq,rw,_=components(jref,lengths)
    er=pr-rr; eq=pq-rq; ew=pw-rw
    fidx=[j-1 for j in FEET]; qf=eq[:,:,fidx]; wf=ew[:,:,fidx]
    root_rep=er[:,:,None,:].expand_as(qf)
    root_energy=mask_mse(root_rep,tm); rel_energy=mask_mse(qf,tm)
    cross=mask_mean(2*root_rep*qf,tm); world_energy=mask_mse(wf,tm)
    identity=world_energy-(root_energy+rel_energy+cross)
    alignment=(0.5*cross)/(root_energy.clamp_min(1e-20).sqrt()*rel_energy.clamp_min(1e-20).sqrt())
    frame_mask=torch.arange(T,device=device)[None,:]<lengths[:,None]
    vel_pred=torch.diff(jpred,dim=1)*FPS; vel_ref=torch.diff(jref,dim=1)*FPS
    transition_mask=torch.arange(T-1,device=device)[None,:]<(lengths[:,None]-1)
    pos_rmse=mask_mse(jpred-jref,frame_mask)
    accel_pred=torch.diff(vel_pred,dim=1)*FPS; accel_ref=torch.diff(vel_ref,dim=1)*FPS
    accel_mask=torch.arange(max(T-2,0),device=device)[None,:]<(lengths[:,None]-2)
    acc_rmse=mask_mse(accel_pred-accel_ref,accel_mask) if T>2 else torch.full((B,),float('nan'),device=device)
    yawp=heading_from_features(featpred); yawr=heading_from_features(featref)
    dyaw=torch.atan2(torch.sin(yawp-yawr),torch.cos(yawp-yawr))
    heading_mae=(dyaw.abs()*frame_mask).sum(1)/frame_mask.sum(1).clamp_min(1)
    latent_err=(zpred-zref)*query.unsqueeze(-1)
    latent_rmse=(latent_err.square().sum((1,2))/(query.sum(1).clamp_min(1)*zpred.shape[-1])).sqrt()
    feet=torch.as_tensor(FEET,device=device)
    fpos=jpred[:,:,feet]; fref=jref[:,:,feet]
    foot_speed=torch.diff(fpos,dim=1).norm(dim=-1)*FPS
    near_frames=fref[...,1]<0.08
    near=near_frames[:,:-1]
    swing=~near
    near_speed=(foot_speed*near).sum((1,2))/near.sum((1,2)).clamp_min(1)
    swing_speed=(foot_speed*swing).sum((1,2))/swing.sum((1,2)).clamp_min(1)
    pen=(torch.relu(-fpos[...,1])*frame_mask[...,None]).sum((1,2))/(frame_mask.sum(1)*len(FEET)).clamp_min(1)
    root_step=torch.diff(jpred[:,:,0][:,:,(0,2)],dim=1).norm(dim=-1)
    root_travel=(root_step*transition_mask).sum(1)
    pose=(jpred[:,:,1:]-jpred[:,:,0:1]).square()
    pose_amp=(pose*frame_mask[...,None,None]).sum((1,2,3))/(frame_mask.sum(1)*21*3).clamp_min(1)
    pose_amp=pose_amp.sqrt()
    foot_acc=torch.diff(fpos,n=2,dim=1)*FPS*FPS
    jitter=(foot_acc.square().sum(-1)*accel_mask[:,:,None]).sum((1,2))/(accel_mask.sum(1)*len(FEET)).clamp_min(1)
    jitter=jitter.sqrt()
    # 4-frame (0.2 s) displacement with all five observations near the floor.
    if T>=5:
        lag_disp=(fpos[:,4:]-fpos[:,:-4]).index_select(-1,torch.tensor([0,2],device=device)).norm(dim=-1)
        runmask=near_frames[:,:-4] & near_frames[:,1:-3] & near_frames[:,2:-2] & near_frames[:,3:-1] & near_frames[:,4:]
        low_drift=(lag_disp*runmask).sum((1,2))/runmask.sum((1,2)).clamp_min(1)
    else: low_drift=torch.full((B,),float('nan'),device=device)
    edges=((0,1),(0,2),(1,4),(4,7),(7,10),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),(9,12),(12,15),(9,14),(14,17),(17,19),(19,21),(9,13),(13,16),(16,18),(18,20))
    edge_a=torch.as_tensor([e[0] for e in edges],device=device); edge_b=torch.as_tensor([e[1] for e in edges],device=device)
    bones=(jpred[:,:,edge_a]-jpred[:,:,edge_b]).norm(dim=-1)
    bones_ref=(jref[:,:,edge_a]-jref[:,:,edge_b]).norm(dim=-1)
    bone_err=mask_mse(bones-bones_ref,frame_mask)
    bone_mean=(bones*frame_mask[...,None]).sum(1)/frame_mask.sum(1,keepdim=True).clamp_min(1)
    bone_var=((bones-bone_mean[:,None]).square()*frame_mask[...,None]).sum(1)/frame_mask.sum(1,keepdim=True).clamp_min(1)
    bone_temporal=bone_var.sqrt().mean(1)
    # Actual-motion cancellation is computed from the predicted movement, not errors.
    qactual=pq[:,:,fidx]
    actcross=mask_mean(2*pr[:,:,None,:]*qactual,tm)
    actroot=mask_mse(pr[:,:,None,:].expand_as(qactual),tm)
    actrel=mask_mse(qactual,tm)
    cancel=-actcross/(actroot+actrel).clamp_min(1e-20)
    vals={
      'root_horizontal_velocity_rmse_m_s':root_energy.sqrt(),
      'root_relative_foot_velocity_rmse_m_s':rel_energy.sqrt(),
      'world_foot_velocity_rmse_m_s':world_energy.sqrt(),
      'nonfoot_joint_velocity_rmse_m_s':mask_mse(ew[:,:, [j-1 for j in range(1,22) if j not in FEET]],tm).sqrt(),
      'whole_joint_position_rmse_m':pos_rmse,
      'world_joint_acceleration_rmse_m_s2':acc_rmse,
      'root_heading_mae_rad':heading_mae,
      'latent_selected_rmse':latent_rmse,
      'root_error_energy_m2_s2':root_energy,
      'relative_foot_error_energy_m2_s2':rel_energy,
      'world_foot_error_energy_m2_s2':world_energy,
      'error_cross_term_m2_s2':cross,
      'error_alignment':alignment,
      'decomposition_identity_residual':identity,
      'near_ground_foot_speed_m_s':near_speed,
      'ground_penetration_depth_m':pen,
      'root_travel_m':root_travel,
      'swing_foot_speed_m_s':swing_speed,
      'pose_amplitude_m':pose_amp,
      'foot_high_frequency_acceleration_rms_m_s2':jitter,
      'near_ground_lag4_displacement_m':low_drift,
      'bone_length_error_rmse_m':bone_err,
      'bone_temporal_variation_m':bone_temporal,
      'actual_root_relative_foot_velocity_cross_m2_s2':actcross,
      'actual_movement_cancellation_efficiency':cancel,
    }
    arrays={k:v.detach().float().cpu().numpy().tolist() for k,v in vals.items()}
    return [{k:float(arrays[k][i]) for k in arrays} for i in range(B)]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--output',type=Path,default=ROOT/'experiments/separated_velocity_supervision/results/p1')
    ap.add_argument('--limit',type=int,default=0)
    args=ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required; no CPU fallback')
    device=torch.device(args.device); torch.cuda.set_device(device); torch.set_num_threads(2)
    panel=np.load(PANEL,allow_pickle=False)
    motions=panel['normalized_motions'].astype(np.float32)
    lengths=panel['lengths'].astype(np.int32)
    captions=panel['captions'].astype(str)
    keys=panel['loader_keys'].astype(str)
    if args.limit: motions,lengths,captions,keys=motions[:args.limit],lengths[:args.limit],captions[:args.limit],keys[:args.limit]
    splits=split_clusters(keys)
    mean_np=np.load(DATA_ROOT/'Mean.npy').astype(np.float32); std_np=np.load(DATA_ROOT/'Std.npy').astype(np.float32)
    mean=torch.as_tensor(mean_np,device=device); std=torch.as_tensor(std_np,device=device)
    ae_state=torch.load(AE_CKPT,map_location='cpu',weights_only=False)
    ae=AE_models['AE_Model'](input_width=67); ae.load_state_dict(ae_state['ae'],strict=True); ae.to(device).eval().requires_grad_(False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',use_kl=False,contact_conditioning=False).to(device).eval().requires_grad_(False)
    cp=torch.load(BASE_CKPT,map_location='cpu',weights_only=False)
    if 'ema_mardm' not in cp or 'mardm' not in cp: raise KeyError('Official checkpoint must contain raw and EMA weights')
    # Existing native generation/evaluation uses the official EMA state.
    missing,unexpected=model.load_state_dict(cp['ema_mardm'],strict=False)
    if unexpected or any(not k.startswith('clip_model.') for k in missing): raise RuntimeError((missing,unexpected))
    del cp, ae_state
    diffusion=model.DiffMLPs.train_diffusion
    if diffusion.num_timesteps!=50: raise RuntimeError(f'Expected native 50-step schedule, got {diffusion.num_timesteps}')
    stats={'base_checkpoint_sha256':sha256(BASE_CKPT),'autoencoder_sha256':sha256(AE_CKPT),
           'panel_sha256':sha256(PANEL),'mean_sha256':sha256(DATA_ROOT/'Mean.npy'),'std_sha256':sha256(DATA_ROOT/'Std.npy'),
           'base_state':'ema_mardm (same official pretrained checkpoint used by repository evaluation_MARDM.py)',
           'raw_and_ema_present':True}

    # Cache panel latents, text, masks, reference joints and full noise draws.
    x=torch.as_tensor(motions,device=device)
    lens=torch.as_tensor(lengths,device=device,dtype=torch.long)
    token_lengths=lens//4
    with torch.no_grad():
        zref=ae.encode(x).permute(0,2,1).contiguous().float()
        valid=torch.arange(zref.shape[1],device=device)[None]<token_lengths[:,None]
        zref=torch.where(valid[...,None],zref,torch.zeros_like(zref))
        txt=model.encode_text(list(captions))
        physical=x*std+mean
        physical=torch.where((torch.arange(196,device=device)[None,:,None]<lens[:,None,None]),physical,torch.zeros_like(physical))
        jref=recover_from_ric_torch(physical)
    q_partial=deterministic_query(token_lengths.cpu().numpy(),zref.shape[1],'partial_50',device)
    q_all=deterministic_query(token_lengths.cpu().numpy(),zref.shape[1],'all',device)
    q_by_mode={'partial_50':q_partial,'all':q_all}
    noise_seeds=np.zeros((len(REPS),len(lengths)),dtype=np.int64)
    noise_full=torch.zeros((len(REPS),len(lengths),zref.shape[1],zref.shape[2]),device=device)
    for ri,rep in enumerate(REPS):
        for i in range(len(lengths)):
            seed=NOISE_BASE+rep*1000003+i*1009; noise_seeds[ri,i]=seed
            gen=torch.Generator(device=device).manual_seed(int(seed))
            noise_full[ri,i]=torch.randn(zref.shape[1:],device=device,generator=gen)
            noise_full[ri,i,~valid[i]]=0

    # Split-calibration prepass: estimate only Gaussian scales/covariances on calibration clusters.
    cal_residuals=[]
    model.eval()
    with torch.no_grad():
        for mode in MASKS:
          query=q_by_mode[mode]
          for ti in TIMESTEPS[:-1]:
           for ri,rep in enumerate(REPS):
            for start in range(0,len(lengths),args.batch_size):
             end=min(start+args.batch_size,len(lengths)); ix=np.arange(start,end)
             take=torch.as_tensor([splits[k]=='calibration' for k in ix],device=device)
             if not take.any(): continue
             idx=torch.nonzero(take,as_tuple=False).flatten()+start
             qb=query[idx]; zb=zref[idx]; inp=zb.clone(); inp[qb]=model.mask_latent.reshape(1,512)
             cond=model.forward(inp,txt[idx],~valid[idx],force_mask=False)
             sid,pos=torch.nonzero(qb,as_tuple=True); x0=zb[sid,pos]; eps=noise_full[ri,idx[sid],pos]
             t=torch.full((len(pos),),ti,device=device,dtype=torch.long); xt=diffusion.q_sample(x0,t,noise=eps)
             c=cond[sid,pos]; pred=model.DiffMLPs.net(xt,t,c)
             x0hat=diffusion._predict_xstart_from_eps(xt,t,pred)
             zhat=zb.clone(); flat=zhat.reshape(-1,512); locations=sid*zref.shape[1]+pos
             flat.index_copy_(0,locations,x0hat); zhat=flat.view_as(zb)
             decoded=ae.decode(zhat.permute(0,2,1))*std+mean
             jp=recover_from_ric_torch(decoded)
             _,met=objective_vectors(jp,jref[idx],lens[idx])
             for k,global_idx in enumerate(idx.tolist()):
              if splits[global_idx]!='calibration': continue
              ntrans=max(int(lengths[global_idx])-1,0)
              tm=met['transition_mask'][k,:ntrans]
              if not tm.any(): continue
              rr=met['root_err'][k,:ntrans][tm].detach().cpu().numpy()
              qq=met['relative_err'][k,:ntrans,[j-1 for j in FEET]][tm].detach().cpu().numpy()
              ww=met['world_err'][k,:ntrans,[j-1 for j in FEET]][tm].detach().cpu().numpy()
              cal_residuals.append({'root':rr,'relative':qq,'world':ww})
    if not cal_residuals: raise RuntimeError('No calibration residuals were collected')
    calibration,Amap=fit_calibration(cal_residuals)

    # Corrections. We process each matched condition once; gradients are per-example
    # because the frozen AE decoder and recovery do not mix batch examples.
    rows=[]; latent_snapshots=[]; checks={'decomposition_identity_max_abs':0.,'finite_gradients':True,
                                          'terminal49_correction_skipped':True,'no_test_partition':True}
    objective_names=('B_world_foot','C_root','D_relative_foot','E_root_plus_relative_foot',
                     'F_hybrid_foot','G_root_plus_all_relative','H_root_all_relative_all_world',
                     'B_gaussian','E_gaussian','F_gaussian')
    for mode in MASKS:
      query_all=q_by_mode[mode]
      for ti in TIMESTEPS:
       for ri,rep in enumerate(REPS):
        for start in range(0,len(lengths),args.batch_size):
         end=min(start+args.batch_size,len(lengths)); ix=np.arange(start,end)
         zb=zref[start:end]; vb=valid[start:end]; qb=query_all[start:end]
         inp=zb.clone(); inp[qb]=model.mask_latent.reshape(1,512)
         with torch.no_grad(): cond=model.forward(inp,txt[start:end],~vb,force_mask=False)
         sid,pos=torch.nonzero(qb,as_tuple=True); x0=zb[sid,pos]; eps=noise_full[ri,start+sid,pos]
         t=torch.full((len(pos),),ti,device=device,dtype=torch.long)
         xt=diffusion.q_sample(x0,t,noise=eps)
         with torch.no_grad(): pred_eps=model.DiffMLPs.net(xt,t,cond[sid,pos]); x0hat=diffusion._predict_xstart_from_eps(xt,t,pred_eps)
         zhat=zb.clone().reshape(-1,512); loc=sid*zref.shape[1]+pos; zhat.index_copy_(0,loc,x0hat); zhat=zhat.view_as(zb)
         # t=49 is kept as a separate diagnostic; do not apply ill-conditioned corrections.
         if ti==49:
          with torch.no_grad():
           decoded=ae.decode(zhat.permute(0,2,1))*std+mean; jp=recover_from_ric_torch(decoded)
           base_metrics=metrics_per_motion(jp,jref[start:end],decoded,physical[start:end],zhat,zb,qb,lens[start:end])
          gain=float((1/float(diffusion.sqrt_alphas_cumprod[ti])))
          for k,gi in enumerate(ix):
           row={'motion_index':int(gi),'loader_key':str(keys[gi]),'source_cluster':source_cluster(keys[gi]),'split':splits[gi],
                'mask_mode':mode,'timestep':ti,'replication_index':rep,'objective':'A_uncorrected','budget_fraction':0.,
                'epsilon_to_x0_amplification':gain,'terminal_correction_applied':False,**base_metrics[k]}
           rows.append(row)
          continue

         zvar=zhat.detach().clone().requires_grad_(True)
         decoded_norm=ae.decode(zvar.permute(0,2,1))
         decoded=decoded_norm*std+mean
         jp=recover_from_ric_torch(decoded)
         losses,met=objective_vectors(jp,jref[start:end],lens[start:end])
         nll=gaussian_objective(met,calibration,Amap,device,jp.dtype)
         losses.update(nll)
         # Gradients of requested metrics provide first-order Jacobian predictions.
         metric_vectors={'root_velocity_error_mse':met['root_mse'],
                         'relative_foot_velocity_error_mse':met['relative_foot_mse'],
                         'world_foot_velocity_error_mse':met['world_foot_mse']}
         metric_grads={}
         for mname,mvec in metric_vectors.items():
          metric_grads[mname]=torch.autograd.grad(mvec.sum(),zvar,retain_graph=True)[0].detach()
         grad_by_obj={}
         for oname,lv in losses.items():
          grad=torch.autograd.grad(lv.sum(),zvar,retain_graph=True,allow_unused=False)[0].detach()
          grad=grad*qb.unsqueeze(-1)
          if not torch.isfinite(grad).all(): checks['finite_gradients']=False
          grad_by_obj[oname]=grad
         # baseline per-motion decoded metrics
         with torch.no_grad(): base_metrics=metrics_per_motion(jp.detach(),jref[start:end],decoded.detach(),physical[start:end],zhat,zb,qb,lens[start:end])
         # Original selected-token reconstruction-error norm defines the common budget.
         err=((zhat-zb)*qb.unsqueeze(-1)).reshape(len(ix),-1)
         err_norm=err.norm(dim=1)
         # Batch objectives and correction budgets together for decoder forward pass.
         candidates=[]; candidate_meta=[]; directions={}
         for oname in objective_names:
          g=grad_by_obj[oname]; gn=g.reshape(len(ix),-1).norm(dim=1)
          unit=g/gn.clamp_min(1e-30)[:,None,None]
          direction_cos=((-g* (zb-zhat)*qb.unsqueeze(-1)).reshape(len(ix),-1).sum(1)/(gn*err_norm).clamp_min(1e-30))
          for frac in BUDGETS:
           delta=-unit*(err_norm*frac)[:,None,None]
           candidate=zhat+delta*qb.unsqueeze(-1)
           candidates.append(candidate); candidate_meta.append((oname,frac,delta,gn,direction_cos))
         stack=torch.stack(candidates,dim=1).reshape(-1,zhat.shape[1],zhat.shape[2])
         with torch.no_grad():
          dc=ae.decode(stack.permute(0,2,1))*std+mean
          jc=recover_from_ric_torch(dc).reshape(len(ix),len(candidate_meta),196,22,3)
          dc=dc.reshape(len(ix),len(candidate_meta),196,67)
         # Linearized metric changes are gradient(metric) dot latent delta.
         for oi,(oname,frac,delta,gn,dcos) in enumerate(candidate_meta):
          with torch.no_grad():
           candidate_metrics=metrics_per_motion(jc[:,oi],jref[start:end],dc[:,oi],physical[start:end],candidates[oi],zb,qb,lens[start:end])
          for k,gi in enumerate(ix):
           row={'motion_index':int(gi),'loader_key':str(keys[gi]),'source_cluster':source_cluster(keys[gi]),'split':splits[gi],
                'mask_mode':mode,'timestep':ti,'replication_index':rep,'objective':oname,
                'budget_fraction':float(frac),'budget_latent_norm':float((err_norm[k]*frac).detach()),
                'original_latent_error_norm':float(err_norm[k].detach()),'objective_gradient_norm':float(gn[k].detach()),
                'descent_alignment_with_latent_reconstruction_error':float(dcos[k].detach()),
                'terminal_correction_applied':True,**candidate_metrics[k]}
           # Include baseline fields under an `base_` prefix and first-order MSE predictions.
           for key,value in base_metrics[k].items(): row['base_'+key]=value
           for mname,mgrad in metric_grads.items():
            actual={'root_velocity_error_mse':candidate_metrics[k]['root_error_energy_m2_s2'],
                    'relative_foot_velocity_error_mse':candidate_metrics[k]['relative_foot_error_energy_m2_s2'],
                    'world_foot_velocity_error_mse':candidate_metrics[k]['world_foot_error_energy_m2_s2']}[mname]
            baseval={'root_velocity_error_mse':base_metrics[k]['root_error_energy_m2_s2'],
                     'relative_foot_velocity_error_mse':base_metrics[k]['relative_foot_error_energy_m2_s2'],
                     'world_foot_velocity_error_mse':base_metrics[k]['world_foot_error_energy_m2_s2']}[mname]
            linear=float((mgrad[k]*delta[k]).sum().detach())
            row['linearized_'+mname+'_change']=linear
            row['nonlinear_minus_linear_'+mname+'_change']=float(actual-baseval-linear)
           if oname in ('B_gaussian','E_gaussian','F_gaussian'):
            row['calibration_split']='source-cluster heldout evaluation; calibration parameters fit on separate calibration clusters'
           rows.append(row)
         # Explicit baseline rows (kept once per condition/motion).
         for k,gi in enumerate(ix):
          rows.append({'motion_index':int(gi),'loader_key':str(keys[gi]),'source_cluster':source_cluster(keys[gi]),'split':splits[gi],
                       'mask_mode':mode,'timestep':ti,'replication_index':rep,'objective':'A_uncorrected',
                       'budget_fraction':0.,'budget_latent_norm':0.,'original_latent_error_norm':float(err_norm[k].detach()),
                       'objective_gradient_norm':0.,'descent_alignment_with_latent_reconstruction_error':float('nan'),
                       'terminal_correction_applied':True,**base_metrics[k]})
         # decomposition identity max check based on per-motion metrics
         for item in base_metrics:
          checks['decomposition_identity_max_abs']=max(checks['decomposition_identity_max_abs'],abs(item['decomposition_identity_residual']))
         if len(rows)%10000<args.batch_size: print(f'P1 progress rows={len(rows)} mode={mode} t={ti} rep={rep}',flush=True)

    args.output.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (args.output/'per_motion_corrections.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
    # Calibration details and reproducibility manifest.
    (args.output/'calibration.json').write_text(json.dumps(calibration,indent=2)+'\n')
    manifest={'experiment':'Separated velocity supervision P1 nonlinear decoder correction','device':torch.cuda.get_device_name(device),
      'torch':torch.__version__,'cuda':torch.version.cuda,'checkpoint_provenance':stats,
      'panel':{'path':str(PANEL),'count':len(lengths),'seed':int(np.load(PANEL)['seed']),'keys':keys.tolist()},
      'source_cluster_split':{str(keys[i]):splits[i] for i in range(len(keys))},
      'condition_grid':{'mask_modes':MASKS,'timesteps':TIMESTEPS,'noise_replications':REPS,'noise_seed_base':NOISE_BASE,
                        'latent_budgets':BUDGETS,'timesteps_0_40_corrected':TIMESTEPS[:-1],
                        't49':'reported separately without correction; epsilon-to-clean amplification saved'},
      'schedule':{'steps':diffusion.num_timesteps,'betas':diffusion.betas.tolist(),
                  'sqrt_alphas_cumprod':diffusion.sqrt_alphas_cumprod.tolist(),
                  'sqrt_one_minus_alphas_cumprod':diffusion.sqrt_one_minus_alphas_cumprod.tolist()},
      'coordinate_conventions':{'fps':FPS,'units':'metres; velocities m/s; accelerations m/s^2',
          'horizontal_axes':['x','z'],'root_joint':0,'foot_joints':list(FEET),
          'ric_recovery':'experiments/root_detached_physical_supervision/objective.py::recover_from_ric_torch',
          'relative_velocity':'world-space joint positions after root x,z subtraction; yaw rotation is applied by RIC recovery'},
      'objective_reductions':'Each MSE component is averaged over valid transitions, joints, and horizontal coordinates; objective arms sum component means equally.',
      'likelihood_formulation':'B calibrated scalar Gaussian; E calibrated full covariance in nonredundant [root,relative-foot] error coordinates; F adds a deterministic world-foot precision factor in these coordinates and renormalizes the resulting Gaussian precision.',
      'checks':checks,'row_count':len(rows),'csv_fields':fields,'persistent_training':False}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'complete':True,'rows':len(rows),'output':str(args.output),'calibration':calibration['world_foot_variance'],'decomposition_identity_max_abs':checks['decomposition_identity_max_abs']},indent=2),flush=True)

if __name__=='__main__': main()
