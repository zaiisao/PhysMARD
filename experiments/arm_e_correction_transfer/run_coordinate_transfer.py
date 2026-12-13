#!/usr/bin/env python3
"""Offline direct-coordinate correction and frozen-AE round-trip probe.

Historical Arm E's source algorithm was unavailable at implementation time. This is
an explicitly specified Arm-E-style reconstruction, not a claimed exact replay.
"""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.foot_contact.inference import load_model as load_b6_model, sample_support_height_posterior
from models.foot_contact.source.model import support_point_positions
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch

FEET=[7,8,10,11]
ADJUST=[4,5,7,8,10,11]
BONES=[(0,1),(0,2),(1,4),(4,7),(7,10),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),(9,12),(12,15),(9,14),(14,17),(17,19),(19,21),(9,13),(13,16),(16,18),(18,20)]
STICK_TO_SUPPORT={1:1,3:1,5:2}
FPS=20.0

def select_panel(cats,seed=91427):
    category_order=['stationary','walking','running','dancing','jumping','deliberate_foot_lift','other']
    rng=np.random.default_rng(seed); selected=[]; split={}
    for cat in category_order:
        ix=np.flatnonzero(cats==cat)
        ix=rng.permutation(ix)
        if len(ix)<4: raise ValueError(f'category {cat} has <4 items')
        chosen=list(ix[:4]); selected.extend(chosen)
        split.update({int(chosen[0]):'heldout',int(chosen[1]):'calibration',int(chosen[2]):'calibration',int(chosen[3]):'calibration'})
    # Four additional calibration examples balance the active categories.
    for cat in ['walking','running','dancing']:
        ix=np.flatnonzero(cats==cat); unused=[int(i) for i in ix if int(i) not in split]
        j=int(rng.choice(unused));selected.append(j);split[j]='calibration'
    # One additional held-out example from jumping gives a 32-motion 24/8 split.
    ix=np.flatnonzero(cats=='jumping');unused=[int(i) for i in ix if int(i) not in split]
    j=int(rng.choice(unused));selected.append(j);split[j]='heldout'
    return np.asarray(selected,dtype=np.int64),split

def ric_to_hml67(orig,joints):
    """Invert canonical HumanML3D RIC recovery, preserving root XZ/yaw."""
    out=np.array(orig,dtype=np.float32,copy=True); j=np.asarray(joints,dtype=np.float64); T=len(j)
    rot=np.asarray(orig[:,0],dtype=np.float64);ang=np.zeros(T);ang[1:]=rot[:-1];ang=np.cumsum(ang)
    quat=np.zeros((T,4),dtype=np.float64);quat[:,0]=np.cos(ang);quat[:,2]=np.sin(ang)
    rel=j[:,1:,:].copy();rel[:,:,0]-=j[:,0:1,0];rel[:,:,2]-=j[:,0:1,2]
    q_t=torch.from_numpy(quat)[:,None,:].expand(T,21,4).reshape(-1,4)
    v_t=torch.from_numpy(rel).reshape(-1,3);qv=q_t[:,1:]
    uv=torch.cross(qv,v_t,dim=1);uuv=torch.cross(qv,uv,dim=1)
    rel_local=(v_t+2.0*(q_t[:,:1]*uv+uuv)).view(T,21,3).numpy()
    out[:,3]=j[:,0,1].astype(np.float32);out[:,4:67]=rel_local.reshape(T,63).astype(np.float32)
    return out

def fixed_path(joints_np,b6,seed):
    with torch.random.fork_rng(devices=[next(b6.parameters()).device.index]):
        torch.manual_seed(int(seed))
        s=sample_support_height_posterior(joints_np,b6)
    return {k:(v.detach().cpu().numpy() if torch.is_tensor(v) else v) for k,v in s.items()}

def contact_transition_mask(sup,length,device):
    states=torch.as_tensor(sup['contact_states'],device=device,dtype=torch.long)[:,:length]
    levels=torch.as_tensor(sup['support_heights'],device=device,dtype=torch.float32)[:,:length]
    idx=torch.full_like(states,-1)
    for state,support in STICK_TO_SUPPORT.items(): idx[states==state]=support
    mask=(idx[:,:-1]>=0)&(idx[:,1:]==idx[:,:-1])&torch.isclose(levels[:,1:],levels[:,:-1],atol=1e-5,rtol=0)
    return idx[:,:-1],mask

def support_xyz(joints,sup,length):
    device=joints.device
    ankle=joints[:length,[7,8],:].permute(1,0,2)
    toe=joints[:length,[10,11],:].permute(1,0,2)
    geom=torch.as_tensor(sup['geometry'],device=device,dtype=joints.dtype).reshape(2,6)
    points=support_point_positions(ankle,toe,geom) # [side,T,3 support,xyz]
    idx,mask=contact_transition_mask(sup,length,device)
    return points,idx,mask

def contact_speed(joints,sup,length):
    p,idx,mask=support_xyz(joints,sup,length)
    vel=(p[:,1:]-p[:,:-1])*FPS
    vals=[]
    for side in range(2):
        ids=mask[side].nonzero(as_tuple=True)[0]
        if len(ids): vals.append(vel[side,ids,idx[side,ids]])
    if not vals: return joints.new_tensor(float('nan'))
    v=torch.cat(vals,dim=0)
    return torch.sqrt(v.square().sum(-1).mean())

def direct_correction(joints_np,sup,length,fraction,max_shift=.50):
    x0=torch.as_tensor(joints_np[:length],dtype=torch.float32,device=DEVICE)
    x=x0.detach().clone()
    target=None;initial=None;total_shift=0.0;mask=torch.zeros_like(x);mask[:,ADJUST]=1.0
    with torch.no_grad(): initial=float(contact_speed(x,sup,length))
    if not np.isfinite(initial):return x.cpu().numpy(),initial,initial,0.0,False
    target=initial*(1.0-fraction)
    # Repeated exact nonlinear line searches along the current coordinate-gradient
    # direction; no latent/AE/network weights are updated. This is a new explicit
    # Arm-E-style reconstruction because the historical optimizer is unavailable.
    for _ in range(80):
        x=x.detach().requires_grad_(True)
        score=contact_speed(x,sup,length)
        if not torch.isfinite(score) or float(score.detach())<=target:break
        if not score.requires_grad:break
        grad=torch.autograd.grad(score,x)[0]*mask
        norm=torch.linalg.vector_norm(grad)
        if not torch.isfinite(norm) or float(norm)<1e-12:break
        direction=-grad/norm
        best=None
        for alpha in (0.001,0.003,0.01,0.03,0.1,0.25):
            if total_shift+alpha>max_shift:continue
            candidate=(x.detach()+alpha*direction).detach()
            with torch.no_grad(): val=float(contact_speed(candidate,sup,length))
            if np.isfinite(val) and val < float(score.detach())-1e-9 and (best is None or val<best[0]):
                best=(val,alpha,candidate)
        if best is None:break
        best_val,alpha,candidate=best
        if best_val<=target:
            lo,hi=0.0,alpha
            for _ in range(28):
                mid=.5*(lo+hi);test=(x.detach()+mid*direction).detach()
                with torch.no_grad():v=float(contact_speed(test,sup,length))
                if v>target:lo=mid
                else:hi=mid
            alpha=hi;candidate=(x.detach()+alpha*direction).detach()
            x=candidate;total_shift+=alpha;break
        x=candidate;total_shift+=alpha
    with torch.no_grad(): final=float(contact_speed(x,sup,length))
    return x.detach().cpu().numpy(),initial,final,total_shift,final<=target+1e-6

def ae_roundtrip(ae,features,mean,std,device):
    length=len(features);pad=(4-length%4)%4
    phys=np.asarray(features,dtype=np.float32)
    norm=(phys-mean)/std
    if pad:norm=np.concatenate([norm,np.repeat(norm[-1:],pad,axis=0)],axis=0)
    x=torch.as_tensor(norm[None],device=device,dtype=torch.float32)
    with torch.no_grad(): y=ae.decode(ae.encode(x))[0,:length]
    return (y*torch.as_tensor(std,device=device)+torch.as_tensor(mean,device=device)).cpu().numpy()

def geometry_metrics(j0,j,sup,length):
    a=torch.as_tensor(j0[:length],dtype=torch.float32,device=DEVICE);b=torch.as_tensor(j[:length],dtype=torch.float32,device=DEVICE)
    root=float(torch.sqrt((b[:,0]-a[:,0]).square().sum(-1).mean()).item())
    body=[0,3,6,9,12,13,14,15,16,17,18,19,20,21]
    legs=[1,2,4,5]
    noncontact=float(torch.sqrt((b[:,body]-a[:,body]).square().sum(-1).mean()).item())
    leg_move=float(torch.sqrt((b[:,legs]-a[:,legs]).square().sum(-1).mean()).item())
    b0=np.linalg.norm(j0[:length,[i for i,_ in BONES]]-j0[:length,[k for _,k in BONES]],axis=-1)
    b1=np.linalg.norm(j[:length,[i for i,_ in BONES]]-j[:length,[k for _,k in BONES]],axis=-1)
    bone_rms=float(np.sqrt(np.mean((b1-b0)**2)));bone_max=float(np.max(np.abs(b1-b0)))
    points,idx,mask=support_xyz(b,sup,length)
    floor_pen=float(torch.relu(-points[...,1]).mean().item())
    # fixed posterior support-level residual during sticking frames
    states=torch.as_tensor(sup['contact_states'],device=DEVICE,dtype=torch.long)[:,:length]
    levels=torch.as_tensor(sup['support_heights'],device=DEVICE,dtype=torch.float32)[:,:length]
    height=[]
    for side in range(2):
        fi=torch.arange(length,device=DEVICE); si=torch.full((length,),-1,device=DEVICE,dtype=torch.long)
        for state,s in STICK_TO_SUPPORT.items():si[states[side]==state]=s
        active=si>=0
        if active.any():height.append(points[side,fi[active],si[active],1]-levels[side,active])
    contact_height=float(torch.cat(height).abs().mean().item()) if height else float('nan')
    # heading displacement is wrap-safe, based on accumulated RIC yaw.
    feet_pos=b[:,[7,8,10,11]]
    all_speed=float(torch.linalg.vector_norm(torch.diff(feet_pos,dim=0)*FPS,dim=-1).mean().item())
    state=sup['contact_states']
    if torch.is_tensor(state):state=state.detach().cpu().numpy()
    state=np.asarray(state)[:,:length]
    swing=[]
    for side in range(2):
        ti=np.flatnonzero(state[side]==0)
        ti=ti[(ti>0)&(ti<length-1)]
        if len(ti):
            ids=[side,side+2]
            vv=torch.diff(b[:,[7,8,10,11]],dim=0)*FPS
            swing.append(torch.linalg.vector_norm(vv[torch.as_tensor(ti-1,device=DEVICE)][:,ids],dim=-1).reshape(-1))
    swing_speed=float(torch.cat(swing).mean().item()) if swing else float('nan')
    return {'root_position_rmse_m':root,'noncontact_body_displacement_rmse_m':noncontact,'thigh_knee_displacement_rmse_m':leg_move,'bone_length_change_rms_m':bone_rms,'bone_length_change_max_m':bone_max,'support_floor_penetration_mean_m':floor_pen,'fixed_contact_height_abs_mean_m':contact_height,'all_foot_joint_speed_m_s_mean':all_speed,'air_state_foot_speed_m_s_mean':swing_speed}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reference',type=Path,default=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz'));ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--panel-seed',type=int,default=91427);ap.add_argument('--b6-seed',type=int,default=8137);ap.add_argument('--max-shift-m',type=float,default=.50);a=ap.parse_args()
    global DEVICE
    DEVICE=torch.device(a.device);torch.set_num_threads(2)
    z=np.load(a.reference,allow_pickle=False);eval_mean=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32);eval_std=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    train_root=Path('/disk4/jaehoon/HumanML3D');mean=np.load(train_root/'Mean.npy').astype(np.float32);std=np.load(train_root/'Std.npy').astype(np.float32)
    selected,split=select_panel(z['categories'],a.panel_seed)
    ae_ckpt=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False)
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(ae_ckpt['ae'],strict=True);ae.to(DEVICE).eval().requires_grad_(False)
    b6_path=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
    b6=load_b6_model(DEVICE,checkpoint=b6_path).eval()
    rows=[];arrays={k:[] for k in ['B0_features','B1_coord25_features','B2_ae_B0_features','B3_ae_B1_features','B0_joints','B1_coord25_joints','B2_ae_B0_joints','B3_ae_B1_joints','contact_states','support_heights','geometry']}
    for panel_idx in selected:
        length=int(z['lengths'][panel_idx]);physical=z['normalized_motions'][panel_idx,:length]*eval_std+eval_mean
        j0=recover_from_ric_torch(torch.as_tensor(physical[None],device=DEVICE)).squeeze(0).detach().cpu().numpy()
        sup=fixed_path(j0,b6,a.b6_seed+int(panel_idx))
        b0speed=float(contact_speed(torch.as_tensor(j0,device=DEVICE,dtype=torch.float32),sup,length))
        b2feat=ae_roundtrip(ae,physical,mean,std,DEVICE);j2=recover_from_ric_torch(torch.as_tensor(b2feat[None],device=DEVICE)).squeeze(0).detach().cpu().numpy()
        target_rows={}
        for frac in [.10,.25,.50]:
            j1,s0,s1,alpha,ok=direct_correction(j0,sup,length,frac,a.max_shift_m)
            feat1=ric_to_hml67(physical,j1)
            feat3=ae_roundtrip(ae,feat1,mean,std,DEVICE)
            j3=recover_from_ric_torch(torch.as_tensor(feat3[None],device=DEVICE)).squeeze(0).detach().cpu().numpy()
            s2=float(contact_speed(torch.as_tensor(j2,device=DEVICE),sup,length))
            s3=float(contact_speed(torch.as_tensor(j3,device=DEVICE),sup,length))
            denom=s2-s1 if False else b0speed-s1
            rho=(s2-s3)/denom if denom>1e-8 else float('nan')
            row={'panel_index':int(panel_idx),'motion_id':str(z['motion_ids'][panel_idx]),'category':str(z['categories'][panel_idx]),'length':length,'split':split[int(panel_idx)],'b6_seed':a.b6_seed+int(panel_idx),'target_reduction_fraction':frac,'direct_target_met':ok,'B0_contact_speed_m_s':b0speed,'B1_contact_speed_m_s':s1,'B2_AE_B0_contact_speed_m_s':s2,'B3_AE_B1_contact_speed_m_s':s3,'AE_correction_retention_rho':rho,'coordinate_step_l2_m':alpha}
            for cond,jj in [('B0',j0),('B1',j1),('B2',j2),('B3',j3)]:
                row.update({f'{cond}_{k}':v for k,v in geometry_metrics(j0,jj,sup,length).items()})
            row.update({f'B3_vs_B2_{k}':v for k,v in geometry_metrics(j2,j3,sup,length).items()})
            # Same baseline/AE controls repeated per target are retained for straightforward pairing.
            target_rows[frac]=row
            if frac==.25:
                for name,val in [('B0_features',physical),('B1_coord25_features',feat1),('B2_ae_B0_features',b2feat),('B3_ae_B1_features',feat3),('B0_joints',j0),('B1_coord25_joints',j1),('B2_ae_B0_joints',j2),('B3_ae_B1_joints',j3)]: arrays[name].append(val)
                arrays['contact_states'].append(np.asarray(sup['contact_states']))
                arrays['support_heights'].append(np.asarray(sup['support_heights']))
                arrays['geometry'].append(np.asarray(sup['geometry']).reshape(2,6))
        rows.extend(target_rows.values())
        print(json.dumps({'panel_index':int(panel_idx),'category':str(z['categories'][panel_idx]),'split':split[int(panel_idx)],'B0_speed':b0speed,'targets_met':{str(q):target_rows[q]['direct_target_met'] for q in target_rows}}),flush=True)
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'coordinate_transfer_per_motion.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # The panel lengths vary. Save padded feature/joint arrays with explicit lengths.
    lengths=np.asarray([int(z['lengths'][i]) for i in selected],np.int32);nmax=int(max(lengths))
    packed={}
    for k,seqs in arrays.items():
        if k=='geometry':
            packed[k]=np.asarray(seqs,dtype=np.float32);continue
        if k in {'contact_states','support_heights'}:
            shape=(len(seqs),2,nmax); fill=-1 if k=='contact_states' else np.nan
            arr=np.full(shape,fill,dtype=np.int16 if k=='contact_states' else np.float32)
            for i,x in enumerate(seqs):arr[i,:,:x.shape[1]]=x
            packed[k]=arr;continue
        d=seqs[0].shape[-1] if seqs[0].ndim==2 else seqs[0].shape[-2:]
        if seqs[0].ndim==2:
            arr=np.zeros((len(seqs),nmax,67),np.float32)
            for i,x in enumerate(seqs):arr[i,:len(x)]=x
        else:
            arr=np.zeros((len(seqs),nmax,22,3),np.float32)
            for i,x in enumerate(seqs):arr[i,:len(x)]=x
        packed[k]=arr
    np.savez_compressed(a.output/'coordinate_transfer_arrays.npz',**packed,lengths=lengths,panel_indices=selected,motion_ids=z['motion_ids'][selected],categories=z['categories'][selected],split=np.asarray([split[int(i)] for i in selected]))
    manifest={'reference':str(a.reference),'panel_seed':a.panel_seed,'b6_seed_base':a.b6_seed,'device':str(DEVICE),'panel_indices':selected.tolist(),'split':{str(k):v for k,v in split.items()},'target_fractions':[.1,.25,.5],'correction_definition':'single direct gradient direction of fixed-path B6 support-point velocity RMS in world coordinates, only indices [4,5,7,8,10,11] updated; scalar line search for exact target, root and other joints fixed; NOT exact historical Arm E','AE_checkpoint':'/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar','B6_checkpoint':str(b6_path),'fps':20,'outputs':{'per_motion':'coordinate_transfer_per_motion.csv','arrays':'coordinate_transfer_arrays.npz'}}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
