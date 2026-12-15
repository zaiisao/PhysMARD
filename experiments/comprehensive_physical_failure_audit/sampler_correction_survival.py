#!/usr/bin/env python3
"""Branch native MAR/DDPM from completed clean-motion MAR states.

At selected MAR boundaries, the current state contains an x0 estimate for every
valid token. A fixed-intent, frozen-AE support correction is encoded, then only
tokens that will remain frozen in subsequent MAR iterations are replaced. The
remaining tokens continue through the unchanged native DDPM/MAR path. No model
parameters are updated and all downstream diffusion draws are paired.
"""
import argparse, csv, hashlib, json, random, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'experiments/comprehensive_physical_failure_audit'))
sys.path.insert(0,str(ROOT/'experiments/contact_conditioning_recovery'))
from models.AE import AE_models
from models.PhysMARD import PhysMARD, physmard_manuscript
from utils.motion_process import recover_from_ric
from utils.train_utils import lengths_to_mask, cosine_schedule
from latent_support_projection import world_to_ric, bone_lengths
from smooth_support_projection import smooth_field
from oracle_support_ik import points

BASE=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204')
BASE_CKPT=BASE/'runs/t2m/S2-B/model/it003000.tar'
P0=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
COND=BASE/'evaluation_teacher_conditioned_dev256_v3/p3_conditions.npz'
PANEL=ROOT/'private/experiments/recovery_closeout_20261203/dev_panel_256.json'
DATA=Path('/disk4/jaehoon/HumanML3D')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def load_state():
    ck=torch.load(BASE_CKPT,map_location='cpu',weights_only=False)
    state={k:v.clone() for k,v in ck['ema_mardm'].items()}
    for k,v in ck['mardm'].items():
        if k.startswith('contact_adapter.state_') or k.startswith('contact_adapter.ordered_state_') or '.contact_cross_attn.' in k:
            state[k]=v.clone()
    delta=torch.load(P0,map_location='cpu',weights_only=False)
    state.update(delta['ema_contact'])
    return state,delta

def metrics(j,states,g,interval=None):
    n=len(j);g=torch.as_tensor(g,dtype=torch.float64).reshape(2,6)
    ankles=torch.as_tensor(j[:,[7,8]],dtype=torch.float64).permute(1,0,2)
    toes=torch.as_tensor(j[:,[10,11]],dtype=torch.float64).permute(1,0,2)
    pts=__import__('models.foot_contact.source.model',fromlist=['support_point_positions']).support_point_positions(ankles,toes,g).numpy()
    speeds=[]
    for side in range(2):
        stick=np.isin(states[side,:n],[1,3,5]);sup=np.where(states[side,:n]>=5,2,1)
        valid=stick[:-1]&stick[1:]&(sup[:-1]==sup[1:]);ii=np.flatnonzero(valid)
        if len(ii):speeds.extend(np.linalg.norm((pts[side,ii+1,sup[ii+1]][:,[0,2]]-pts[side,ii,sup[ii]][:,[0,2]])*20,axis=-1))
    allp=pts[:,:n,:,1]
    def geometric_speed(lo=0,hi=None,side_only=None):
        hi=n if hi is None else min(n,int(hi));lo=max(0,int(lo));vals=[]
        sides=range(2) if side_only is None else (side_only,)
        for side in sides:
            for landmark in range(3):
                q=pts[side,lo:hi,landmark]
                if len(q)<2:continue
                valid=(q[:-1,1]<=.05)&(q[1:,1]<=.05)
                if valid.any():vals.extend(np.linalg.norm(np.diff(q[:,[0,2]],axis=0)[valid]*20,axis=-1))
        return float(np.mean(vals)) if vals else float('nan'),len(vals)
    near_speed,near_count=geometric_speed()
    near_left_interval=near_right_interval=float('nan')
    if interval is not None:
        ilo,ihi=interval
        near_left_interval,_=geometric_speed(ilo,ihi,0)
        near_right_interval,_=geometric_speed(ilo,ihi,1)
    links=bone_lengths(j)
    roottravel=float(np.linalg.norm(np.diff(j[:,0][:,[0,2]],axis=0),axis=-1).sum())
    leg=[]
    for u,v in ((1,4),(4,7),(7,10),(2,5),(5,8),(8,11)):
        leg.append(np.linalg.norm(j[:,u]-j[:,v],axis=-1))
    return {
        'support_speed_mps':float(np.mean(speeds)) if speeds else float('nan'),
        'geometric_near_ground_speed_mps':near_speed,
        'geometric_near_ground_transition_count':near_count,
        'geometric_near_ground_left_interval_speed_mps':near_left_interval,
        'geometric_near_ground_right_interval_speed_mps':near_right_interval,
        'root_travel_m':roottravel,
        'swing_speed_mps':float(np.mean([np.linalg.norm(np.diff(j[:,a],axis=0)*20,axis=-1).mean() for a in (7,8,10,11)])),
        'pose_amplitude_m':float(np.sqrt(np.mean((j[:,1:]-j[:,0:1]-(j[:,1:]-j[:,0:1]).mean(axis=0,keepdims=True))**2))),
        'penetration_depth_m':float(np.maximum(-allp,0).mean()),
        'sticking_height_abs_m':float(np.mean(np.abs(allp))),
        'max_leg_bone_change_m':float(np.max(np.abs(np.stack(leg,axis=-1)-np.stack(leg,axis=-1)[0:1]))),
    }

def snapshot_rng():
    return (random.getstate(),np.random.get_state(),torch.random.get_rng_state().clone(),[x.clone() for x in torch.cuda.get_rng_state_all()])

def restore_rng(s):
    random.setstate(s[0]);np.random.set_state(s[1]);torch.random.set_rng_state(s[2]);torch.cuda.set_rng_state_all(s[3])

@torch.no_grad()
def continuation(model,cond_vec,contact,padding,m_lens,latents,schedule,start,total,temperature=1.):
    b,l,_=latents.shape;snaps={}
    times=torch.linspace(0,1,total,device=latents.device)
    for k in range(start,total):
        timestep=times[k]
        p=cosine_schedule(timestep)
        num_masked=(p*m_lens).round().clamp(min=1)
        order=schedule.argsort(dim=1);ranks=order.argsort(dim=1)
        is_mask=ranks<num_masked.unsqueeze(-1)
        latents=torch.where(is_mask.unsqueeze(-1),model.mask_latent.repeat(b,l,1),latents)
        logits=model.forward_with_CFG(latents,cond_vector=cond_vec,padding_mask=padding,cfg=4.5,
            mask=is_mask,force_mask=False,hard_pseudo_reorder=False,contact=contact)
        latents=torch.where(is_mask.unsqueeze(-1),logits,latents)
        schedule=schedule.masked_fill(~is_mask,1e5)
        snaps[k]=(latents.detach().clone(),schedule.detach().clone(),snapshot_rng())
    return latents,snaps

def decode_world(ae,lat,mean,std,n):
    with torch.no_grad():
        feat=PhysMARD.decoder_time_major(ae.decode(lat.permute(0,2,1))).float()*std[None,None]+mean[None,None]
        world=recover_from_ric(feat,22)[0,:n].detach().cpu().numpy()
    return feat,world

def apply_correction(ae,lat,states,g,mean,std,n,valid,frozen,interval=None,other_tol=.005,bone_tol=.01):
    feat,base=decode_world(ae,lat,mean,std,n)
    teacher_full,_,_=smooth_field(base,states,g,n,rho=20.)
    target=world_to_ric(torch.as_tensor(teacher_full,device=lat.device,dtype=torch.float32),feat[0])
    target_norm=(target-mean[None,None])/std[None,None]
    with torch.no_grad(): zt=ae.encode(target_norm).transpose(1,2)
    # Only tokens that remain frozen after the next discrete reveal decision
    # are eligible for replacement. Pending tokens keep their native values.
    z0=lat.detach();mask=frozen[...,None]
    base_metrics=metrics(base,states,g,interval);base_bones=bone_lengths(base)
    non=np.array([q for q in range(22) if q not in (4,5,7,8,10,11)])
    candidates=[]
    for alpha in np.linspace(0,1,9):
        cand=torch.where(mask,z0+float(alpha)*(zt-z0),z0)
        _,j=decode_world(ae,cand,mean,std,n);m=metrics(j,states,g,interval)
        root=float(np.sqrt(np.mean((j[:,0]-base[:,0])**2)))
        other=float(np.sqrt(np.mean((j[:,non]-base[:,non])**2)))
        bone=float(np.max(np.abs(bone_lengths(j)-base_bones)))
        gain=1-m['support_speed_mps']/(base_metrics['support_speed_mps']+1e-12)
        feasible=root<=other_tol and other<=other_tol and bone<=bone_tol
        if feasible and alpha>0 and gain>=.05:candidates.append((float(alpha),cand,j,m,root,other,bone,gain))
    if not candidates:
        return z0,dict(alpha=0.,accepted=False,base=base_metrics,immediate=base_metrics,
                       root_rmse_m=0.,noncontact_rmse_m=0.,max_bone_change_m=0.,immediate_reduction=0.)
    alpha,cand,j,m,root,other,bone,gain=max(candidates,key=lambda x:x[0])
    return cand,dict(alpha=alpha,accepted=True,base=base_metrics,immediate=m,
                     root_rmse_m=root,noncontact_rmse_m=other,max_bone_change_m=bone,
                     immediate_reduction=gain)

def continue_from(model,cond_vec,contact,padding,m_lens,lat,sched,rng,start,total):
    restore_rng(rng)
    out,_=continuation(model,cond_vec,contact,padding,m_lens,lat.clone(),sched.clone(),start,total)
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:0');ap.add_argument('--motions',type=int,default=5)
    ap.add_argument('--panel-indices',type=int,nargs='+',default=None,
                    help='Optional explicit dev-panel indices for a disjoint source screen')
    ap.add_argument('--seeds',type=int,nargs='+',default=[2026121618])
    ap.add_argument('--stages',type=int,nargs='+',default=[3,8,13])
    ap.add_argument('--output',default='/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/offline_oracle_support_20261216/sampler_correction_survival')
    a=ap.parse_args();dev=torch.device(a.device)
    if dev.type=='cuda':torch.cuda.set_device(dev)
    torch.set_num_threads(4)
    conds=np.load(COND,allow_pickle=False);panel=json.loads(PANEL.read_text())['items']
    # Deterministic stratification across available panel categories.
    groups={c:[i for i,x in enumerate(panel) if str(x['category']).lower()==c] for c in {str(x['category']).lower() for x in panel}}
    cats=[c for c in ('stationary','walking','running','jumping','dancing') if groups.get(c)]
    # Round-robin categories and spread multiple picks within each category.
    # The initial five-motion screen therefore chooses one representative per
    # category, while larger panels do not silently collapse back to five.
    if a.panel_indices is not None:
        if len(set(a.panel_indices))!=len(a.panel_indices):raise ValueError('Duplicate --panel-indices')
        if min(a.panel_indices)<0 or max(a.panel_indices)>=len(panel):raise ValueError('--panel-indices outside panel')
        chosen=sorted(a.panel_indices)
    elif a.motions > sum(len(v) for v in groups.values()):
        raise ValueError(f"Requested {a.motions} motions from a panel with only {sum(len(v) for v in groups.values())} entries")
    else:
        chosen=[]
        for c in cats:
            count=(a.motions + len(cats)-1-cats.index(c))//len(cats)
            if count > len(groups[c]):
                raise ValueError(f"Requested {count} {c} motions, only {len(groups[c])} available")
            positions=np.linspace(0,len(groups[c])-1,count,dtype=int) if count>1 else [len(groups[c])//2]
            chosen.extend(groups[c][int(pos)] for pos in positions)
        chosen=sorted(chosen)
    ckpt_state,delta=load_state()
    model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,
        contact_conditioning=True,contact_attention_mode='aligned_local',physics_weighting='inverse_variance',
        physics_mask='full',physics_ddim_steps=0,c_pidm=0.,use_penetration=False).to(dev).eval()
    missing,unexpected=model.load_state_dict(ckpt_state,strict=False)
    bad=[k for k in missing if not k.startswith('clip_model.') and 'ordered_state_projection.' not in k]
    if bad or unexpected:raise RuntimeError(f'P0/H2 state mismatch: missing={bad} unexpected={unexpected}')
    ae=AE_models['AE_Model'](input_width=67).to(dev).eval()
    ack=torch.load(AE_PATH,map_location='cpu',weights_only=False);ae.load_state_dict(ack['ae'],strict=True);ae.requires_grad_(False)
    mean=torch.as_tensor(np.load(DATA/'Mean.npy').astype('f'),device=dev);std=torch.as_tensor(np.load(DATA/'Std.npy').astype('f'),device=dev)
    rows=[];arrays=[];state_arrays=[];parity=[]
    for mi in chosen:
      nframe=int(conds['lengths'][mi]);L=nframe//4;n=4*L
      text=[str(panel[mi]['caption'])];ml=torch.tensor([L],device=dev,dtype=torch.long)
      geom=conds['geometry'][mi].astype('f');g=geom.reshape(2,6);gt=torch.as_tensor(geom[None],device=dev)
      natural=conds['contact_states'][mi,:,:n].astype(np.int64)
      plans,interval,_=__import__('physmard_attention_generation_probe').make_plans(natural)
      states=plans[2] # prescribed flat sticking interval on the left foot, P3 g is fixed
      st=torch.as_tensor(states[None],device=dev,dtype=torch.long)
      for seed in a.seeds:
        # Exact native generate parity against an instrumented copy before any branch.
        seed_all(seed+mi)
        with torch.no_grad():native=model.generate(text,ml,timesteps=18,cond_scale=4.5,temperature=1.,geometry=gt,contact_states=st)
        seed_all(seed+mi)
        with torch.no_grad():cond_vec=model.encode_text(text)
        padding=~lengths_to_mask(ml,L)
        contact=model.contact_tokens(gt,st,padding)
        lat=torch.where(padding.unsqueeze(-1),torch.zeros(1,L,512,device=dev),model.mask_latent.repeat(1,L,1))
        sched=torch.where(padding,1e5,torch.rand_like(padding,dtype=torch.float))
        snaps={};times=torch.linspace(0,1,18,device=dev)
        for k in range(18):
            timestep=times[k];p=cosine_schedule(timestep)
            num_masked=(p*ml).round().clamp(min=1)
            order=sched.argsort(dim=1);ranks=order.argsort(dim=1);is_mask=ranks<num_masked.unsqueeze(-1)
            lat=torch.where(is_mask.unsqueeze(-1),model.mask_latent.repeat(1,L,1),lat)
            with torch.no_grad():
                logits=model.forward_with_CFG(lat,cond_vector=cond_vec,padding_mask=padding,cfg=4.5,mask=is_mask,
                    force_mask=False,hard_pseudo_reorder=False,contact=contact)
            lat=torch.where(is_mask.unsqueeze(-1),logits,lat);sched=sched.masked_fill(~is_mask,1e5)
            if k in a.stages:
                if k+1>=18:raise ValueError('Injection stage must leave a native MAR step to continue')
                tn=times[k+1];nm=(cosine_schedule(tn)*ml).round().clamp(min=1)
                no=sched.argsort(dim=1);nr=no.argsort(dim=1);next_mask=nr<nm.unsqueeze(-1)
                frozen=(~next_mask)&(~padding)
                snaps[k]=(lat.detach().clone(),sched.detach().clone(),snapshot_rng(),frozen.detach().clone())
        parity_err=float((lat.permute(0,2,1)-native).abs().max().cpu());parity.append(dict(motion_id=str(conds['motion_ids'][mi]),seed=seed,custom_vs_native_max_abs=parity_err))
        if parity_err>1e-6:raise RuntimeError(f'instrumented/native forward parity failed {parity_err}')
        base_final_feat,base_final=decode_world(ae,lat,mean,std,n)
        baseline_metric=metrics(base_final,states,g,interval)
        for stage in a.stages:
            sl,ss,rng,frozen=snaps[stage]
            # Keep correction computation RNG-neutral; restore the exact native stream afterward.
            saved_rng=snapshot_rng()
            corrected,info=apply_correction(ae,sl,states,g,mean,std,n,~padding,frozen,interval)
            restore_rng(saved_rng)
            if info['accepted']:
                # Re-decode the actual mixed latent state that enters the next native MAR iteration.
                _,immediate_j=decode_world(ae,corrected,mean,std,n)
            else:
                _,immediate_j=decode_world(ae,sl,mean,std,n)
            final=continue_from(model,cond_vec,contact,padding,ml,corrected,ss,rng,stage+1,18)
            _,final_j=decode_world(ae,final,mean,std,n);fm=metrics(final_j,states,g,interval)
            base_speed=float(baseline_metric['support_speed_mps']);imm_speed=float(info['immediate']['support_speed_mps']);fin_speed=float(fm['support_speed_mps'])
            row=dict(motion_id=str(conds['motion_ids'][mi]),panel_index=mi,category=str(panel[mi]['category']),seed=seed,
                plan='prescribed_left_flat_stick',mar_stage=stage+1,mar_total=18,ddpm='native_50_step_p_sample_loop',
                accepted=bool(info['accepted']),selected_alpha=float(info['alpha']),
                support_speed_before_injection=float(info['base']['support_speed_mps']),support_speed_immediate=float(imm_speed),
                support_speed_native_final=base_speed,support_speed_intervened_final=fin_speed,
                immediate_speed_reduction_fraction=float(info['immediate_reduction']),
                geometric_near_ground_speed_before_injection=float(info['base']['geometric_near_ground_speed_mps']),
                geometric_near_ground_speed_immediate=float(info['immediate']['geometric_near_ground_speed_mps']),
                geometric_near_ground_speed_native_final=float(baseline_metric['geometric_near_ground_speed_mps']),
                geometric_near_ground_speed_intervened_final=float(fm['geometric_near_ground_speed_mps']),
                geometric_near_ground_left_interval_native_final=float(baseline_metric['geometric_near_ground_left_interval_speed_mps']),
                geometric_near_ground_left_interval_intervened_final=float(fm['geometric_near_ground_left_interval_speed_mps']),
                geometric_near_ground_right_interval_native_final=float(baseline_metric['geometric_near_ground_right_interval_speed_mps']),
                geometric_near_ground_right_interval_intervened_final=float(fm['geometric_near_ground_right_interval_speed_mps']),
                geometric_near_ground_terminal_delta_mps=float(fm['geometric_near_ground_speed_mps']-baseline_metric['geometric_near_ground_speed_mps']),
                geometric_near_ground_left_interval_terminal_delta_mps=float(fm['geometric_near_ground_left_interval_speed_mps']-baseline_metric['geometric_near_ground_left_interval_speed_mps']),
                geometric_near_ground_right_interval_terminal_delta_mps=float(fm['geometric_near_ground_right_interval_speed_mps']-baseline_metric['geometric_near_ground_right_interval_speed_mps']),
                terminal_speed_delta_mps=fin_speed-base_speed,
                correction_retention_ratio=float((base_speed-fin_speed)/(float(info['base']['support_speed_mps'])-imm_speed+1e-12)) if info['accepted'] else 0.,
                root_rmse_immediate_m=float(info['root_rmse_m']),noncontact_rmse_immediate_m=float(info['noncontact_rmse_m']),
                max_leg_bone_change_immediate_m=float(info['max_bone_change_m']),
                terminal_root_travel_delta_m=fm['root_travel_m']-baseline_metric['root_travel_m'],
                terminal_swing_speed_delta_mps=fm['swing_speed_mps']-baseline_metric['swing_speed_mps'],
                terminal_pose_amplitude_delta_m=fm['pose_amplitude_m']-baseline_metric['pose_amplitude_m'],
                terminal_penetration_depth_delta_m=fm['penetration_depth_m']-baseline_metric['penetration_depth_m'],
                cfg=4.5,temperature=1.,g_fixed=True,s_fixed=True)
            rows.append(row)
            arrays.append((np.pad(base_final,((0,196-n),(0,0),(0,0))),np.pad(immediate_j,((0,196-n),(0,0),(0,0))),np.pad(final_j,((0,196-n),(0,0),(0,0)))))
            state_arrays.append(np.pad(states,((0,0),(0,196-n))))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'per_case.csv').open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(out/'motions.npz',baseline_world_joints=np.stack([x[0] for x in arrays]).astype('f'),
        immediate_world_joints=np.stack([x[1] for x in arrays]).astype('f'),terminal_world_joints=np.stack([x[2] for x in arrays]).astype('f'),
        motion_ids=np.asarray([r['motion_id'] for r in rows]),panel_index=np.asarray([r['panel_index'] for r in rows]),
        seed=np.asarray([r['seed'] for r in rows]),stage=np.asarray([r['mar_stage'] for r in rows]),
        lengths=np.asarray([4*(int(conds['lengths'][r['panel_index']])//4) for r in rows]),
        states=np.stack(state_arrays).astype('int16'))
    manifest=dict(status='complete',checkpoint=str(P0),checkpoint_sha256=sha(P0),base_checkpoint=str(BASE_CKPT),base_checkpoint_sha256=sha(BASE_CKPT),
        ae_checkpoint=str(AE_PATH),ae_sha256=sha(AE_PATH),conditions=str(COND),conditions_sha256=sha(COND),
        panel=str(PANEL),device=str(dev),device_name=torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'cpu',
        selected_panel_indices=chosen,seeds=a.seeds,mar_stages=a.stages,mar_steps=18,ddpm_sampler='native respaced 50-step GaussianDiffusion.p_sample_loop; same forward_with_CFG/DiffMLPs.sample path',
        injection='at MAR boundary after complete clean latent estimates for all valid tokens; AE-decode complete estimate; fixed-intent smooth support correction; AE encode; replace only tokens not selected at next MAR iteration; continue remaining native MAR/DDPM steps',
        contact_plan='P3 geometry with left flat-stick interval from existing make_plans; prescribed proxy, not ground-truth contact',
        independent_geometric_measure='world-space support-point speed without contact-state labels; a support point is included for a transition when its height is <= 0.05 m at both frames; reports full-sequence and requested left/right interval values',
        parity=parity,forward_parity_max_abs=max(x['custom_vs_native_max_abs'] for x in parity),
        rng='prefix state captures Python, NumPy, CPU Torch, and all visible CUDA RNG states; correction restores the post-prefix RNG state before continuation',
        thresholds=dict(root_noncontact_rms_max_m=.005,max_leg_bone_delta_m=.01,min_measured_fixed_path_speed_reduction=.05),
        caveat='Single/few-motion mechanistic screen. It tests MAR-boundary correction transfer, not differentiable gradients through discrete MAR reveals. P3 plan is a prescribed proxy. Terminal response may reflect downstream conditioning on corrected frozen tokens.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status='complete',cases=len(rows),native_parity_max_abs=manifest['forward_parity_max_abs'],accepted=sum(r['accepted'] for r in rows),output=str(out)),indent=2))

if __name__=='__main__':main()
