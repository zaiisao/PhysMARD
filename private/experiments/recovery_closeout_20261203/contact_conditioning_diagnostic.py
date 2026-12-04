#!/usr/bin/env python3
"""Bounded validation-only paired teacher-path vs text-prior-path diagnostic."""
import json, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

SRC=Path('/tmp/physmard_validation_source_20261203');sys.path.insert(0,str(SRC))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.contact_cvae import TextContactPrior, sample_geometry_prior
from utils.contact_teacher import ContactTeacher
from models.foot_contact.source.model import support_point_positions, foot_frame
from utils.motion_process import recover_from_ric

ROOT=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets')
DATA=Path('/disk4/jaehoon/HumanML3D')
CKPT=Path('/disk4/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/checkpoints/t2m')
PRIOR_CKPT=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/contact_prior/contact_prior_best.pt')
TEACHER_CKPT=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
PANEL=Path('/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203/dev_panel_256.json')
OUT=ROOT/'contact_conditioning_diagnostic'
ARM='z0u_A_control'; SEED=20261204
SELECTED=[3,8,13,2,16,21,0,6,67,5,43,10,25,35,160,197]
STATE_NAMES=['airborne','flat_sticking','flat_sliding','forefoot_sticking','forefoot_sliding','toe_tip_sticking','toe_tip_sliding']
SUPPORT=torch.tensor(((0,0,0),(1,1,0),(1,1,0),(0,1,0),(0,1,0),(0,0,1),(0,0,1)))

def seed(v):random.seed(v);np.random.seed(v);torch.manual_seed(v);torch.cuda.manual_seed_all(v)

def path_metrics(paths,lengths):
    # paths [N,2,T], count state/time over both feet.
    occ=np.zeros(7); trans=np.zeros((7,7)); dwell=[]; airborne_runs=[]; stick_runs=[]; slide_runs=[]
    for n,p in enumerate(paths):
        L=int(lengths[n])
        for side in range(2):
            x=np.asarray(p[side,:L],int);occ+=np.bincount(x,minlength=7)
            if L>1:
                np.add.at(trans,(x[:-1],x[1:]),1)
            a=0
            while a<L:
                b=a+1
                while b<L and x[b]==x[a]:b+=1
                dur=b-a
                if x[a]!=0:dwell.append(dur/20)
                if x[a]==0:airborne_runs.append(dur/20)
                if x[a] in (1,3,5):stick_runs.append(dur/20)
                if x[a] in (2,4,6):slide_runs.append(dur/20)
                a=b
    occ=occ/max(float(sum(lengths))*2,1)
    trans=trans/max(trans.sum(),1)
    def desc(v):
        if not v:return {'n':0,'mean_seconds':None,'median_seconds':None,'p90_seconds':None}
        a=np.asarray(v);return {'n':int(len(a)),'mean_seconds':float(a.mean()),'median_seconds':float(np.median(a)),'p90_seconds':float(np.quantile(a,.9))}
    return {'state_occupancy':dict(zip(STATE_NAMES,occ.tolist())),'transition_frequency':trans.tolist(),
            'contact_dwell':desc(dwell),'airborne_dwell':desc(airborne_runs),'sticking_dwell':desc(stick_runs),'sliding_dwell':desc(slide_runs)}

def get_joints(norm,lengths,mean,std):
    physical=norm*std[None,None,:]+mean[None,None,:]
    return recover_from_ric(torch.as_tensor(physical,device=norm.device,dtype=torch.float32),22)

def conditioned_metrics(norm,lengths,geometry,states,mean,std,dt=.05):
    joints=get_joints(norm,lengths,mean,std);B,FN=joints.shape[:2];dev=joints.device;dtype=joints.dtype
    ankle=torch.stack((joints[:,:,7],joints[:,:,8]),dim=1);toe=torch.stack((joints[:,:,10],joints[:,:,11]),dim=1)
    points=support_point_positions(ankle.reshape(B*2,FN,3),toe.reshape(B*2,FN,3),geometry.reshape(B*2,6)).reshape(B,2,FN,3,3)
    table=SUPPORT.to(device=dev,dtype=dtype);valid=torch.arange(FN,device=dev)[None,:]<lengths[:,None]
    hgate=table[states]*valid[:,None,:,None]
    h=((points[...,1]**2/0.02**2)*hgate).sum((1,2,3))
    _,_,_,pitch=foot_frame(ankle.reshape(B*2,FN,3),toe.reshape(B*2,FN,3));pitch=pitch.reshape(B,2,FN)
    targets=torch.tensor((0,0,0,.35,.35,.65,.65),device=dev,dtype=dtype)[states]
    pe=torch.atan2(torch.sin(pitch-targets),torch.cos(pitch-targets));pgate=(states!=0)&valid[:,None]
    p=((pe/0.2)**2*pgate).sum((1,2))
    horiz=points[...,(0,2)];vel=torch.zeros_like(horiz);vel[:,:,1:]=(horiz[:,:,1:]-horiz[:,:,:-1])/dt
    stick=torch.tensor((1,3,5),device=dev);same=(states[:,:,1:]==states[:,:,:-1]) & (states[:,:,1:,None]==stick).any(-1) & valid[:,None,1:]&valid[:,None,:-1]
    vgate=torch.zeros_like(hgate);vgate[:,:,1:]=table[states[:,:,1:]]*same[...,None]
    v=(((vel/0.15)**2)*vgate[...,None]).sum((1,2,3,4))
    clearance=points.min(-2).values[...,1]
    air=(states==0)&valid[:,None]
    cvals=clearance[air]
    return {'eq9_proxy_contact_residual_sums':{'height':h.cpu().tolist(),'pitch':p.cpu().tolist(),'sticking_velocity':v.cpu().tolist()},
            'airborne_requested_clearance_m':{'n':int(cvals.numel()),'mean':float(cvals.mean().item()) if cvals.numel() else None,
                'p10':float(torch.quantile(cvals,.1).item()) if cvals.numel() else None,'median':float(cvals.median().item()) if cvals.numel() else None,
                'p90':float(torch.quantile(cvals,.9).item()) if cvals.numel() else None,'fraction_above_2cm':float((cvals>.02).float().mean().item()) if cvals.numel() else None}}

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    device=torch.device('cuda:2');seed(SEED)
    panel=json.loads(PANEL.read_text())['items'];rows=[panel[i] for i in SELECTED]
    zref=np.load(ROOT/'dev_generated/validation_reference_panel_256.npz')
    ids=np.array(SELECTED); lengths=torch.tensor([r['frames']//4 for r in rows],device=device,dtype=torch.long)
    motion_lengths=torch.tensor([r['frames'] for r in rows],device=device,dtype=torch.long)
    ref=torch.as_tensor(zref['normalized_motions'][ids],device=device,dtype=torch.float32)
    mean=np.load(SRC/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32);std=np.load(SRC/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    seed(SEED+10);teacher=ContactTeacher(device,TEACHER_CKPT)
    g_teacher,s_teacher,_=teacher(ref,motion_lengths,torch.as_tensor(mean,device=device),torch.as_tensor(std,device=device))
    print('teacher_reference_paths_ready',flush=True)

    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(CKPT/'AE/model/latest.tar',map_location='cpu',weights_only=False)['ae'],strict=True);ae=ae.to(device).eval().requires_grad_(False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',prediction='xstart',contact_conditioning=True)
    ck=torch.load(CKPT/ARM/'model/latest.tar',map_location='cpu',weights_only=False);state=ck.get('ema_mardm',ck.get('mardm'))
    missing,unexpected=model.load_state_dict(state,strict=False)
    if unexpected or any(not k.startswith(('clip_model.','contact_adapter.')) for k in missing):raise RuntimeError(f'checkpoint mismatch {missing} {unexpected}')
    if any(k.startswith('contact_adapter.') for k in missing):model.contact_adapter.zero_output()
    model=model.to(device).eval()
    print('A_model_ready',flush=True)
    prior=TextContactPrior().to(device).eval();prior.load_state_dict(torch.load(PRIOR_CKPT,map_location=device,weights_only=False)['prior'])
    captions=[r['caption'] for r in rows];text=model.encode_text(captions)
    print('prior_ready_text_encoded',text.device,flush=True)
    # Existing prior takes text only (no geometry input); shared teacher-sampled g
    # makes geometry identical between these two diagnostic generation conditions.
    seed(SEED+11);s_prior=prior.sample(text,4*lengths,generator=torch.Generator(device=device).manual_seed(SEED+11))
    max_frames=4*int(lengths.max());s_teacher=s_teacher[:,:,:max_frames];s_prior=F.pad(s_prior,(0,max_frames-s_prior.shape[-1]))
    outs={}
    for label,states in [('teacher_path',s_teacher),('text_prior_path',s_prior)]:
        seed(SEED+100)
        print('generating',label,g_teacher.device,states.device,lengths.device,flush=True)
        latent=model.generate(captions,lengths,timesteps=18,cond_scale=4.5,temperature=1.0,geometry=g_teacher,contact_states=states)
        print('generated',label,latent.device,flush=True)
        decoded=ae.decode(latent).float()
        train_mean=torch.as_tensor(np.load(DATA/'Mean.npy'),device=device);train_std=torch.as_tensor(np.load(DATA/'Std.npy'),device=device)
        denorm=decoded*train_std[None,:,None]+train_mean[None,:,None]
        denorm=denorm.transpose(1,2)[:,:,:67]
        eval_norm=(denorm-torch.as_tensor(mean,device=device)[None,None,:])/torch.as_tensor(std,device=device)[None,None,:]
        outs[label]=eval_norm.cpu().numpy()
        print('decoded',label,flush=True)

    # Actual generated-motion contact is assessed independently with the same frozen B6 teacher.
    seed(SEED+200);gt_teacher=ContactTeacher(device,TEACHER_CKPT)
    g_gen={};s_gen={}
    for label,arr in outs.items():
        g_gen[label],s_gen[label],_=gt_teacher(torch.as_tensor(arr,device=device),motion_lengths,torch.as_tensor(mean,device=device),torch.as_tensor(std,device=device))
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/'paired_teacher_vs_prior_dev16.npz',teacher_conditioned=outs['teacher_path'],prior_conditioned=outs['text_prior_path'],
        reference=ref.cpu().numpy(),lengths=motion_lengths.cpu().numpy(),geometry=g_teacher.cpu().numpy(),teacher_states=s_teacher.cpu().numpy(),prior_states=s_prior.cpu().numpy(),
        teacher_inferred_teacher_conditioned=s_gen['teacher_path'].cpu().numpy(),teacher_inferred_prior_conditioned=s_gen['text_prior_path'].cpu().numpy(),panel_indices=ids)
    report={'scope':'16 fixed HumanML3D validation items; no training; paired A 12k EMA inference; direct-xstart, 18 DDIM steps, CFG 4.5, temperature 1.0. Teacher path is diagnostic only, not text-only benchmark.','device':torch.cuda.get_device_name(device),
        'selected_items':[{'panel_index':int(i),'motion_id':r['motion_id'],'caption':r['caption'],'category':r['category']} for i,r in zip(ids,rows)],
        'condition_design':'same per-item B6 posterior geometry and paired sampler RNG for both generations; only the supplied coherent state path differs. Current TextContactPrior implementation receives text only and is not geometry conditioned.',
        'teacher_reference_paths':path_metrics(s_teacher.cpu().numpy(),motion_lengths.cpu().numpy()),'text_prior_paths':path_metrics(s_prior.cpu().numpy(),motion_lengths.cpu().numpy()),
        'generated_motion_teacher_inferred_paths':{k:path_metrics(v.cpu().numpy(),motion_lengths.cpu().numpy()) for k,v in s_gen.items()},
        'teacher_conditioned_output':conditioned_metrics(torch.as_tensor(outs['teacher_path'],device=device),motion_lengths,g_teacher,s_teacher,torch.as_tensor(mean,device=device),torch.as_tensor(std,device=device)),
        'text_prior_conditioned_output':conditioned_metrics(torch.as_tensor(outs['text_prior_path'],device=device),motion_lengths,g_teacher,s_prior,torch.as_tensor(mean,device=device),torch.as_tensor(std,device=device)),
        'interpretation_limit':'State-path sample size is 16 and one sampled path per condition; B6 teacher marginals and generated motion are learned proxies. Motion-level intervals are not training-seed replication.'}
    (OUT/'contact_conditioning_diagnostic.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
