#!/usr/bin/env python3
"""Actual direct-z0 denoiser predictions, precision calibration, and gradient probes.

No parameters are stepped. The script records checkpoint provenance and uses
actual MARDM outputs; reconstructed latent dumps are never used as predictions.
"""
import argparse, hashlib, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/'experiments'/'from_scratch'
OUT=EXP/'diagnostics'/'probabilistic_trajectory_likelihood'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
DATA=Path('/disk4/jaehoon/HumanML3D')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
CKPTS={k:Path(f'/disk2/janine/endpoint_recon_preflight/arm_{k}_96500/latest.tar') for k in 'ABC'}
TGRID=[0,1,4,9,14,24,39,49]
SIGMA_VEL_SQ=8.793241e-7
NORM_SCALE=10240.0
ENDPOINT_WEIGHT=8.0  # inverse probability from the saved trainer's k=8 of B=64 endpoint design
CAL_SEED=58107


def load_ui():
    p='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
    s=importlib.util.spec_from_file_location('ui_stage5',p); m=importlib.util.module_from_spec(s); sys.modules[s.name]=m; s.loader.exec_module(m); return m

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def get_ids():
    d=json.load(open(EXP/'diagnostics/mar_free_physical_supervision/context_probe_results.json'))
    ids=[]
    for r in d['per_motion_physics']:
        if r['condition']=='C0_recorded_latent_AE_reconstruction' and r['motion_id'] not in ids: ids.append(r['motion_id'])
    return ids

def prepare(device):
    z=np.load(REF,allow_pickle=False); ids=z['motion_ids'].tolist(); keep=get_ids(); ix=[ids.index(i) for i in keep]
    manifest=json.load(open(EXP/'diagnostics/representation_diagnostic/subset_64_manifest.json')); mm={r['motion_id']:r for r in manifest}
    evm=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'); evs=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
    tm_np=np.load(DATA/'Mean.npy'); ts_np=np.load(DATA/'Std.npy')
    motion=(z['normalized_motions'][ix]*evs+evm).astype(np.float32); lengths=z['lengths'][ix].astype(int)
    norm=((motion-tm_np)/ts_np).astype(np.float32)
    items=[{'id':mid,'caption':str(z['captions'][j]),'category':str(z['categories'][j]),'length':int(lengths[k]),'panel_index':int(z['panel_indices'][j])} for k,(mid,j) in enumerate(zip(keep,ix))]
    rng=np.random.default_rng(CAL_SEED); order=rng.permutation(len(keep)); cal=set(order[:len(keep)//2].tolist())
    return motion,lengths,norm,items,sorted(cal),[i for i in range(len(keep)) if i not in cal],torch.tensor(tm_np,device=device),torch.tensor(ts_np,device=device)

def context_input(model,z,valid,generator,kind):
    L=z.shape[1]; n=int(valid.sum())
    if kind=='all_mask':
        mask=valid.clone(); inp=model.mask_latent.repeat(1,L,1)
        return inp,mask
    # Match MAR's cosine mask-count and 10% random / 88% mask-token replacement.
    u=torch.rand((),generator=generator,device=z.device); prob=torch.cos(u*math.pi/2)
    nmask=max(1,int(torch.round(prob*n).item())); order=torch.randperm(n,generator=generator,device=z.device)
    mask=torch.zeros_like(valid); mask[0,order[:nmask]]=True
    r=torch.rand((1,L),generator=generator,device=z.device)<.1; r &= mask
    m=torch.rand((1,L),generator=generator,device=z.device)<.88; m &= mask & ~r
    inp=torch.where(r[...,None],torch.randn(z.shape,generator=generator,device=z.device),z)
    inp=torch.where(m[...,None],model.mask_latent.repeat(1,L,1),inp)
    return inp,mask

def load_runtime(device,checkpoint):
    sys.path.insert(0,str(ROOT)); sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
    from models.MARDM import MARDM_models
    from models.AE import AE_models
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(device)
    model.load_state_dict(ck['ema_mardm'],strict=False); model.eval()
    ae=AE_models['AE_Model'](input_width=67).to(device); ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']); ae.eval()
    for p in ae.parameters():p.requires_grad_(False)
    from original_raw_B6_source.inference import load_model as load_b6_model
    b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval(); b6.requires_grad_(False)
    return model,ae,b6,ck

def infer_one(model,ae,z,xnorm,caption,length,tm,ts,device,seed,context,timestep,need_grad=False):
    n=int(z.shape[1]); valid=torch.arange(n,device=device)[None,:] < (int(length)//4)
    gen=torch.Generator(device=device).manual_seed(seed)
    inp,mask=context_input(model,z,valid,gen,context)
    cond=model.encode_text([caption])
    zcond=model.forward(inp,cond,~valid,force_mask=False)
    diff=model.DiffMLPs.train_diffusion
    # Match the actual DDPM noise across context variants: MAR mask sampling
    # consumes a different number of random draws than the all-mask branch.
    noise_gen=torch.Generator(device=device).manual_seed(seed+1_000_003)
    noise=torch.randn(z.shape,generator=noise_gen,device=device,dtype=z.dtype)
    t=torch.full((z.shape[0]*z.shape[1],),int(timestep),device=device,dtype=torch.long)
    xt=diff.q_sample(z.reshape(-1,z.shape[-1]),t,noise=noise.reshape(-1,z.shape[-1]))
    predflat=model.DiffMLPs.net(xt,t,c=zcond.reshape(-1,zcond.shape[-1]))
    pred=predflat.reshape_as(z)
    # Training decodes predictions at selected positions and exact clean reference at visible positions.
    coherent=torch.where(mask[...,None],pred,z)
    coherent=torch.where(valid[...,None],coherent,torch.zeros_like(coherent))
    feats=ae.decode(coherent.permute(0,2,1))*ts+tm
    from models.endpoint_reconstruction import recover_from_ric_torch
    joints=recover_from_ric_torch(feats)
    return {'pred':pred,'mask':mask,'valid':valid,'noise':noise,'xt':xt,'t':t,'zcond':zcond,'feats':feats,'joints':joints,'coherent':coherent,'cond':cond}

def fixed_supervision(b6,ui,motion_world,length,seed):
    from models.endpoint_reconstruction import recover_from_ric_torch,infer_coherent_b6_supervision
    dev='cpu'; m=torch.as_tensor(motion_world[:length],dtype=torch.float32)[None]
    j=recover_from_ric_torch(m)[0].numpy()
    cfg=ui.Config(name='probabilistic_trajectory_stage5',arm='unrestricted')
    return infer_coherent_b6_supervision(b6,ui,j,cfg,seed=seed)

def phys_nll(joints,sup):
    from models.endpoint_reconstruction import LEFT_ANKLE,LEFT_TOE,RIGHT_ANKLE,RIGHT_TOE,support_point_positions_torch,velocity_residual,gaussian_episode_nll
    loss=joints.new_zeros(()); geom=sup['geom'].to(device=joints.device,dtype=joints.dtype)
    for side,ai,ti,key in [(0,LEFT_ANKLE,LEFT_TOE,'episodes_left'),(1,RIGHT_ANKLE,RIGHT_TOE,'episodes_right')]:
        pts=support_point_positions_torch(joints[:,ai][None],joints[:,ti][None],geom[side:side+1]).squeeze(0)
        for lm,a,e in sup[key]:
            if e-a<=1:continue
            r=velocity_residual(pts[a:e,lm][:,[0,2]])
            loss=loss+gaussian_episode_nll(r,e-a,SIGMA_VEL_SQ)
    return loss

def panel_predict(device,checkpoint_label):
    OUT.mkdir(parents=True,exist_ok=True); device=torch.device(device); torch.cuda.set_device(device)
    model,ae,b6,ck=load_runtime(device,CKPTS[checkpoint_label]); ui=load_ui()
    motion,lengths,norm,items,cal_idx,eval_idx,tm,ts=prepare(device)
    zall=[]
    with torch.no_grad():
        for i,it in enumerate(items):
            # Keep the official 196-frame padded canvas: decoding a truncated
            # sequence changes the AE's temporal boundary conditions.
            xn=torch.as_tensor(norm[i][None],device=device)
            z=ae.encode(xn).permute(0,2,1).contiguous()
            zall.append(z)
    data={}; errors={'partial':[],'all_mask':[]}; err_lengths={'partial':[],'all_mask':[]}; rows=[]; sup_list=[]
    for i,it in enumerate(items):
        sup=fixed_supervision(b6,ui,motion[i],it['length'],seed=77000+i); sup_list.append(sup)
        target_j = __import__('models.endpoint_reconstruction',fromlist=['recover_from_ric_torch']).recover_from_ric_torch(torch.as_tensor(motion[i,:it['length']][None],device=device))[0]
        for ctx in ['partial','all_mask']:
            with torch.no_grad(): r=infer_one(model,ae,zall[i],torch.as_tensor(norm[i,:it['length']][None],device=device),it['caption'],it['length'],tm,ts,device,seed=99107+i,context=ctx,timestep=0)
            predj=r['joints'][0,:it['length']]
            err=(target_j-predj)
            errors[ctx].append(err.detach()) ; err_lengths[ctx].append(it['length'])
            n=int(r['valid'].sum()); zc=r['coherent'][0].detach().cpu().numpy(); pj=predj.detach().cpu().numpy()
            data[f'{i}_{ctx}_zcoherent']=zc; data[f'{i}_{ctx}_joints']=pj
            rows.append({'i':i,'motion_id':it['id'],'category':it['category'],'context':ctx,'length':it['length'],'masked_tokens':int(r['mask'].sum()),'valid_tokens':n,'position_rmse_m':float(err.square().mean().sqrt()),'root_relative_rmse_m':float((err[:,1:]-err[:,:1]).square().mean().sqrt()),'physics_nll':float(phys_nll(r['joints'][0],sup).detach())})
    from models.probabilistic_trajectory import fit_precision,trajectory_nll
    priors={'partial':(524.414,98887.905),'all_mask':(57.0,72862.0)}
    calibration={}
    for ctx in ['partial','all_mask']:
        c_errors=[errors[ctx][i] for i in cal_idx]; c_lens=[err_lengths[ctx][i] for i in cal_idx]
        e_errors=[errors[ctx][i] for i in eval_idx]; e_lens=[err_lengths[ctx][i] for i in eval_idx]
        fit=fit_precision(c_errors,c_lens,init_alpha=priors[ctx][0],init_beta=priors[ctx][1])
        held=float(torch.stack([trajectory_nll(e,n,fit['alpha'],fit['beta'])['nll'] for e,n in zip(e_errors,e_lens)]).mean())
        prior=float(torch.stack([trajectory_nll(e,n,*priors[ctx])['nll'] for e,n in zip(e_errors,e_lens)]).mean())
        calibration[ctx]={'fit':fit,'heldout_mean_nll':held,'provisional_prior_heldout_mean_nll':prior}
    # Pooled fit on both contexts; compare held-out likelihood with context-specific fit.
    pe=[errors[c][i] for c in ['partial','all_mask'] for i in cal_idx]; pl=[err_lengths[c][i] for c in ['partial','all_mask'] for i in cal_idx]
    pooled=fit_precision(pe,pl,init_alpha=300.,init_beta=85000.)
    pooled_eval=[trajectory_nll(errors[c][i],err_lengths[c][i],pooled['alpha'],pooled['beta'])['nll'] for c in ['partial','all_mask'] for i in eval_idx]
    context_eval=[trajectory_nll(errors[c][i],err_lengths[c][i],calibration[c]['fit']['alpha'],calibration[c]['fit']['beta'])['nll'] for c in ['partial','all_mask'] for i in eval_idx]
    calibration['pooled']={**pooled,'heldout_mean_nll':float(torch.stack(pooled_eval).mean()),'context_specific_heldout_mean_nll':float(torch.stack(context_eval).mean())}
    manifest={'checkpoint_label':checkpoint_label,'checkpoint_path':str(CKPTS[checkpoint_label]),'checkpoint_sha256':sha256(CKPTS[checkpoint_label]),'checkpoint_total_it':int(ck['total_it']),'checkpoint_embedded_config':ck['config'],'checkpoint_provenance':ck.get('provenance',{}),'ae_sha256':sha256(AE_PATH),'panel_ids':[x['id'] for x in items],'categories':[x['category'] for x in items],'calibration_indices':cal_idx,'evaluation_indices':eval_idx,'split_seed':CAL_SEED,'contexts':['partial','all_mask'],'timesteps':[0],'endpoint_mc_weight':ENDPOINT_WEIGHT,'sigma_vel_sq':SIGMA_VEL_SQ,'device':torch.cuda.get_device_name(device),'calibration':calibration,'per_motion':rows,'runtime_config_gap':'Saved Arm A/B/C files omit endpoint_mode and sigma_vel_sq; directory names suggest A=MSE, B=VLB, C=VLB+physics but are not authoritative. This Stage 5 probe uses the actual C direct-z0 EMA tensors and explicit objective flags.'}
    np.savez_compressed(OUT/f'actual_predictions_{checkpoint_label}.npz',**data)
    (OUT/f'calibration_{checkpoint_label}.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'checkpoint':checkpoint_label,'n':len(items),'calibration':calibration,'device':torch.cuda.get_device_name(device)},indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--checkpoint-label',choices=list(CKPTS),default='C'); args=ap.parse_args(); panel_predict(args.device,args.checkpoint_label)
