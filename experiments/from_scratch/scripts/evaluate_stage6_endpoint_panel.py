#!/usr/bin/env python3
"""Matched t=0 held-out endpoint evaluation for Stage 6 checkpoints; no steps."""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/'experiments'/'from_scratch'
PILOT=Path('/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6')
BASE=Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
SIGMA=8.793241e-7
ALPHA=129.76040575127476
BETA=92720.4348400563
NORM=10240.
MC_ENDPOINT=8.


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def source_cluster(mid):
    return str(mid).removeprefix('M')


def bootstrap_delta(rows_a, rows_b, metric, n=10000, seed=3407):
    paired=[]
    for a,b in zip(rows_a,rows_b):
        if a['motion_id']==b['motion_id'] and a['context']==b['context']:
            paired.append((source_cluster(a['motion_id']),float(a[metric])-float(b[metric])))
    ids=sorted({x[0] for x in paired})
    by={k:[v for c,v in paired if c==k] for k in ids}
    delta=float(np.mean([v for _,v in paired]))
    rng=np.random.default_rng(seed)
    draws=np.empty(n)
    for i in range(n):
        selected=rng.choice(ids,len(ids),replace=True)
        draws[i]=np.mean([v for c in selected for v in by[c]])
    return {'mean_delta':delta,'ci95':np.percentile(draws,[2.5,97.5]).tolist(),
            'n_motion_context_rows':len(paired),'n_source_clusters':len(ids)}


def load_ui():
    p='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
    spec=importlib.util.spec_from_file_location('stage6_endpoint_ui',p)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def main():
    device=torch.device('cuda:0')
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for the configured Stage 6 endpoint evaluation')
    torch.cuda.set_device(device);torch.set_num_threads(4)
    sys.path.insert(0,str(ROOT));sys.path.extend([
      '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f',
      '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
    from models.MARDM import MARDM_models
    from models.AE import AE_models
    from models.endpoint_reconstruction import (recover_from_ric_torch, infer_coherent_b6_supervision,
        compute_ddpm_vlb_terms, LEFT_ANKLE, LEFT_TOE, RIGHT_ANKLE, RIGHT_TOE,
        support_point_positions_torch, velocity_residual, gaussian_episode_nll)
    from models.probabilistic_trajectory import trajectory_nll
    from original_raw_B6_source.inference import load_model as load_b6_model

    spec=importlib.util.spec_from_file_location('stage6_endpoint_base',EXP/'scripts'/'run_stage5_denoiser_validation.py')
    base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
    motion,lengths,norm,items,cal_idx,eval_idx,tm,ts=base.prepare(device)
    ids=[items[i]['id'] for i in eval_idx]
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(device).eval()
    ae=AE_models['AE_Model'](input_width=67).to(device).eval().requires_grad_(False)
    ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'])
    b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval().requires_grad_(False)
    ui=load_ui(); ui_cfg=ui.Config(name='stage6_fixed_endpoint',arm='unrestricted')

    # Fixed noise/context inputs and frozen B6 paths are built once, then reused across every arm.
    cache={}
    z_all={}
    for i in eval_idx:
        item=items[i];L=int(item['length'])
        x=torch.as_tensor(norm[i][None],device=device,dtype=torch.float32)
        with torch.no_grad():
            z=ae.encode(x).permute(0,2,1).contiguous()
            target=recover_from_ric_torch(torch.as_tensor(motion[i,:L][None],device=device))[0,:L]
        z_all[i]=z
        sup=infer_coherent_b6_supervision(b6,ui,target.detach().cpu().numpy(),ui_cfg,seed=77000+i)
        n=z.shape[1];valid=torch.arange(n,device=device)[None,:]<(L//4)
        for ctx in ('partial','all_mask'):
            rng=torch.Generator(device=device).manual_seed(99107+i)
            inp,mask=base.context_input(model,z,valid,rng,ctx)
            noise_rng=torch.Generator(device=device).manual_seed(1_109_107+i)
            noise=torch.randn(z.shape,generator=noise_rng,device=device,dtype=z.dtype)
            cache[(i,ctx)]={'i':i,'item':item,'L':L,'z':z,'target':target,'sup':sup,'valid':valid,
                            'inp':inp,'mask':mask,'noise':noise}

    checkpoints={'baseline':BASE,**{a:PILOT/f'arm_{a}/latest.tar' for a in 'ABCD'}}
    variants=[(name,weight) for name in checkpoints for weight in ('raw','ema')]
    results={}
    for name,path in checkpoints.items():
        ck=torch.load(path,map_location='cpu',weights_only=False)
        if int(ck.get('total_it',-1))!=101000 and name=='baseline':
            raise RuntimeError(f'baseline checkpoint is not the 101k shared Stage 6 initializer: {ck.get("total_it")}')
        for weight in ('raw','ema'):
            key=f'{name}_{weight}'
            model.load_state_dict(ck['mardm' if weight=='raw' else 'ema_mardm'],strict=False);model.eval()
            rows=[]
            for i in eval_idx:
                item=items[i];entry=z_all[i];L=int(item['length']);n=entry.shape[1]
                cond=model.encode_text([item['caption']])
                for ctx in ('partial','all_mask'):
                    c=cache[(i,ctx)];valid=c['valid'];mask=c['mask'];
                    with torch.no_grad():
                        zcond=model.forward(c['inp'],cond,~valid,force_mask=False)
                        diff=model.DiffMLPs.train_diffusion
                        t=torch.zeros(n,device=device,dtype=torch.long)
                        xt=diff.q_sample(entry[0],t,noise=c['noise'][0])
                        predsel=model.DiffMLPs.net(xt,t,c=zcond[0])
                        pred=predsel[None]
                        coherent=torch.where(mask[...,None],pred,entry)
                        coherent=torch.where(valid[...,None],coherent,torch.zeros_like(coherent))
                        feats=ae.decode(coherent.permute(0,2,1))*ts+tm
                        joints=recover_from_ric_torch(feats)[0,:L]
                        error=c['target']-joints
                        tr=trajectory_nll(error,L,ALPHA,BETA)['nll']
                        ph=joints.new_zeros(())
                        geom=c['sup']['geom'].to(device=device,dtype=joints.dtype)
                        for side,ai,ti2,epkey in [(0,LEFT_ANKLE,LEFT_TOE,'episodes_left'),(1,RIGHT_ANKLE,RIGHT_TOE,'episodes_right')]:
                            pts=support_point_positions_torch(joints[None,:,ai],joints[None,:,ti2],geom[side:side+1]).squeeze(0)
                            for landmark,start,end in c['sup'][epkey]:
                                if end-start>1:
                                    ph=ph+gaussian_episode_nll(velocity_residual(pts[start:end,landmark][:,[0,2]]),end-start,SIGMA)
                        terms=compute_ddpm_vlb_terms(diff,entry[0],xt,predsel,t)
                        vlb=((terms['L_T']+MC_ENDPOINT*terms['step_nll'])*mask[0].float()).sum()
                        rel=error[:,1:]-error[:,:1]
                        accel=error[2:]-2*error[1:-1]+error[:-2]
                    rows.append({'motion_id':item['id'],'category':item['category'],'context':ctx,
                        'length':L,'valid_tokens':int(valid.sum()),'selected_tokens':int(mask.sum()),
                        'vlb_endpoint_estimator_nats':float(vlb),'trajectory_normalized_nll_nats':float(tr),
                        'b6_fixed_path_physics_nll_nats':float(ph),
                        'position_rmse_m':float(error.square().mean().sqrt()),
                        'root_relative_rmse_m':float(rel.square().mean().sqrt()),
                        'acceleration_rmse_m_frame2':float(accel.square().mean().sqrt())})
            results[key]=rows
            print('evaluated',key,flush=True)
        del ck

    # Pair each Stage 6 arm with the exact 101k initialization, separately for raw and EMA.
    metrics=['vlb_endpoint_estimator_nats','trajectory_normalized_nll_nats','b6_fixed_path_physics_nll_nats',
             'position_rmse_m','root_relative_rmse_m','acceleration_rmse_m_frame2']
    contrasts={}
    for weight in ('raw','ema'):
        for arm in 'ABCD':
            a=results[f'{arm}_{weight}'];b=results[f'baseline_{weight}']
            contrasts[f'{arm}_{weight}_minus_baseline_{weight}']={m:bootstrap_delta(a,b,m,seed=9307+sum(map(ord,arm+weight+m))) for m in metrics}
    # Direct treatment contrasts answer whether the likelihood-specific arm adds beyond controls.
    for weight in ('raw','ema'):
        for left,right in [('B','A'),('C','A'),('D','B'),('D','C')]:
            contrasts[f'{left}_{weight}_minus_{right}_{weight}']={m:bootstrap_delta(results[f'{left}_{weight}'],results[f'{right}_{weight}'],m,seed=10307+sum(map(ord,left+right+weight+m))) for m in metrics}

    out={'panel':'Stage 5 fixed 32-motion source split; 16 held-out source motions; contexts partial/all-mask',
        'heldout_motion_ids':ids,'calibration_motion_ids':[items[i]['id'] for i in cal_idx],
        'split_seed':base.CAL_SEED,'timestep':0,'endpoint_inverse_probability_weight':MC_ENDPOINT,
        'frozen_trajectory_precision':{'alpha':ALPHA,'beta':BETA},'frozen_b6_variance_m2':SIGMA,
        'fixed_inputs':'same captions, lengths, source latents, partial/all-mask inputs, DDPM noise, and clean-reference B6 coherent paths across checkpoints',
        'evaluation_device':torch.cuda.get_device_name(device),'torch':torch.__version__,'checkpoint_sha256':{k:sha256(v) for k,v in checkpoints.items()},
        'per_motion':results,'paired_source_cluster_bootstrap':contrasts,
        'limitations':['16 held-out source motions; paired contexts are not independent clusters','B6 paths are frozen learned proxies, not verified ground truth','endpoint NLL uses the Stage 5 frozen pooled precision and should be interpreted as augmented-objective fit, not a motion-only ELBO']}
    outdir=PILOT/'endpoint_eval';outdir.mkdir(parents=True,exist_ok=True)
    (outdir/'stage6_endpoint_panel.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'output':str(outdir/'stage6_endpoint_panel.json'),'heldout':len(ids),'variants':len(results)},indent=2))

if __name__=='__main__':main()
