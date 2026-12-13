#!/usr/bin/env python3
"""Matched E3 denoising reconstruction audit at t=0 and t=24."""
import argparse, importlib.util, json, math, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/'experiments'/'from_scratch'
BASE=EXP/'scripts'/'run_stage5_denoiser_validation.py'
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
SV=6.498516929237361e-6
SA=1.0124493196252296e-5

def load_base():
    s=importlib.util.spec_from_file_location('e3_stage5_panel',BASE)
    m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m

def smooth(q,window=5):
    n=q.shape[0];half=window//2
    left=np.stack([q[0]-(half-i)*(q[1]-q[0]) for i in range(half)])
    right=np.stack([q[-1]+(i+1)*(q[-1]-q[-2]) for i in range(half)])
    x=np.concatenate([left,q,right],axis=0);cs=np.concatenate([np.zeros_like(x[:1]),x],axis=0).cumsum(0)
    return (cs[window:]-cs[:-window])/window

def metrics(pred,target,length,pred_features,target_features):
    p=pred[:length].detach().float().cpu().numpy(); y=target[:length].detach().float().cpu().numpy(); e=p-y
    v=e[1:]-e[:-1]; rel=e[:,1:]-e[:,:1]; a=rel[2:]-2*rel[1:-1]+rel[:-2]
    pos_count=e.size; vel_count=v.size; acc_count=a.size
    pos=float(np.sqrt(np.mean(e**2))); vel=float(np.sqrt(np.mean(v**2))); acc=float(np.sqrt(np.mean(a**2)))
    vnll=float((np.sum(v*v)/(2*SV))+.5*vel_count*math.log(2*math.pi*SV))
    anll=float((np.sum(a*a)/(2*SA))+.5*acc_count*math.log(2*math.pi*SA))
    root=e[:,0]; root_vel=root[1:,[0,2]]-root[:-1,[0,2]]
    feet=[7,8,10,11]; world_v=np.diff(e[:,feet][:,:,[0,2]],axis=0); root_v=np.diff(e[:,0:1][:,:,[0,2]],axis=0)
    relative_v=world_v-root_v
    we=np.mean(np.sum(world_v**2,axis=-1)); re=np.mean(np.sum(root_v**2,axis=-1)); le=np.mean(np.sum(relative_v**2,axis=-1))
    cancel=float(1-we/max(re+le,1e-15))
    yf=smooth(y); pf=smooth(p); yfast=y-yf; pfast=p-pf
    pf0=pred_features[:length].detach().float().cpu().numpy(); tf0=target_features[:length].detach().float().cpu().numpy()
    return {'position_rmse_m':pos,'velocity_rmse_m_per_frame':vel,'velocity_nll_nats':vnll,
      'root_relative_acceleration_rmse_m_per_frame2':acc,'root_relative_acceleration_nll_nats':anll,
      'root_position_rmse_m':float(np.sqrt(np.mean(root**2))),
      'root_horizontal_velocity_rmse_m_per_frame':float(np.sqrt(np.mean(root_vel**2))),
      'root_yaw_velocity_feature_rmse_rad_per_frame':float(np.sqrt(np.mean((pf0[:,0]-tf0[:,0])**2))),
      'root_local_xz_velocity_feature_rmse_m_per_frame':float(np.sqrt(np.mean((pf0[:,1:3]-tf0[:,1:3])**2))),
      'root_height_feature_rmse_m':float(np.sqrt(np.mean((pf0[:,3]-tf0[:,3])**2))),
      'low_frequency_position_rmse_m':float(np.sqrt(np.mean((pf-yf)**2))),
      'high_frequency_position_rmse_m':float(np.sqrt(np.mean((pfast-yfast)**2))),
      'root_foot_cancellation_efficiency':cancel}

def bootstrap(rows,key,seed=3407,n=5000):
    vals={}
    for r in rows:
        mid=r['motion_id']; cluster=mid[1:] if len(mid)==7 and mid.startswith('M') and mid[1:].isdigit() else mid
        vals.setdefault(cluster,[]).append(float(r[key]))
    ids=sorted(vals); means=np.asarray([np.mean(vals[i]) for i in ids]); rng=np.random.default_rng(seed)
    sample=means[rng.integers(0,len(ids),(n,len(ids)))].mean(1)
    return {'mean':float(means.mean()),'ci95':np.percentile(sample,[2.5,97.5]).tolist(),
      'n_source_motion_clusters':len(ids),'cluster_rule':'remove leading M from six-digit HumanML3D IDs to pair mirrored variants; repeated motion IDs/subclips remain in the same source cluster'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',action='append',nargs=2,metavar=('LABEL','PATH'),required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',type=int,default=3);a=p.parse_args()
    dev=torch.device(f'cuda:{a.device}');torch.cuda.set_device(dev);torch.set_num_threads(4)
    sys.path.insert(0,str(ROOT))
    from models.MARDM import MARDM_models
    from models.AE import AE_models
    from models.endpoint_reconstruction import compute_ddpm_vlb_terms,recover_from_ric_torch
    base=load_base();motion,lengths,norm,items,cal,heldout,tm,ts=base.prepare(dev)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(dev).eval()
    ae=AE_models['AE_Model'](input_width=67).to(dev).eval().requires_grad_(False)
    ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'])
    # Fixed sources, context masks/corruption and Gaussian inputs are built once.
    cache={}; zs={}
    for i in heldout:
        item=items[i]; L=int(item['length']); x=torch.as_tensor(norm[i:i+1],device=dev,dtype=torch.float32)
        with torch.no_grad(): z=ae.encode(x).permute(0,2,1).contiguous(); target=recover_from_ric_torch(torch.as_tensor(motion[i:i+1],device=dev,dtype=torch.float32))[0]
        zs[i]=z; n=z.shape[1]; valid=torch.arange(n,device=dev)[None,:]<(L//4)
        for ctx in ('partial','all_mask'):
            gen=torch.Generator(device=dev).manual_seed(99107+i)
            inp,mask=base.context_input(model,z,valid,gen,ctx)
            for tval in (0,24) if ctx=='all_mask' else (0,):
                ngr=torch.Generator(device=dev).manual_seed(1109107+i*31+tval)
                noise=torch.randn(z.shape,generator=ngr,device=dev,dtype=z.dtype)
                cache[(i,ctx,tval)]={'inp':inp,'mask':mask,'valid':valid,'noise':noise,'target':target,
                  'target_features':torch.as_tensor(motion[i],device=dev,dtype=torch.float32),'length':L,'item':item}
    results={}
    ck_meta={}
    for label,path_str in a.checkpoint:
      ck_path=Path(path_str);ck=torch.load(ck_path,map_location='cpu',weights_only=False)
      ck_meta[label]={'path':str(ck_path),'total_it':int(ck.get('total_it',-1)),
        'sha256':base.sha256(ck_path) if hasattr(base,'sha256') else None}
      for weight in ('mardm','ema_mardm'):
        tag=f'{label}_{"raw" if weight=="mardm" else "ema"}'
        model.load_state_dict(ck[weight],strict=False);model.eval(); rows=[]
        for i in heldout:
            item=items[i];z=zs[i]; cond=model.encode_text([item['caption']]);L=int(item['length']);n=z.shape[1]
            contexts=[('partial',0),('all_mask',0),('all_mask',24)]
            for ctx,tval in contexts:
                c=cache[(i,ctx,tval)];mask=c['mask'];valid=c['valid'];tt=torch.full((n,),tval,device=dev,dtype=torch.long)
                with torch.no_grad():
                    zcond=model(c['inp'],cond,~valid)
                    xt=model.DiffMLPs.train_diffusion.q_sample(z[0],tt,noise=c['noise'][0])
                    pred=model.DiffMLPs.net(xt,tt,c=zcond[0])[None]
                    coherent=torch.where(mask[...,None],pred,z);coherent=torch.where(valid[...,None],coherent,torch.zeros_like(coherent))
                    feat=ae.decode(coherent.permute(0,2,1))*ts+tm
                    joints=recover_from_ric_torch(feat)[0]
                    terms=compute_ddpm_vlb_terms(model.DiffMLPs.train_diffusion,z[0],xt,pred[0],tt)
                    inv=8. if tval==0 else 50.
                    vlb=float(((terms['L_T']+inv*terms['step_nll'])*mask[0].float()).sum())
                met=metrics(joints,c['target'],L,feat[0],c['target_features'])
                rows.append({'motion_id':item['id'],'category':item['category'],'context':ctx,'timestep':tval,
                  'length_frames':L,'selected_tokens':int(mask.sum()),'valid_tokens':int(valid.sum()),
                  'latent_vlb_estimator_nats':vlb,**met})
        results[tag]=rows;print('evaluated',tag,flush=True)
      del ck
    summaries={}
    for weight,rows in results.items():
      summaries[weight]={}
      for ctx,t in [('partial',0),('all_mask',0),('all_mask',24)]:
        rr=[r for r in rows if r['context']==ctx and r['timestep']==t]
        summaries[weight][f'{ctx}_t{t}']={k:bootstrap(rr,k,seed=101+t+sum(map(ord,weight))) for k in rr[0] if k not in ('motion_id','category','context','timestep','length_frames','selected_tokens','valid_tokens')}
    out={'checkpoints':ck_meta,
      'source_split':'Stage 5 held-out source-motion split; paired rows and contexts retained',
      'heldout_motion_ids':[items[i]['id'] for i in heldout],'calibration_motion_ids':[items[i]['id'] for i in cal],
      'contexts':['partial t=0','all-mask t=0','all-mask t=24'],'fixed_noise_and_masks':True,
      'velocity_variance_m2_per_frame2':SV,'root_relative_acceleration_variance_m2_per_frame4':SA,
      'fps_conversion':False,'normalization':'HumanML3D train Mean/Std; decoded output denormalized before canonical world-joint conversion',
      'device':torch.cuda.get_device_name(dev),'per_motion':results,'summary':summaries}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('saved',a.out,flush=True)
if __name__=='__main__':main()
