#!/usr/bin/env python3
"""Matched evaluation of Scheme 1 native and physical estimators on frozen panels."""
import argparse,csv,hashlib,json,random,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.scheme1_joint_training.train_scheme1 import BASE,P0,P3,P3CFG,AE,DATA,model_state_from_p0
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript,PhysMARD
from models.MARDM import MARDM
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric
RUNS=Path('/disk4/jaehoon/physmard_scheme1_joint_training_20261216')
PANEL=ROOT/'private/experiments/recovery_closeout_20261203/dev_panel_256.json'
COND=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3/p3_conditions.npz')
SEED=2026121617; T_GRID=(5,25,45)

def writecsv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
def motion(mid):return np.load(Path(DATA)/'new_joint_vecs'/f'{mid}.npy').astype('f')[:,:67]
def caption(mid):
    for line in (Path(DATA)/'texts'/f'{mid}.txt').read_text().splitlines():
        p=line.split('#')
        if len(p)>=4 and float(p[2])==0 and float(p[3])==0:return p[0]
    return None
def prep(mid,cap,cat,split,x,start,n,mean,std,g=None,s=None):
    n=min(n,len(x)-start,196);n=(n//4)*4
    if n<40:return None
    a=np.zeros((196,67),'f');a[:n]=(x[start:start+n]-mean)/std
    r=dict(id=mid,caption=cap,category=cat,split=split,n=n,x=a)
    if g is not None:r.update(g=np.asarray(g,'f'),s=np.asarray(s[:,:n],'int64'),condition_source='fixed_P3_archive')
    else:r['condition_source']='P3_sampled_on_GT'
    return r
def panels(mean,std):
    items=json.loads(PANEL.read_text())['items'];vals=[]
    screen=np.load('/disk4/jaehoon/physmard_scheme1_joint_training_20261216/generation/J0/J0_ema_step1000_generated.npz',allow_pickle=False)
    for i in np.flatnonzero((screen['plan']=='natural') & (screen['seed']==2026121501)):
        x=items[int(screen['panel_index'][i])];mid=str(screen['motion_ids'][i])
        r=prep(mid,x['caption'],x['category'],'validation',motion(mid),int(x['reference_crop_start']),int(screen['lengths'][i]),mean,std,screen['geometry'][i],screen['contact_states'][i])
        if r:vals.append(r)
    ids=(Path(DATA)/'train.txt').read_text().splitlines();pool=[]
    for mid in ids:
        fp=Path(DATA)/'new_joint_vecs'/f'{mid}.npy';tp=Path(DATA)/'texts'/f'{mid}.txt'
        if fp.exists() and tp.exists():
            x=motion(mid);cap=caption(mid)
            if cap and 40<=len(x)<200:pool.append((len(x),mid,cap,x))
    pool.sort(key=lambda q:(q[0],q[1]));tr=[]
    for ix in np.linspace(0,len(pool)-1,8,dtype=int):
        n,mid,cap,x=pool[ix];start=int(np.random.default_rng(SEED+sum(map(ord,mid))).integers(0,max(1,len(x)-min(n,196)+1)))
        r=prep(mid,cap,'unlabelled','train',x,start,min(n,196),mean,std)
        if r:tr.append(r)
    return tr,vals

def metric(j,ref,states,geom,n):
    j=j[:n];ref=ref[:n];s=np.asarray(states)[:,:n];g=torch.tensor(geom,dtype=torch.float32).reshape(2,6)
    ankle=torch.tensor(np.stack([j[:,7],j[:,8]],0),dtype=torch.float32);toe=torch.tensor(np.stack([j[:,10],j[:,11]],0),dtype=torch.float32)
    pts=support_point_positions(ankle,toe,g).numpy();stick=np.isin(s,[1,3,5]);idx=np.where(s>=5,2,1)
    support=np.stack([pts[f,np.arange(n),idx[f]] for f in range(2)])
    root=j[:,0,[0,2]];rv=np.diff(root,axis=0)*20;av=np.diff(support[:,:,[0,2]],axis=1)*20;rel=av-rv[None]
    sv=[];cr=[];h=[];pen=[];drift=[];swing=[]
    for f in range(2):
        ok=stick[f,1:]&stick[f,:-1]&(idx[f,1:]==idx[f,:-1])
        if ok.any():
            v=av[f,ok];sv.extend(np.linalg.norm(v,axis=-1));cr.extend(np.linalg.norm(v,axis=-1)/(np.linalg.norm(rv[ok],axis=-1)+np.linalg.norm(rel[f,ok],axis=-1)+1e-8))
        for a,b in zip(np.flatnonzero(stick[f]&~np.r_[False,stick[f,:-1]]),np.flatnonzero(stick[f]&~np.r_[stick[f,1:],False])+1):
            if b-a>1:drift.append(np.linalg.norm(support[f,b-1,[0,2]]-support[f,a,[0,2]]))
        if stick[f].any():h.extend(support[f,stick[f],1]);pen.extend(np.maximum(-support[f,stick[f],1],0))
        airborne=s[f]==0;ok=airborne[1:]&airborne[:-1]
        if ok.any():swing.extend(np.linalg.norm(av[f,ok],axis=-1))
    feet=j[:,[7,10,8,11]];acc=np.diff(feet,n=2,axis=0)*400;body=np.diff(j,axis=0)*20
    return dict(fixed_stick_support_speed_mps=float(np.mean(sv)) if sv else float('nan'),contact_episode_displacement_m=float(np.mean(drift)) if drift else float('nan'),contact_episode_displacement_max_m=float(np.max(drift)) if drift else float('nan'),root_speed_mps=float(np.linalg.norm(rv,axis=-1).mean()),root_travel_m=float(np.linalg.norm(np.diff(root,axis=0),axis=-1).sum()),relative_support_speed_mps=float(np.linalg.norm(rel,axis=-1).mean()),root_foot_cancellation_ratio=float(np.mean(cr)) if cr else float('nan'),support_height_abs_m=float(np.mean(np.abs(h))) if h else float('nan'),support_ground_penetration_fraction=float(np.mean(np.asarray(pen)>.001)) if pen else float('nan'),support_ground_penetration_max_m=float(np.max(pen)) if pen else float('nan'),foot_jitter_accel_mps2=float(np.linalg.norm(acc,axis=-1).mean()),swing_support_speed_mps=float(np.mean(swing)) if swing else float('nan'),swing_clearance_m=float(np.mean([pts[f,t,idx[f,t],1] for f in range(2) for t in range(n) if s[f,t]==0])) if np.any(s==0) else float('nan'),whole_body_speed_mps=float(np.linalg.norm(body,axis=-1).mean()),pose_rms_to_reference_m=float(np.sqrt(np.mean((j-ref)**2))),root_rmse_to_reference_m=float(np.sqrt(np.mean((j[:,0]-ref[:,0])**2))),foot_rmse_to_reference_m=float(np.sqrt(np.mean((j[:,[7,8,10,11]]-ref[:,[7,8,10,11]])**2))) )
def model_for(arm,step,var,dev):
    m=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local',physics_weighting='inverse_variance',physics_mask='full',physics_ddim_steps=0,c_pidm=2.6145e-9,use_penetration=False).to(dev)
    model_state_from_p0(m);ck=torch.load(RUNS/arm/f'checkpoint_{step:06d}.pt',map_location='cpu',weights_only=False)
    st=m.state_dict();st.update(ck['ema_contact' if var=='ema' else 'raw_contact']);m.load_state_dict(st,strict=True)
    p3=P3PosteriorConditioner(P3,ROOT/P3CFG,dev);p3.posterior.load_state_dict(ck['posterior'],strict=True)
    m.train();m.clip_model.eval();return m,p3,ck

def evaluate(m,p3,ae,r,mn,sd,dev,arm,step,var):
    x=torch.tensor(r['x'][None],device=dev);n=r['n'];tl=torch.tensor([n//4],device=dev);g=torch.tensor(r['g'][None],device=dev);spad=np.zeros((1,2,196),dtype=np.int64);spad[0,:,:r['n']]=r['s'];s=torch.tensor(spad,device=dev)
    with torch.no_grad():
        z=ae.encode(x);refj=recover_from_ric(x*sd[None,None]+mn[None,None],22)[0].cpu().numpy();base=dict(arm=arm,step=step,variant=var,id=r['id'],split=r['split'],category=r['category'],length=n,condition_source=r['condition_source'])
        rows=[]
        ad=ae.decode(z).float();ad=ad.transpose(1,2) if ad.shape[1]==67 else ad;aj=recover_from_ric(ad*sd[None,None]+mn[None,None],22)[0].cpu().numpy()
        rows.append({**base,'estimator':'GT',**metric(refj,refj,r.get('eval_s',r['s']),r.get('eval_g',r['g']),n)})
        rows.append({**base,'estimator':'AE_reconstruction',**metric(aj,refj,r.get('eval_s',r['s']),r.get('eval_g',r['g']),n)})
        seed=SEED+sum(map(ord,r['id']));torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        diff=m.DiffMLPs.train_diffusion;original_losses=diff.training_losses;captured={};
        def wrapped_losses(model,target,t,model_kwargs,**kwargs):
            captured['t']=t.detach().clone();return original_losses(model,target,t,model_kwargs,**kwargs)
        diff.training_losses=wrapped_losses
        try:d=MARDM.forward_loss(m,z,[r['caption']],tl,geometry=g,contact_states=s,return_details=True)
        finally:diff.training_losses=original_losses
        mask=d['sequence_mask'][0];count=int(mask.sum());pred=d['predicted_tokens'][:count]
        clean=z.transpose(1,2).clone();clean[0,mask]=pred
        dec=ae.decode(clean.transpose(1,2)).float();dec=dec.transpose(1,2) if dec.shape[1]==67 else dec;nj=recover_from_ric(dec*sd[None,None]+mn[None,None],22)[0].cpu().numpy()
        ts=captured['t'][:count].detach().cpu().numpy()
        rows.append({**base,'estimator':'A_native_masked_reconstruction','native_loss':float(d['loss']),'mask_fraction':float(mask[:n//4].float().mean()),'timestep_mean':float(ts.mean()),'timestep_min':int(ts.min()),'timestep_max':int(ts.max()),**metric(nj,refj,r.get('eval_s',r['s']),r.get('eval_g',r['g']),n)})
        for t in T_GRID:
            torch.manual_seed(seed+t);torch.cuda.manual_seed_all(seed+t);tt=torch.tensor([t],device=dev)
            ix,noisy,token_t,cond=m.full_mask_probe(z.transpose(1,2),[r['caption']],tl,tt,g,s)
            direct=m.DiffMLPs.net(noisy,token_t,c=cond);physical=m.DiffMLPs.ddim_x0(noisy,token_t,cond,reduced_steps=0)
            for label,pred in [('S1_direct_xstart',direct),('S0_scheme1_ddim_x1_x0',physical)]:
                full=z.transpose(1,2).reshape(-1,512).clone();full[ix]=pred;full=full.reshape(1,49,512)
                dec=ae.decode(full.transpose(1,2)).float();dec=dec.transpose(1,2) if dec.shape[1]==67 else dec;jj=recover_from_ric(dec*sd[None,None]+mn[None,None],22)[0].cpu().numpy()
                motion=PhysMARD.decoder_time_major(ae.decode(full.transpose(1,2))).float()
                bval,bm=m.physics_nll(motion,None,torch.tensor([n],device=dev),mn,sd,sequence_t=tt,geometry=g,contact_states=s,contact_calibration=p3.calibration)
                row={**base,'estimator':label,'physical_timestep':t,'mask_fraction':1.,'B_scheme1_nll':float(bval),'calibration_source':'checkpoint_posterior_scales',**metric(jj,refj,r.get('eval_s',r['s']),r.get('eval_g',r['g']),n)}
                row.update({k:float(v.detach()) for k,v in bm.items() if torch.is_tensor(v) and v.numel()==1});rows.append(row)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');ap.add_argument('--out',type=Path,default=ROOT/'experiments/physical_failure_attribution/results/training_matched');ap.add_argument('--steps',type=int,nargs='+',default=[0,100,300,1000]);ap.add_argument('--train-motions',type=int,default=8);ap.add_argument('--val-motions',type=int,default=8);a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True)
    mn_np=np.load(Path(DATA)/'Mean.npy').astype('f');sd_np=np.load(Path(DATA)/'Std.npy').astype('f');mn=torch.tensor(mn_np,device=dev);sd=torch.tensor(sd_np,device=dev)
    tr,va=panels(mn_np,sd_np);tr=tr[:a.train_motions];va=va[:a.val_motions]
    p3base=P3PosteriorConditioner(P3,ROOT/P3CFG,dev);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae'],strict=True);ae.to(dev).eval().requires_grad_(False)
    base=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local',physics_weighting='inverse_variance',physics_mask='full',physics_ddim_steps=0,c_pidm=2.6145e-9,use_penetration=False).to(dev);model_state_from_p0(base);base.eval()
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    for r in tr:
        x=torch.tensor(r['x'][None],device=dev);ll=torch.tensor([r['n']],device=dev)
        with torch.no_grad():g,s=p3base.sample(x,ll,base.encode_text([r['caption']]),mn,sd)
        r['g']=g[0].cpu().numpy();r['s']=s[0,:,:r['n']].cpu().numpy().astype('int64')
    records=tr+va
    np.savez_compressed(a.out/'fixed_conditions.npz',ids=np.array([r['id'] for r in records]),geometry=np.stack([r['g'] for r in records]),states=np.stack([np.pad(r['s'],((0,0),(0,196-r['n']))) for r in records]))
    (a.out/'panel.json').write_text(json.dumps([{k:r[k] for k in ('id','caption','category','split','n','condition_source')} for r in records],indent=2)+chr(10))
    jobs=[('J0',0,v) for v in ('raw','ema')]+[(arm,step,v) for arm in ('J0','J1','J2','J3') for step in a.steps if step>0 for v in ('raw','ema')]
    manifest={'device':torch.cuda.get_device_name(dev),'seed':SEED,'timesteps':T_GRID,'jobs':jobs,'train_n':len(tr),'validation_n':len(va),'checkpoint_root':str(RUNS),'native_estimator':'MARDM.forward_loss with native cosine mask, random replacement and token-wise t/noise, K=4, training-mode dropout','physical_estimator':'Scheme 1 full_mask_probe followed by DDPM.ddim_x0(reduced_steps=0), all-valid-token Eq.108 context and x_t -> x_1 -> x_0; stratified sequence t; Eq.51 measured with checkpoint posterior scales','conditions':'fixed P3 g,s per source; validation from the Scheme 1 generation screen P3 archive and training inferred once from GT then frozen','limits':'P3 contacts are inferred, not force-verified; small panel and one seed per source; timestep grid is deliberately stratified rather than empirical; no test split'}
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+chr(10));rows=[]
    for arm,step,var in jobs:
        m,p3,ck=model_for(arm,step,var,dev)
        for r in records:rows.extend(evaluate(m,p3,ae,r,mn,sd,dev,arm,step,var))
        writecsv(a.out/'per_case.csv',rows);print(f'completed {arm} {step} {var}, rows={len(rows)}',flush=True)
        del m,p3,ck;torch.cuda.empty_cache()
    manifest['status']='complete';(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+chr(10));print('complete',flush=True)
if __name__=='__main__':main()
