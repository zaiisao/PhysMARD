#!/usr/bin/env python3
"""Frozen P0 solution screen. Requires the previously executed physmard_frozen_diagnostics.py.
No optimizer, parameter edits, native generation or test access. Run from repo root.
"""
import argparse, csv, gzip, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
import physmard_frozen_diagnostics as F

T=(4,24,44)
# Fixed candidates; weight calibration uses disjoint source motions, never held-out scores.
BASE=['native','world_vel','separate','separate_local','height','pitch','velocity','physics',
      'stick_raw','stick_norm','stick_refnorm','penetration','air_height_ref']
METRICS=['native','stick_energy','stick_normalized_risk','stick_component_energy','root_energy','air_energy',
         'root_velocity_mse','relative_velocity_mse','world_velocity_mse','world_position_mse',
         'root_energy_error','air_energy_error','support_penalty','air_height_error','flat_pitch_error']
EPS=1e-12

def scalar(x): return float(x.detach().cpu())
def sq(x): return x.square().sum(-1)
def pts(j,g):
    n=j.shape[1];a=j[:,:,[7,8]].transpose(1,2).reshape(2,n,3);b=j[:,:,[10,11]].transpose(1,2).reshape(2,n,3)
    return F.support_point_positions(a,b,g.reshape(2,6)).reshape(1,2,n,3,3)
def masked(x,m): return x[m].mean() if bool(m.any()) else None

def quantities(j,g,s,ref):
    m=F.measures(j,g,s,ref);u,v,w,st,air=F.signals(j,g,s);ru,rv,rw,_,_=F.signals(ref,g,s)
    pp=pts(j,g);rp=pts(ref,g);h=pp[...,1];rh=rp[...,1]
    # All physical support points, not just the selected active landmark. Smooth unilateral barrier.
    m['support_penalty']=torch.nn.functional.softplus(-h/.01).square().mean()
    m['root_energy_error']=(m['root_energy']-sq(ru[:,0]).mean()).square()
    if bool(air.any()):m['air_energy_error']=(m['air_energy']-sq(rw)[air].mean()).square()
    airf=s==0
    if bool(airf.any()):m['air_height_error']=((h-rh).square().mean(-1))[airf].mean()
    # World-oriented root-relative support velocity; local-pose variant uses all joints.
    m['separate']=m['root_velocity_mse']+m['relative_velocity_mse']
    m['separate_local']=m['root_velocity_mse']+m['pose_velocity_mse']
    if bool(st.any()):
        e=(sq(u)+sq(v))[st].mean(); er=(sq(ru)+sq(rv))[st].mean()
        m['stick_refnorm']=m['stick_energy']/(er.detach()+.01)
        # Reference-scaled stabilizer avoids singularity; not a proof against amplitude collapse.
        m['stick_norm']=m['stick_energy']/(e+.01*er.detach()+1e-5)
    flat=(s==1)|(s==2)
    if bool(flat.any()):
        a=j[:,:,[7,8]].transpose(1,2);b=j[:,:,[10,11]].transpose(1,2)
        d=b-a; ang=torch.atan2(d[...,1],torch.linalg.vector_norm(d[...,[0,2]],dim=-1))
        gg=g.reshape(1,2,3,2);target=torch.atan(-(gg[:,:,0,1]-gg[:,:,1,1])/(gg[:,:,0,0]-gg[:,:,1,0]))
        m['flat_pitch_error']=((ang-target[...,None]).square())[flat].mean()
    return m

def context_draw(model,ae,clean,caption,g,s,mean,std,t,mode,draw):
    mask=torch.ones(clean.shape[:2],device=clean.device,dtype=torch.bool)
    if mode=='partial':mask[:,draw%2::2]=False
    if not bool(mask.any()):mask[:]=True
    ix,target,h=F.context(model,clean,caption,g,s,mask)
    tt=torch.full((len(ix),),t,device=clean.device,dtype=torch.long)
    F.seed(draw);native,pred,noisy=model.DiffMLPs(z=h,target=target,t=tt)
    _,j1=F.world(ae,F.assemble(clean,ix,pred),mean,std)
    _,j2=F.world(ae,F.assemble(clean,ix,model.DiffMLPs.ddim_x0(noisy,tt,h,reduced_steps=0)),mean,std)
    return native,j1,j2,ix,h,noisy

def losses(model,j1,j2,native,g,s,ref,cal,t):
    m1=quantities(j1,g,s,ref);m2=quantities(j2,g,s,ref)
    raw=F.PhysMARD.contact_sticking_residual(j2,g,s,torch.tensor([j2.shape[1]],device=j2.device),contact_calibration=cal,return_terms=True)
    sigma=float(model.DiffMLPs.train_diffusion.posterior_variance[max(t,1)])
    ls={'native':native,'world_vel':m1['world_velocity_mse'],'separate':m1['separate'],'separate_local':m1['separate_local'],
        **{k:v.mean()*F.COEF/(2*sigma) for k,v in raw.items()},'penetration':m2['support_penalty']}
    for key,metric in [('stick_raw','stick_energy'),('stick_norm','stick_norm'),('stick_refnorm','stick_refnorm'),('air_height_ref','air_height_error')]:
        if metric in m2:ls[key]=m2[metric]
    for m in (m1,m2):m['native']=native
    return ls,m1,m2

def make_gram(model,ae,params,clean,ref,caption,g,s,mean,std,cal,t,mode,draw):
    native,j1,j2,*_=context_draw(model,ae,clean,caption,g,s,mean,std,t,mode,draw)
    ls,m1,m2=losses(model,j1,j2,native,g,s,ref,cal,t)
    gs={k:F.grad(v,params) for k,v in ls.items()}
    gs['physics']=gs['height']+gs['pitch']+gs['velocity']
    names=[k for k in BASE if k in gs];G=torch.stack([gs[k] for k in names]);del gs
    # Small Gram matrix permits all candidate mixtures without repeated backward passes.
    gram=(G@G.T).double().cpu().numpy(); dots={}; vals={}; norms={}
    for est,ms in [('one',m1),('two',m2)]:
        for k in METRICS:
            if k not in ms:continue
            mg=F.grad(ms[k],params);tag=est+':'+k
            dots[tag]=(G@mg).double().cpu().numpy();vals[tag]=scalar(ms[k]);norms[tag]=F.norms(mg)
    if not np.isfinite(gram).all() or any(not np.isfinite(x).all() for x in dots.values()) or any(not math.isfinite(v) for v in (*vals.values(),*norms.values())):raise FloatingPointError('Nonfinite gradient Gram matrix')
    return dict(names=names,gram=gram,dots=dots,values=vals,norms=norms)

def normrow(rec,k):
    if k not in rec['names']:return None
    i=rec['names'].index(k);return math.sqrt(max(0,rec['gram'][i,i]))

def calibration(records):
    # Median ratio per context, and pooled fixed coefficient; cap is recorded, not applied per example.
    result={}
    for mode in ('full','partial','all'):
        for t in (*T,'all'):
            sel=[r for r in records if (mode=='all' or r['mask']==mode) and (t=='all' or r['timestep']==t)]
            for k in BASE[1:]:
                x=[normrow(r,k)/max(normrow(r,'native'),EPS) for r in sel if normrow(r,k) is not None]
                x=np.array([v for v in x if np.isfinite(v) and v>EPS]);
                if len(x):result[f'{mode}|{t}|{k}']={'n':len(x),'median_ratio':float(np.median(x)),'p90_ratio':float(np.quantile(x,.9)),'scale_for_10pct':float(.1/np.median(x))}
    return result

def candidates(rec,cal):
    names=rec['names'];t=rec['timestep'];mode=rec['mask'];out={}
    def add(label,weights):
        if all(k in names for k in weights):out[label]=np.array([weights.get(k,0.) for k in names])
    def scale(k,amount,by_t=False):
        key=f'{mode if by_t else "all"}|{t if by_t else "all"}|{k}'
        return amount*10*cal[key]['scale_for_10pct'] if key in cal else None
    def combo(label,items,by_t=False):
        w={'native':1.}
        for k,a in items:
            z=scale(k,a,by_t)
            if z is None:return
            w[k]=z
        add(label,w)
    add('native',{'native':1});add('native_original_physics',{'native':1,'physics':1})
    for k in BASE[1:]:
        add('pure_'+k,{k:1})
        for a in (.1,.3,1.):combo(f'native_{k}_{a:g}',[(k,a)])
    for k in ('physics','stick_raw','stick_norm','separate','separate_local'):
        for a in (.1,.3):combo(f'native_{k}_tbalanced_{a:g}',[(k,a)],True)
    for sep in ('world_vel','separate','separate_local'):
        for a in (.1,.3,1.):
            for b in (.1,.3):
                for ph in ('physics','stick_norm','stick_refnorm'):
                    combo(f'{sep}_{a:g}_{ph}_{b:g}',[(sep,a),(ph,b)])
        for ph in ('stick_norm','stick_refnorm'):
            combo(f'{sep}_0.3_{ph}_0.1_pen_pitch',[(sep,.3),(ph,.1),('penetration',.1),('pitch',.05)])
            combo(f'{sep}_0.3_{ph}_0.1_pen_pitch_air',[(sep,.3),(ph,.1),('penetration',.1),('pitch',.05),('air_height_ref',.1)])
        combo(f'{sep}_0.3_original_physics',[(sep,.3)])
        label=f'{sep}_0.3_original_physics'
        if label in out and 'physics' in names:out[label][names.index('physics')]+=1
    return out

def responses(rec,cal):
    rows=[];meta={k:rec[k] for k in ('panel_index','motion_id','timestep','mask','draw')};n=normrow(rec,'native')
    for label,c in candidates(rec,cal).items():
        d=math.sqrt(max(0,float(c@rec['gram']@c)))
        for tag,p in rec['dots'].items():
            mn=rec['norms'][tag];der=-float(c@p)/max(d,EPS);est,k=tag.split(':')
            rows.append(dict(meta,objective=label,estimate=est,metric=k,value=rec['values'][tag],derivative=der,normalized_derivative=der/max(mn,EPS),grad_ratio=d/max(n,EPS)))
    return rows

def mc_case(model,ae,params,clean,ref,caption,g,s,mean,std,cal,t,draw,k):
    # True reparameterized reverse-chain gradient through every DDPM step; fixed outer context.
    # Checkpoint each step to trade recomputation for GPU memory. One graph per draw.
    device=clean.device;mask=torch.ones(clean.shape[:2],device=device,dtype=torch.bool)
    ix,target,h=F.context(model,clean,caption,g,s,mask);tt=torch.full((len(ix),),t,device=device,dtype=torch.long)
    F.seed(draw);native,pred,noisy=model.DiffMLPs(z=h,target=target,t=tt)
    _,j1=F.world(ae,F.assemble(clean,ix,pred),mean,std)
    _,j2=F.world(ae,F.assemble(clean,ix,model.DiffMLPs.ddim_x0(noisy,tt,h,reduced_steps=0)),mean,std)
    ls,m1,m2=losses(model,j1,j2,native,g,s,ref,cal,t)
    if 'stick_raw' not in ls:return []
    keys=('stick_raw','stick_norm','physics')
    ls['physics']=ls['height']+ls['pitch']+ls['velocity']
    pg={key:F.grad(ls[key],params) for key in keys}
    sep=F.grad(ls['separate'],params); nat=F.grad(native,params,retain=False)
    point={key:scalar(ls[key]) for key in keys};noisy=noisy.detach();del ls,m1,m2,j1,j2,native,pred,h
    diff=model.DiffMLPs.train_diffusion;sumg={};half={};values={key:[] for key in keys}
    sigma=float(diff.posterior_variance[max(t,1)])
    for i in range(k):
        _,_,h=F.context(model,clean,caption,g,s,mask);x=noisy.clone();F.seed(draw+1000+i)
        for step in range(t,-1,-1):
            ts=torch.full((len(ix),),step,device=device,dtype=torch.long)
            def step_fn(xx,hh,ts=ts):
                return diff.p_sample(model.DiffMLPs.net,xx,ts,clip_denoised=False,model_kwargs={'c':hh})['sample']
            x=checkpoint(step_fn,x,h,use_reentrant=False,preserve_rng_state=True)
        _,j=F.world(ae,F.assemble(clean,ix,x),mean,std);m=quantities(j,g,s,ref)
        raw=F.PhysMARD.contact_sticking_residual(j,g,s,torch.tensor([j.shape[1]],device=device),contact_calibration=cal,return_terms=True)
        ls={'stick_raw':m['stick_energy'],'stick_norm':m['stick_norm'],'physics':sum(raw.values()).mean()*F.COEF/(2*sigma)}
        for z,key in enumerate(keys):
            gg=F.grad(ls[key],params,retain=z<len(keys)-1);values[key].append(scalar(ls[key]))
            if not bool(torch.isfinite(gg).all()):raise FloatingPointError('Nonfinite stochastic gradient')
            if key not in sumg:sumg[key]=torch.zeros_like(gg);half[key]=torch.zeros_like(gg)
            sumg[key]+=gg
            if i<k//2:half[key]+=gg
        del x,h,j,m,raw,ls,gg
    rows=[]
    for key in keys:
        a=half[key]/(k//2);b=(sumg[key]-half[key])/(k-k//2);mg=sumg[key]/k
        rows.append(dict(objective=key,point_value=point[key],mc_value=float(np.mean(values[key])),mc_sd=float(np.std(values[key],ddof=1)),
            point_grad_norm=F.norms(pg[key]),mc_grad_norm=F.norms(mg),point_mc_cosine=F.cosine(pg[key],mg),split_half_cosine=F.cosine(a,b),
            point_relative_gradient_error=F.norms(pg[key]-mg)/max(F.norms(mg),EPS),native_mc_cosine=F.cosine(nat,mg),separate_mc_cosine=F.cosine(sep,mg),
            mc_samples=k))
    return rows

def writecsv(path,rows): F.csvout(path,rows)

def update_summary(acc, rec, scales, motion_slot, n_motion):
    # Retain compact per-motion sums; never materialize million-row candidate tables.
    names=rec['names'];native=np.zeros(len(names));native[names.index('native')]=1
    ng=max(normrow(rec,'native'),EPS)
    for label,c in candidates(rec,scales).items():
        d=math.sqrt(max(0,float(c@rec['gram']@c)))
        for tag,p in rec['dots'].items():
            mn=max(rec['norms'][tag],EPS);est,k=tag.split(':')
            der=-float(c@p)/max(d,EPS);base=-float(native@p)/ng
            val=np.array([der/mn,(der-base)/mn,der,d/ng,1.])
            for t in (rec['timestep'],'all'):
                key=(label,rec['mask'],t,est,k)
                if key not in acc:acc[key]=np.zeros((n_motion,5),dtype=np.float64)
                acc[key][motion_slot]+=val

def summarize(acc):
    rng=np.random.default_rng(20261215);out=[];draws={}
    for key,m in acc.items():
        valid=m[:,4]>0;v=m[valid,:4]/m[valid,4:5];n=len(v)
        if not n:continue
        # Same cluster draws within each availability pattern.
        pattern=valid.tobytes()
        if pattern not in draws:draws[pattern]=rng.integers(n,size=(2000,n))
        b=v[draws[pattern]].mean(1);lo,hi=np.quantile(b,[.025,.975],axis=0)
        out.append(dict(zip(('objective','mask','timestep','estimate','metric'),key),n=n,
                        mean=float(v[:,0].mean()),ci_low=float(lo[0]),ci_high=float(hi[0]),negative=int((v[:,0]<0).sum()),
                        delta_vs_native=float(v[:,1].mean()),delta_ci_low=float(lo[1]),delta_ci_high=float(hi[1]),
                        derivative_mean=float(v[:,2].mean()),grad_ratio_mean=float(v[:,3].mean())))
    return out

def gram_json(r):
    return dict(**{k:r[k] for k in ('panel_index','motion_id','timestep','mask','draw','names','values','norms')},
                gram=r['gram'].tolist(),dots={k:v.tolist() for k,v in r['dots'].items()})

def load(a):
    device=torch.device(a.device);torch.cuda.set_device(device);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;F.seed(20261215)
    with np.load(F.REF,allow_pickle=False) as z:ref={k:z[k] for k in ('normalized_motions','motion_ids','captions','lengths')}
    with np.load(F.COND,allow_pickle=False) as z:co={k:z[k] for k in ('motion_ids','geometry','contact_states','lengths')}
    if not np.array_equal(ref['motion_ids'],co['motion_ids']) or not np.array_equal(ref['lengths'],co['lengths']):raise ValueError('Reference/condition panel mismatch')
    mean=torch.as_tensor(np.load(F.DATA/'Mean.npy'),device=device,dtype=torch.float32);std=torch.as_tensor(np.load(F.DATA/'Std.npy'),device=device,dtype=torch.float32)
    ae=F.AE_models['AE_Model'](input_width=67);ck=torch.load(F.AE,map_location='cpu',weights_only=False);ae.load_state_dict(ck['ae'],strict=True);del ck;ae.eval().requires_grad_(False).to(device)
    posterior=F.P3PosteriorConditioner(str(F.P3),'configs/physmard_p3_scheme2_adaptation.json',device);cal=posterior.calibration
    model=F.physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local',physics_weighting='inverse_variance',physics_mask='full',physics_ddim_steps=0,c_pidm=0.,use_penetration=False)
    base=torch.load(F.BASE/'runs/t2m/S2-B/model/it003000.tar',map_location='cpu',weights_only=False);state=dict(base['ema_mardm'])
    for key,v in base['mardm'].items():
        if key.startswith(('contact_adapter.state_','contact_adapter.ordered_state_')) or '.contact_cross_attn.' in key:state[key]=v
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);state.update(ck[a.variant+'_contact']);names=set(ck['optimizer_param_names']);step=int(ck['step'])
    bad=model.load_state_dict(state,strict=False);missing=[k for k in bad.missing_keys if not k.startswith('clip_model.') and 'ordered_state_projection.' not in k]
    if missing or bad.unexpected_keys:raise ValueError(f'Checkpoint mismatch: {missing}, {bad.unexpected_keys}')
    del ck,base,state;model.to(device).eval();params=[];pn=[]
    for name,x in model.named_parameters():
        x.requires_grad_(name in names)
        if name in names:params.append(x);pn.append(name)
    if set(pn)!=names:raise ValueError('Trainable parameter identities mismatch')
    return device,model,ae,params,mean,std,cal,ref,co,step,pn

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--device',default='cuda:0');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,default=F.ROOT/'checkpoints/P0_checkpoint_005000.pt');ap.add_argument('--variant',choices=['ema','raw'],default='ema');ap.add_argument('--cal-motions',type=int,default=8);ap.add_argument('--eval-motions',type=int,default=24);ap.add_argument('--draws',type=int,default=2);ap.add_argument('--mc-motions',type=int,default=8);ap.add_argument('--mc-samples',type=int,default=8);ap.add_argument('--skip-mc',action='store_true');a=ap.parse_args()
    if min(a.cal_motions,a.eval_motions,a.draws)<1 or a.mc_samples<2 or a.mc_motions>a.eval_motions:ap.error('Invalid panel/draw counts')
    a.out.mkdir(parents=True,exist_ok=True);started=time.time();device,model,ae,params,mean,std,cal,ref,co,step,pn=load(a)
    # Exclude previous four diagnostic source IDs from new screening panel; sample unique IDs deterministically.
    banned={str(ref['motion_ids'][i]).lstrip('M') for i in (0,68,145,254)};seen=set(banned);pool=[]
    for i,mid in enumerate(ref['motion_ids']):
        key=str(mid).lstrip('M')
        if key not in seen:seen.add(key);pool.append(i)
    rng=np.random.default_rng(2026121507);rng.shuffle(pool);N=a.cal_motions+a.eval_motions
    if len(pool)<N:raise ValueError('Not enough unique motions')
    ids=pool[:N];cid=ids[:a.cal_motions];eid=ids[a.cal_motions:];mid=eid[:a.mc_motions]
    manifest=dict(checkpoint=str(a.checkpoint),step=step,variant=a.variant,calibration_indices=cid,eval_indices=eid,mc_indices=mid,draws=a.draws,mc_samples=a.mc_samples,timesteps=T,parameter_names=pn,status='running',limits=['Evaluation-mode frozen Euclidean VJPs; no AdamW or actual training updates.','Calibration and evaluation disjoint within validation split; not an untouched test set.','Reference reconstruction uses AE-decoded reference, not raw ground truth.','Fixed outer context stochastic DDPM gradients, not native MAR gradients.','Candidate coefficients are diagnostic fixed calibration scales; not final training hyperparameters.','Normalized residual can reward increased energy; inspect reference errors and energy together.','Unilateral support barrier is a proposed diagnostic, not calibrated manuscript likelihood.'])
    def save_manifest(): (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save_manifest()
    def case(i):
        n=int(ref['lengths'][i])//4*4;motion=torch.as_tensor(ref['normalized_motions'][i:i+1,:n],device=device,dtype=torch.float32);g=torch.as_tensor(co['geometry'][i:i+1],device=device,dtype=torch.float32);s=torch.as_tensor(co['contact_states'][i:i+1,:,:n],device=device,dtype=torch.long);caption=str(ref['captions'][i]);
        with torch.no_grad():clean=ae.encode(motion).transpose(1,2).contiguous();_,rj=F.world(ae,clean,mean,std)
        return clean,rj,caption,g,s,mean,std,cal
    def screen(panel,phase,scales=None):
        result=[];acc={};norms=[];count=0
        # The compressed JSONL contains all base gradient products and enables offline reanalysis.
        with gzip.open(a.out/f'{phase}_grams.jsonl.gz','wt') as gz:
            for slot,i in enumerate(panel):
                arg=case(i);print(phase,i,flush=True)
                for draw in range(a.draws):
                    for t in T:
                        for mode in ('full','partial'):
                            r=make_gram(model,ae,params,*arg,t,mode,200000+i*1000+t*10+draw)
                            r.update(panel_index=i,motion_id=str(ref['motion_ids'][i]),timestep=t,mask=mode,draw=draw)
                            gz.write(json.dumps(gram_json(r),allow_nan=False)+'\n');count+=1
                            for k in r['names']:norms.append(dict(panel_index=i,motion_id=r['motion_id'],timestep=t,mask=mode,draw=draw,objective=k,grad_norm=normrow(r,k),native_ratio=normrow(r,k)/max(normrow(r,'native'),EPS)))
                            if scales is None:result.append(r)
                            else:update_summary(acc,r,scales,slot,len(panel))
                gz.flush();writecsv(a.out/f'{phase}_norms.csv',norms)
        return result,acc,count
    cr,_,ncal=screen(cid,'calibration');scales=calibration(cr);(a.out/'calibration.json').write_text(json.dumps(scales,indent=2));del cr
    _,acc,neval=screen(eid,'evaluation',scales);summary=summarize(acc);writecsv(a.out/'heldout_summary.csv',summary);del acc
    # Compact overview, not automatic winner selection; report all constraints and no cherry-picking.
    selected=[r for r in summary if r['timestep']=='all' and r['estimate']=='two' and r['mask']=='full'];writecsv(a.out/'fullmask_candidate_overview.csv',selected)
    manifest['status']='gradient_complete';save_manifest();mc=[];errors=[]
    if not a.skip_mc:
        for i in mid:
            arg=case(i)
            for t in (24,40):
                print('stochastic gradient',i,t,flush=True)
                try:
                    rr=mc_case(model,ae,params,*arg,t,900000+i*100+t,a.mc_samples);mc.extend(dict(panel_index=i,motion_id=str(ref['motion_ids'][i]),timestep=t,**r) for r in rr)
                except (torch.cuda.OutOfMemoryError,FloatingPointError) as e:
                    errors.append(dict(panel_index=i,timestep=t,error=str(e)));torch.cuda.empty_cache();print('MC case failed',errors[-1],flush=True)
                writecsv(a.out/'stochastic_gradient.csv',mc);(a.out/'mc_errors.json').write_text(json.dumps(errors,indent=2))
    manifest.update(status='complete' if not errors else 'complete_with_mc_errors',elapsed_seconds=time.time()-started,calibration_contexts=ncal,evaluation_contexts=neval,summary_rows=len(summary),mc_rows=len(mc),mc_errors=errors,mc_skipped=a.skip_mc);save_manifest()
    lines=['# Frozen P0 objective screening','',f'Calibration {len(cid)} / evaluation {len(eid)} unique source motions; {a.draws} draws, 3 timesteps, full and partial masks.','', 'Negative normalized derivatives reduce the metric. Energy reductions alone are not evidence of improved motion. See reference-error columns and all context-specific summaries.', '', '|Candidate|Stick risk|Normalized risk|Root velocity error|Relative velocity error|Root energy|Air energy|Penetration barrier|','|---|---:|---:|---:|---:|---:|---:|---:|']
    by={}
    for r in selected:by.setdefault(r['objective'],{})[r['metric']]=r['mean']
    for name in ['native','native_original_physics','native_world_vel_0.3','native_separate_0.3','native_separate_local_0.3','native_stick_norm_0.3','separate_0.3_stick_norm_0.1','separate_0.3_stick_norm_0.1_pen_pitch','separate_0.3_stick_norm_0.1_pen_pitch_air','native_physics_tbalanced_0.3']:
        vals=by.get(name,{});lines.append('|'+name+'|'+'|'.join(f'{vals[k]:+.3f}' if k in vals else 'NA' for k in ('stick_energy','stick_normalized_risk','root_velocity_mse','relative_velocity_mse','root_energy','air_energy','support_penalty'))+'|')
    lines+=['','Stochastic gradient records: '+str(len(mc))+'; failed cases: '+str(len(errors))+'.','Compare split-half reliability before interpreting point/MC cosine.','',*['- '+x for x in manifest['limits']]];(a.out/'REPORT.md').write_text('\n'.join(lines)+'\n');print('DONE',a.out,flush=True)

if __name__=='__main__':main()
