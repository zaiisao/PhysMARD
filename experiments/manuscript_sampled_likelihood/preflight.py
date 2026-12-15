#!/usr/bin/env python3
"""Bounded one-batch check of Eq. 51 B/C estimators and reversible updates."""
import copy, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/manuscript_sampled_likelihood'))
import campaign as T
C=T.C
from utils.datasets import Text2MotionDataset


def rng_snapshot(device):
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state(device))
def rng_restore(s,device):
    random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state(s[3],device)

def state_equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(state_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(state_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    return a==b

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--out',default=str(Path(__file__).parent/'preflight.json'))
    p.add_argument('--batch-size',type=int,default=2);p.add_argument('--K',type=int,default=3);a=p.parse_args()
    started=time.time();dev=torch.device(a.device);assert torch.cuda.is_available() and dev.type=='cuda';torch.cuda.set_device(dev)
    torch.set_num_threads(4);C.seed_all(481516,dev)
    model,ema,opt,names,p0=T.model_init(dev)
    ae,p3,mean,std,meann,stdn=C.load_frozen(dev)
    ds=Text2MotionDataset(meann,stdn,str(C.DATA/'train.txt'),'t2m',str(C.DATA/'new_joint_vecs'),str(C.DATA/'texts'),4,196,20,evaluation=False)
    batch=default_collate([ds[i] for i in range(a.batch_size)])
    captions,motion,frames=batch;motion=motion.to(dev,dtype=torch.float32);frames=frames.to(dev,dtype=torch.long);tok=frames//4
    with torch.no_grad():lat=ae.encode(motion);txt=model.encode_text(captions);geom,states=p3.sample(motion,frames,txt,mean,std)
    details=C.batch_native(model,lat,captions,tok,geom,states);params=[q for n,q in model.named_parameters() if n in names]
    ng=T.grads(details['loss'],params);nn=T.gradnorm(ng)
    out={'device':torch.cuda.get_device_name(dev),'initializer_sha256':C.sha256_file(C.INIT),'batch_sha256':T.batch_digest(captions,motion,frames),
         'valid_frames':frames.detach().cpu().tolist(),'native_loss':float(details['loss'].detach()),'native_grad_norm':nn,'estimators':{},'restoration_verified':True}
    for arm in ('B','C'):
        # Each intervention is reversible to the same exact step-zero model/optimizer/RNG state.
        snap=C.snapshot(model,ema,opt,names);rs=rng_snapshot(dev);t0=time.time()
        try:
            if arm=='B':
                aux, pred, meta=T.calc_aux(model,ae,details,captions,tok,frames,motion,geom,states,mean,std,p3.calibration,'B',1,a.K,48151601)
            else:
                aux, pred, meta=T.calc_aux(model,ae,details,captions,tok,frames,motion,geom,states,mean,std,p3.calibration,'C',1,a.K,48151602)
            pg=T.grads(aux,params,retain=True);alpha,_,n0,pn,ratio,cos=T.gradient_budget(ng,pg,1.,target=.1,max_alpha=10.,smoothing=.9)
            raw,split,_=T.residual_components(pred,geom,states,frames,mean,std,p3.calibration)
            weight=torch.ones(len(captions),device=dev)
            if arm=='B':
                sig=torch.as_tensor(model.DiffMLPs.train_diffusion.posterior_variance,device=dev,dtype=torch.float32)
                weight=1./(2.*sig[meta['physics_t'].clamp_min(1)])
            component_rows={}
            for label,values in list(raw.items())+list(split.items()):
                comp=(values.float()*weight).mean()*model.c_pidm
                cg=T.grads(comp,params,retain=True)
                directional=-sum((x.float()*y.float()).sum() for x,y in zip(cg,pg)).item()
                component_rows[label]=dict(loss=float(comp.detach()),gradient_norm=T.gradnorm(cg),
                    cosine_to_total=T.dotcos(cg,pg),directional_derivative_against_total=directional)
            total=[x+alpha*y for x,y in zip(ng,pg)]
            update=T.update_metrics(model,opt,names,ng,total)
            C.model_set_grads(model,names,total);opt.step()
            # A held-out completed sample is evaluated on a disjoint motion with independent draws.
            valds=Text2MotionDataset(meann,stdn,str(C.DATA/'val.txt'),'t2m',str(C.DATA/'new_joint_vecs'),str(C.DATA/'texts'),4,196,20,evaluation=False)
            val=default_collate([valds[a.batch_size]])
            vc,vm,vf=val;vm=vm.to(dev,dtype=torch.float32);vf=vf.to(dev,dtype=torch.long);vl=vf//4
            with torch.no_grad():vlat=ae.encode(vm);vtxt=model.encode_text(vc);vg,vs=p3.sample(vm,vf,vtxt,mean,std)
            rng_before=rng_snapshot(dev)
            vp,_,vix=T.fullmask_sampled(model,ae,vc,vg,vs,vl,vf,mean,std,a.K,90001+len(arm),tail_checkpoint=False,grad=True)
            valnll=T.physics_loss(model,vp,vm,vf,mean,std,vg,vs,p3.calibration,'uniform')[0]
            rng_restore(rng_before,dev)
            out['estimators'][arm]=dict(physics_loss=float(aux.detach()),physics_grad_norm=pn,alpha=float(alpha),weighted_ratio=float(ratio),gradient_cosine=float(cos),
                update_norm_native=update[0],update_norm_combined=update[1],incremental_update_norm=update[2],valid_tokens=meta['valid_token_count'],
                total_valid_tokens=meta['total_valid_tokens'],token_fraction=meta['valid_token_count']/max(meta['total_valid_tokens'],1),
                heldout_completed_sample_nll=float(valnll.detach()),seconds=time.time()-t0,
                component_attribution=component_rows)
        finally:
            C.restore(model,ema,opt,names,snap);rng_restore(rs,dev)
            ps=dict(model.named_parameters());es=dict(ema.named_parameters())
            exact=all(torch.equal(ps[n],snap[0][n]) and torch.equal(es[n],snap[1][n]) for n in names)
            exact=exact and state_equal(opt.state_dict(),snap[2])
            exact=exact and torch.equal(torch.get_rng_state(),rs[2]) and torch.equal(torch.cuda.get_rng_state(dev),rs[3])
            out['restoration_verified']=out['restoration_verified'] and exact
            if not exact:raise AssertionError('reversible preflight failed exact state/RNG restoration')
    # Sampler parity: stochastic seed fork means differentiable and no-grad forward paths agree.
    C.seed_all(123456,dev)
    with torch.no_grad():lat=ae.encode(motion);txt=model.encode_text(captions);geom,states=p3.sample(motion,frames,txt,mean,std)
    gen_rng=rng_snapshot(dev)
    with torch.no_grad():full_a,_,_=T.fullmask_sampled(model,ae,captions,geom,states,tok,frames,mean,std,a.K,91234,tail_checkpoint=False,grad=False)
    full_b,_,_=T.fullmask_sampled(model,ae,captions,geom,states,tok,frames,mean,std,a.K,91234,tail_checkpoint=False,grad=True)
    out['sampler_forward_parity_max_abs']=float((full_a-full_b.detach()).abs().max().cpu())
    out['sampler_differentiable_tokens']=int(tok.sum());out['sampler_gradient_steps']=a.K
    out['peak_memory_bytes']=int(torch.cuda.max_memory_allocated(dev));out['elapsed_seconds']=time.time()-started
    Path(a.out).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
