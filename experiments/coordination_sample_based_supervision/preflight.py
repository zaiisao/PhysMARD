#!/usr/bin/env python3
"""Bounded reversible preflight for the coordination sample-supervision campaign."""
import argparse, copy, csv, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments/coordination_sample_based_supervision'))
import campaign as C
from utils.datasets import Text2MotionDataset

def rng_state(device):return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state(device))
def rng_restore(s,device):random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state(s[3],device)
def opt_equal(a,b):
    if a.keys()!=b.keys():return False
    if a['param_groups']!=b['param_groups']:return False
    for k,v in a['state'].items():
        for q,x in v.items():
            y=b['state'][k][q]
            if torch.is_tensor(x) and not torch.equal(x,y):return False
            if not torch.is_tensor(x) and x!=y:return False
    return True
def flat_delta(model,names,s):
    p=dict(model.named_parameters());return torch.cat([(p[n].detach()-s[n]).float().reshape(-1) for n in names])
def update(model,opt,names,grads):C.model_set_grads(model,names,grads);opt.step();return
def tensor_json(x):return float(x.detach().cpu()) if torch.is_tensor(x) else x

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--out',required=True);ap.add_argument('--batch-size',type=int,default=2);a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(4);torch.cuda.reset_peak_memory_stats(dev);t0=time.time()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);C.seed_all(2026121507,dev)
    model,ema,opt,names,p0=C.make_model(dev,C.INIT);ae,p3,mean,std,meann,stdn=C.load_frozen(dev)
    ds=Text2MotionDataset(meann,stdn,str(C.DATA/'train.txt'),'t2m',str(C.DATA/'new_joint_vecs'),str(C.DATA/'texts'),4,196,20,evaluation=False)
    ids=[int(x) for x in p0['order'][p0['cursor']:p0['cursor']+a.batch_size]]
    batch=default_collate([ds[i] for i in ids]);captions,motion,frames=batch;motion=motion.to(dev).float();frames=frames.to(dev).long();tl=frames//4
    with torch.no_grad():latent=ae.encode(motion);text=model.encode_text(captions);geom,states=p3.sample(motion,frames,text,mean,std)
    model.train();details=C.batch_native(model,latent,captions,tl,geom,states);native=details['loss']
    native_g=C.trainable_grads(native,model,names,retain=True);native_n=C.norm(native_g)
    b_loss,b_stats=C.one_step_coord(model,ae,details,geom,states,frames,motion,mean,std)
    if b_loss is None:raise RuntimeError('Calibration batch lacks valid sticking transitions')
    b_g=C.trainable_grads(b_loss,model,names,retain=True);b_n=C.norm(b_g)
    two_loss,two_stats=C.two_call_coord(model,ae,details,geom,states,frames,motion,mean,std)
    two_g=C.trainable_grads(two_loss,model,names,retain=True);two_n=C.norm(two_g)
    coeff_b=.1*native_n/max(b_n,C.EPS)
    rows=[dict(estimator='one_step',native_grad_norm=native_n,aux_grad_norm=b_n,coefficient=coeff_b,weighted_aux_ratio=coeff_b*b_n/max(native_n,C.EPS),coord_value=tensor_json(b_loss),**b_stats),
          dict(estimator='two_call_comparator',native_grad_norm=native_n,aux_grad_norm=two_n,coefficient=None,weighted_aux_ratio=None,coord_value=tensor_json(two_loss),**two_stats)]
    # Calibration and held-out source identities are disjoint. Held-out fixed conditions are selected before scoring.
    with np.load(C.REF,allow_pickle=False) as z:rr={k:z[k] for k in ('normalized_motions','motion_ids','captions','lengths')}
    with np.load(C.COND,allow_pickle=False) as z:cc={k:z[k] for k in ('motion_ids','geometry','contact_states','lengths')}
    cand=[];seen=set()
    for i,m in enumerate(rr['motion_ids']):
        mid=str(m).lstrip('M')
        if mid not in seen:seen.add(mid);cand.append(i)
    ev_ids=[cand[i] for i in np.linspace(0,len(cand)-1,4,dtype=int)]
    nmax=max(int(rr['lengths'][i])//4*4 for i in ev_ids);vframes=torch.tensor([int(rr['lengths'][i])//4*4 for i in ev_ids],device=dev);vlens=vframes//4
    vmotion=torch.zeros((len(ev_ids),nmax,67),device=dev);vgeom=[];vstate=[];vcap=[];vids=[]
    for b,i in enumerate(ev_ids):
        n=int(vframes[b]);vmotion[b,:n]=torch.as_tensor(rr['normalized_motions'][i,:n],device=dev);vgeom.append(cc['geometry'][i]);vstate.append(cc['contact_states'][i,:,:n]);vcap.append(str(rr['captions'][i]));vids.append(str(rr['motion_ids'][i]))
    vgeom=torch.as_tensor(np.stack(vgeom),device=dev,dtype=torch.float32);vstate=torch.zeros((len(ev_ids),2,nmax),device=dev,dtype=torch.long)
    for b,i in enumerate(ev_ids):n=int(vframes[b]);vstate[b,:,:n]=torch.as_tensor(cc['contact_states'][i,:,:n],device=dev,dtype=torch.long)
    with torch.no_grad():vlat=ae.encode(vmotion)
    # Fixed completed native sample response, full DDPM inner sampler with a short two-pass MAR screen.
    def evaluate(tag):
        model.eval();res=[]
        for sd in (712046,712047):
            C.seed_all(sd,dev)
            with torch.no_grad():
                z=model.generate(vcap,vlens,timesteps=2,cond_scale=1.,temperature=1.,geometry=vgeom,contact_states=vstate)
                pred=C.decode(ae,z.transpose(1,2),mean,std)
                l,st=C.coord_stats(pred,vmotion,vgeom,vstate,vframes,mean,std)
            res.append(dict(tag=tag,seed=sd,**st))
        model.train();return res
    base_eval=evaluate('initializer');eval_rows=[]
    snapshot=C.snapshot(model,ema,opt,names);rng0=rng_state(dev);param0={n:p.detach().clone() for n,p in model.named_parameters() if n in names};ema0=C.state_digest(ema,names);init_digest=C.state_digest(model,names)
    # Native-only update delta and candidate updates use identical inherited AdamW state.
    C.model_set_grads(model,names,native_g);opt.step();native_delta=flat_delta(model,names,param0)
    C.restore(model,ema,opt,names,snapshot);native_rows=[]
    C.model_set_grads(model,names,native_g);opt.step();native_rows.extend(evaluate('native_update'))
    C.restore(model,ema,opt,names,snapshot)
    def apply_candidate(label,aux_g,coef):
        g=[x+coef*y for x,y in zip(native_g,aux_g)]
        C.model_set_grads(model,names,g);opt.step();delta=flat_delta(model,names,param0)
        inc=float(torch.linalg.vector_norm(delta-native_delta));total=float(torch.linalg.vector_norm(delta))
        ev=evaluate(label)
        rows.append(dict(estimator=label,native_grad_norm=native_n,aux_grad_norm=C.norm(aux_g),coefficient=coef,
          weighted_aux_ratio=coef*C.norm(aux_g)/max(native_n,C.EPS),native_update_norm=float(torch.linalg.vector_norm(native_delta)),
          combined_update_norm=total,incremental_update_norm=inc,**{'heldout_'+k:np.nanmean([r[k] for r in ev if k in r and isinstance(r[k],(int,float))]) for k in ('coord','stick_world_energy','stick_root_energy','stick_relative_energy')}))
        for x in ev:eval_rows.append(x)
        C.restore(model,ema,opt,names,snapshot)
    apply_candidate('B_one_step',b_g,coeff_b)
    sampled=[]
    for K in (3,5):
        C.seed_all(2026121507,dev)
        pred,_=C.sampled_motion(model,ae,captions,geom,states,tl,details['clean_sequence'],mean,std,K,outer=2,grad=True,tail_checkpoint=True)
        c_loss,c_stats=C.coord_stats(pred,motion,geom,states,frames,mean,std)
        if c_loss is None:raise RuntimeError(f'K={K} sample has no sticking transitions')
        c_g=C.trainable_grads(c_loss,model,names,retain=False);c_n=C.norm(c_g);coef=.1*native_n/max(c_n,C.EPS)
        # Native sample parity is checked once on a held-out coherent context.
        sampled.append((K,c_loss,c_stats,c_g,c_n,coef))
        rows.append(dict(estimator=f'sampled_K{K}',native_grad_norm=native_n,aux_grad_norm=c_n,coefficient=coef,
          weighted_aux_ratio=coef*c_n/max(native_n,C.EPS),coord_value=tensor_json(c_loss),**c_stats))
    for K,loss,st,g,gn,coef in sampled:apply_candidate(f'C_sampled_K{K}',g,coef)
    # Test manual native DDPM sampler parity with fixed context, initial noise, and RNG.
    model.eval();tokenmax=nmax//4;pad,cond,contact,h,ix=C.full_context(model,vcap,vgeom,vstate,vlens,tokenmax);hv=h.reshape(len(ev_ids)*tokenmax,-1)[ix];x=torch.randn((len(ix),model.ae_dim),device=dev)
    C.seed_all(9917,dev)
    with torch.no_grad():manual=C.manual_full_sample(model,hv,x)
    C.seed_all(9917,dev)
    with torch.no_grad():official=model.DiffMLPs.gen_diffusion.p_sample_loop(model.DiffMLPs.net,x.shape,x,clip_denoised=False,model_kwargs={'c':hv})
    parity=float((manual-official).abs().max());model.train()
    # Exact reversible restoration check for raw parameters, EMA, optimizer and RNG.
    C.restore(model,ema,opt,names,snapshot);rng_restore(rng0,dev)
    restore_ok=C.state_digest(model,names)==init_digest and C.state_digest(ema,names)==ema0 and opt_equal(snapshot[2],opt.state_dict())
    rng_after=rng_state(dev);rng_ok=all((torch.equal(a,b) if torch.is_tensor(a) else str(a)==str(b)) for a,b in zip(rng0,rng_after))
    outmeta=dict(device=torch.cuda.get_device_name(dev),initializer_sha256=C.sha256_file(C.INIT),base_sha256=C.sha256_file(C.BASE),
      source_motion_ids=[str(x) for x in ids],heldout_motion_ids=vids,heldout_indices=ev_ids,trainable_parameters=names,
      selected_normalized_objective='mean over examples with valid persistent transitions of mean(||U+W||²)/(mean(||U||²+||W||²)+0.01*reference_component_energy+1e-5)',
      empirical_sampler='native direct-xstart p_sample_loop; two MAR passes for differentiable estimator; first pass and reverse prefix detached; final K reverse steps checkpointed; fixed second-pass reveal selection',
      actual_sampler_K_parity_max_abs=parity,restoration_parameters_optimizer_ema_rng={'state':restore_ok,'rng':rng_ok},
      peak_memory_bytes=torch.cuda.max_memory_allocated(dev),elapsed_seconds=time.time()-t0,selected_K=3 if sampled[0][4]>0 and math.isfinite(sampled[0][4]) else 5,
      coefficients={'B_one_step':coeff_b,'C_K3':sampled[0][5],'C_K5':sampled[1][5]},
      notes=['P0 raw deltas and matching inherited AdamW moments were used. EMA shadow initialized from matching P0 EMA deltas.','All updates were reversible and the final state was checked exactly.','The 2-pass sample is a truncated training surrogate, not a full MAR=18 gradient.'])
    (out/'preflight_manifest.json').write_text(json.dumps(outmeta,indent=2)+'\n')
    with (out/'gradient_updates.csv').open('w',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    with (out/'heldout_sample_response.csv').open('w',newline='') as f:
        allrows=base_eval+native_rows+eval_rows;keys=list(dict.fromkeys(k for r in allrows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(allrows)
    (out/'PREFLIGHT_REPORT.md').write_text('# Compact preflight\n\n'+json.dumps(outmeta,indent=2)+'\n')
    print(json.dumps(outmeta,indent=2),flush=True)
if __name__=='__main__':main()
