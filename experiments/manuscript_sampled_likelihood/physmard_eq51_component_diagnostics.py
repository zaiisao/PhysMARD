#!/usr/bin/env python3
"""Frozen Eq.51 component attribution and reversible AdamW interventions.

Place in experiments/manuscript_sampled_likelihood/ on
research/manuscript-sampled-likelihood (e199a695 or later). Run from repo root.
No persistent optimizer updates or checkpoint writes. Trusted local checkpoints only.
"""
from __future__ import annotations
import argparse
import csv
import gc
import importlib.util
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

COMP = ('height', 'pitch', 'stick_velocity', 'slide_velocity', 'free_velocity')
OBJECTIVES = ('native', *COMP, 'full_eq51')
PRIMARY = ('root_energy_stick', 'relative_energy_stick', 'stick_speed',
           'swing_speed', 'cancellation')
ESTIMATORS = ('B', 'C')
EPS = 1e-12


def args_parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--models', nargs='+', choices=['P0','A','B','C'], default=['P0','A','B','C'])
    p.add_argument('--variants', nargs='+', choices=['raw','ema'], default=['raw','ema'])
    p.add_argument('--matrix-motions', type=int, default=12)
    p.add_argument('--draws', type=int, default=2)
    p.add_argument('--cal-batches', type=int, default=2)
    p.add_argument('--cal-size', type=int, default=4)
    p.add_argument('--holdout-size', type=int, default=4)
    p.add_argument('--budget', type=float, default=.10)
    p.add_argument('--K', type=int, default=3)
    p.add_argument('--mar', type=int, default=18)
    p.add_argument('--cfg', type=float, default=4.5)
    p.add_argument('--seed', type=int, default=2026121701)
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--skip-reversible', action='store_true')
    p.add_argument('--skip-mar', action='store_true', help='Only if native MAR is unavailable; report this limitation.')
    return p.parse_args()


def load_campaign(repo):
    f = repo / 'experiments/manuscript_sampled_likelihood/campaign.py'
    spec = importlib.util.spec_from_file_location('eq51_manuscript_campaign', f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def scalar(x):
    return float(x.detach().cpu()) if torch.is_tensor(x) else float(x)


def finite(x):
    return x is not None and math.isfinite(float(x))


def safe_mean(x):
    x = [float(y) for y in x if finite(y)]
    return float(np.mean(x)) if x else float('nan')


def safe_ratio(a,b):
    return a/b if finite(a) and finite(b) and abs(b)>EPS else float('nan')


def flat_grad(loss, params, retain=True):
    if not loss.requires_grad:
        return torch.cat([torch.zeros_like(p).flatten() for p in params])
    gs = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g.detach()).float().flatten()
                      for p,g in zip(params,gs)])


def norm(g):
    return scalar(torch.linalg.vector_norm(g))


def dot(a,b):
    return scalar(torch.dot(a,b))


def cosine(a,b):
    return safe_ratio(dot(a,b),norm(a)*norm(b))


def assign_flat(model,names,vec):
    params=dict(model.named_parameters()); offset=0
    for p in model.parameters(): p.grad=None
    for n in names:
        p=params[n]; count=p.numel()
        p.grad=vec[offset:offset+count].reshape_as(p).to(p.dtype).clone()
        offset+=count
    if offset!=vec.numel(): raise RuntimeError('gradient parameter packing mismatch')


def state_vector(model,names):
    pp=dict(model.named_parameters())
    return torch.cat([pp[n].detach().float().flatten() for n in names])


def source_indices(ds,split,n,seed):
    """Use full-record IDs, not tagged crop aliases, and sample without replacement."""
    ids=set(x.strip() for x in Path(split).read_text().splitlines() if x.strip())
    pool=[i for i,k in enumerate(ds.name_list) if k in ids]
    if len(pool)<n: raise RuntimeError(f'Need {n} full-record motions; found {len(pool)}')
    return random.Random(seed).sample(pool,n)


def make_data(T,model,ae,p3,mean,std,ds,indices,device,seed):
    T.C.seed_all(seed,device)
    captions,motion,frames=default_collate([ds[i] for i in indices])
    motion=motion.to(device,dtype=torch.float32); frames=frames.to(device,dtype=torch.long)
    with torch.no_grad():
        lat=ae.encode(motion)
        text=model.encode_text(captions)
        geom,states=p3.sample(motion,frames,text,mean,std)
    return dict(captions=list(captions),motion=motion,frames=frames,tok=frames//4,
                lat=lat,geom=geom,states=states,ids=[str(ds.name_list[i]) for i in indices],
                indices=list(indices),seed=seed)


def metrics_one(T,pred_norm,geom,states,n,mean,std):
    """Same destination landmark and 20 fps as Eq.51. Use only valid frames.
    Differentiable diagnostics, not extra training losses. Energies are m^2/s^2.
    Cancellation = -2<E[U.W]> / E[|U|^2+|W|^2], with W the relative velocity.
    Relative velocity includes the change in root heading.
    """
    phys=pred_norm[:,:n].float()*std[None,None]+mean[None,None]
    states=states[:,:,:n]
    joints=T.recover_from_ric(phys,22)
    ank=joints[:,:,[7,8]].transpose(1,2)
    toe=joints[:,:,[10,11]].transpose(1,2)
    pts=T.support_point_positions(ank.reshape(2,n,3),toe.reshape(2,n,3),
                                  geom.reshape(2,6)).reshape(1,2,n,3,3)
    prev,cur=states[:,:,:-1],states[:,:,1:]
    ix=torch.where(cur>=5,2,1)[...,None,None].expand(-1,-1,-1,1,3)
    p1=pts[:,:,1:].gather(3,ix).squeeze(3)
    p0=pts[:,:,:-1].gather(3,ix).squeeze(3)
    world=(p1[...,[0,2]]-p0[...,[0,2]])*20.
    root=joints[:,:,0,:][...,[0,2]]
    u=(root[:,1:]-root[:,:-1])[:,None].expand_as(world)*20.
    w=world-u
    sq=lambda a:a.square().sum(-1)
    speed=lambda a:torch.sqrt(sq(a)+1e-12)
    stick=(prev==cur)&((cur==1)|(cur==3)|(cur==5))
    same_region=((((prev>=1)&(prev<=2))&((cur>=1)&(cur<=2)))|(((prev>=3)&(prev<=4))&((cur>=3)&(cur<=4)))|((prev>=5)&(cur>=5)))
    slide=same_region&~stick; free=~(stick|slide)
    air=(prev==0)&(cur==0)
    m={}
    def masked(name,x,mask):
        if bool(mask.any()): m[name]=x[mask].mean()
    masked('root_energy_stick',sq(u),stick)
    masked('relative_energy_stick',sq(w),stick)
    masked('world_energy_stick',sq(world),stick)
    masked('stick_speed',speed(world),stick)
    masked('swing_speed',speed(world),air)
    masked('free_speed',speed(world),free)
    masked('slide_speed',speed(world),slide)
    if bool(stick.any()):
        eu=m['root_energy_stick']; ew=m['relative_energy_stick']
        cross=(2*(u*w).sum(-1))[stick].mean()
        m['cross_term']=cross
        m['cancellation']=-cross/(eu+ew+1e-8)
        m['direction_cosine']=cross/(2*torch.sqrt(eu*ew+1e-12))
        m['energy_identity_error']=m['world_energy_stick']-eu-ew-cross
    m['root_travel']=speed(root[:,1:]-root[:,:-1]).sum()
    m['root_energy_all']=sq(u).mean()
    m['relative_energy_all']=sq(w).mean()
    # Air/slide occupancy is defined by actual geometry, not merely the fixed plan.
    selected=pts.gather(3,torch.where(states>=5,2,1)[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)
    masked('contact_height_abs',selected[...,1].abs(),states!=0)
    masked('air_height',selected[...,1],states==0)
    # Plan-independent ball/toe near-floor speed, same landmark at both endpoints.
    pads=pts[:,:,:,1:,:]
    velpads=(pads[:,:,1:,:,[0,2]]-pads[:,:,:-1,:,[0,2]])*20.
    low=(pads[:,:,1:,:,1].abs()<=.02)&(pads[:,:,:-1,:,1].abs()<=.02)
    masked('near_floor_speed',speed(velpads),low)
    m['near_floor_fraction']=low.float().mean()
    m['airborne_fraction']=(pads[...,1].min(dim=-1).values>.02).float().mean()
    m['penetration_depth_mean']=torch.relu(-pads[...,1]).mean()
    m['penetration_fraction']=(pads[...,1]<-.001).float().mean()
    m['penetration_max']=torch.relu(-pads[...,1]).max()
    rel=joints-joints[:,:,:1]
    m['pose_temporal_rms']=torch.sqrt((rel[:,1:]-rel[:,:-1]).square().mean()+1e-12)
    if n>=3:
        triplet=stick[:,:,1:]&stick[:,:,:-1]&(states[:,:,2:]==states[:,:,:-2])
        masked('stick_acceleration',speed((world[:,:,1:]-world[:,:,:-1])*20.),triplet)
    return m,dict(stick=int(stick.sum()),air=int(air.sum()),slide=int(slide.sum()),free=int(free.sum()))


def batch_metrics(T,pred,dat,mean,std):
    return [metrics_one(T,pred[i:i+1],dat['geom'][i:i+1],dat['states'][i:i+1],
                        int(dat['frames'][i]),mean,std)[0] for i in range(len(dat['ids']))]


def compute_gradients(T,model,params,ae,p3,mean,std,dat,est,seed,K):
    T.C.seed_all(seed,dat['motion'].device)
    native=T.C.batch_native(model,dat['lat'],dat['captions'],dat['tok'],dat['geom'],dat['states'])
    ng=flat_grad(native['loss'],params,retain=False)
    aux,pred,meta=T.calc_aux(model,ae,native,dat['captions'],dat['tok'],dat['frames'],dat['motion'],
        dat['geom'],dat['states'],mean,std,p3.calibration,est,1,K,seed+7919)
    raw,split,_=T.residual_components(pred,dat['geom'],dat['states'],dat['frames'],mean,std,p3.calibration)
    # Original production weighting; for one source per matrix row, this positive
    # scalar does not change component-gradient direction. Multi-source interventions
    # reproduce the different B/C weighting conventions of the actual campaign.
    weight=torch.ones(len(dat['ids']),device=pred.device,dtype=torch.float64)
    if est=='B':
        sig=torch.as_tensor(model.DiffMLPs.train_diffusion.posterior_variance,device=pred.device,dtype=torch.float64)
        weight=1/(2*sig[meta['physics_t'].clamp_min(1)])
    terms={k:(v.double()*weight).mean().float()*model.c_pidm
           for k,v in {'height':raw['height'],'pitch':raw['pitch'],**split}.items()}
    combined=sum(terms.values())
    if not torch.allclose(combined.detach(),aux.detach(),rtol=5e-4,atol=2e-6):
        raise RuntimeError(f'Eq.51 partition mismatch: sum={scalar(combined)} production={scalar(aux)}')
    gg={'native':ng}
    for k in COMP: gg[k]=flat_grad(terms[k],params)
    gg['full_eq51']=sum(gg[k] for k in COMP)
    return gg,pred,terms,meta,scalar(native['loss'])


class CsvSink:
    def __init__(self,path): self.path=path;self.f=None;self.w=None
    def add(self,row):
        if self.f is None:
            self.f=self.path.open('w',newline='');self.w=csv.DictWriter(self.f,fieldnames=list(row));self.w.writeheader()
        self.w.writerow(row)
    def flush(self):
        if self.f:self.f.flush()
    def close(self):
        if self.f:self.f.close()


def matrix_case(T,model,params,ae,p3,mean,std,dat,est,seed,draw,model_id,variant,args,sinks):
    gg,pred,terms,meta,native_loss=compute_gradients(T,model,params,ae,p3,mean,std,dat,est,seed,args.K)
    metrics,counts=metrics_one(T,pred,dat['geom'],dat['states'],int(dat['frames'][0]),mean,std)
    # Include loss-component gradients against other components, not just native/total.
    nn=norm(gg['native']); norms={k:norm(g) for k,g in gg.items()}
    common=dict(checkpoint=model_id,variant=variant,estimator=est,source=dat['ids'][0],draw=draw,seed=seed,
                timestep=scalar(meta['physics_t'].float().mean()) if meta['physics_t'] is not None else '',
                stick_count=counts['stick'],air_count=counts['air'],slide_count=counts['slide'],free_count=counts['free'])
    for k in OBJECTIVES:
        for l in OBJECTIVES:
            sinks['cosines'].add(dict(**common,objective=k,other=l,gradient_norm=norms[k],other_norm=norms[l],
                cosine=cosine(gg[k],gg[l]),dot=dot(gg[k],gg[l]),
                objective_value=(native_loss if k=='native' else scalar(sum(terms.values())) if k=='full_eq51' else scalar(terms[k]))))
    for met,m in metrics.items():
        # Non-smooth occupancy/threshold counts are still evaluated after actual steps,
        # but no gradient is reported for these quantities.
        if met in ('energy_identity_error','near_floor_fraction','airborne_fraction','penetration_fraction') or not m.requires_grad:
            continue
        mg=flat_grad(m,params); mv=scalar(m); mn=norm(mg)
        for k,g in gg.items():
            gn=norms[k]; deriv=-dot(mg,g); cs=cosine(mg,g)
            # Unit-length descent and a matched native-relative auxiliary budget.
            # Raw derivative = native/physical loss descent; budget derivative is
            # extra auxiliary effect, not the entire native + auxiliary step.
            budget_scale=(min(10.,args.budget*nn/gn) if gn>EPS else 0.) if k!='native' else 1.
            sinks['directions'].add(dict(**common,objective=k,metric=met,metric_value=mv,
                metric_grad_norm=mn,objective_grad_norm=gn,gradient_cosine=cs,
                raw_directional=deriv,unit_directional=safe_ratio(deriv,gn),
                budget_scale=budget_scale,budget_directional=deriv*budget_scale,
                native_directional=-dot(mg,gg['native']),
                # Relative change per unit learning-rate, descriptive only.
                budget_relative_directional=safe_ratio(deriv*budget_scale,abs(mv))))
        del mg
    del gg,pred,terms,metrics


@torch.no_grad()
def heldout_outputs(T,model,ae,mean,std,dat,seed,args):
    pred,_,_=T.fullmask_sampled(model,ae,dat['captions'],dat['geom'],dat['states'],dat['tok'],
                dat['frames'],mean,std,args.K,seed,tail_checkpoint=False,grad=False)
    out={'allmask_ddpm':batch_metrics(T,pred,dat,mean,std)}
    if not args.skip_mar:
        T.C.seed_all(seed+401,dat['motion'].device)
        maxframes=int(dat['frames'].max())
        z=model.generate(dat['captions'],dat['tok'],timesteps=args.mar,cond_scale=args.cfg,temperature=1.,
            hard_pseudo_reorder=False,geometry=dat['geom'],contact_states=dat['states'][...,:maxframes])
        pred=T.PhysMARD.decoder_time_major(ae.decode(z)).float()
        out['native_mar']=batch_metrics(T,pred,dat,mean,std)
    # Fixed paired native loss on each held-out source. This is independent of generation.
    rec=[]
    for i in range(len(dat['ids'])):
        T.C.seed_all(seed+701+i,dat['motion'].device)
        d=T.C.batch_native(model,dat['lat'][i:i+1],dat['captions'][i:i+1],dat['tok'][i:i+1],
                           dat['geom'][i:i+1],dat['states'][i:i+1])
        rec.append({'native_loss':d['loss']})
    out['native_reconstruction']=rec
    return {mode:[{k:scalar(v) for k,v in row.items()} for row in rows] for mode,rows in out.items()}


def reversible(T,model,ema,opt,names,params,ae,p3,mean,std,cal,val,est,model_id,block,seed,args,sink):
    # Raw weights and their own matching inherited AdamW moments, never EMA + raw moments.
    snap=T.C.snapshot(model,ema,opt,names)
    initial=state_vector(model,names)
    try:
        gg,pred,terms,meta,_=compute_gradients(T,model,params,ae,p3,mean,std,cal,est,seed,args.K)
        del pred,terms,meta
        ng=gg['native']; nn=norm(ng)
        eval_seed=seed+100000
        base=heldout_outputs(T,model,ae,mean,std,val,eval_seed,args)
        native=None; native_delta=None
        for obj in OBJECTIVES:
            T.C.restore(model,ema,opt,names,snap)
            g=gg[obj]; gn=norm(g)
            alpha=0. if obj=='native' or gn<=EPS else min(10.,args.budget*nn/gn)
            total=ng if obj=='native' else ng+alpha*g
            assign_flat(model,names,total)
            opt.step()  # Exactly one temporary update; no second step during measurement.
            delta=state_vector(model,names)-initial
            actual=heldout_outputs(T,model,ae,mean,std,val,eval_seed,args)
            if obj=='native': native=actual;native_delta=delta.clone()
            inc=norm(delta-native_delta)
            for mode,rows in actual.items():
                for i,row in enumerate(rows):
                    for metric,value in row.items():
                        b=base[mode][i].get(metric,float('nan')); n=native[mode][i].get(metric,float('nan'))
                        sink.add(dict(checkpoint=model_id,variant='raw',estimator=est,calibration_block=block,
                            calibration_sources=';'.join(cal['ids']),source=val['ids'][i],eval_seed=eval_seed,
                            evaluation=mode,objective=obj,metric=metric,initial=b,native_only=n,after=value,
                            delta_vs_initial=value-b,delta_vs_native=value-n,relative_delta_vs_native=safe_ratio(value-n,abs(n)),
                            alpha=alpha,realized_aux_ratio=safe_ratio(alpha*gn,nn),native_grad_norm=nn,
                            objective_grad_norm=gn,actual_update_norm=norm(delta),incremental_adamw_norm=inc))
            sink.flush()
        del gg
    finally:
        T.C.restore(model,ema,opt,names,snap)
        # Small necessary correctness invariant: no temporary step may leak into the next comparison.
        if not torch.equal(initial,state_vector(model,names)):
            raise RuntimeError('reversible parameter restoration failed')


def aggregate(path,out,group_keys,value_keys,boot,seed):
    """Cluster by source before bootstrap; repeated draws/blocks are averaged within source."""
    if not path.exists():return []
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    with path.open() as f:
        for row in csv.DictReader(f):
            key=tuple(row[k] for k in group_keys)
            for val in value_keys:
                try: x=float(row[val])
                except (ValueError,TypeError):continue
                if math.isfinite(x):groups[key][val][row['source']].append(x)
    rng=np.random.default_rng(seed);results=[]
    for key,group in sorted(groups.items()):
        for val,by_source in group.items():
            x=np.array([np.mean(v) for v in by_source.values()]);n=len(x)
            if not n:continue
            sim=x[rng.integers(0,n,(boot,n))].mean(1)
            results.append(dict(**dict(zip(group_keys,key)),quantity=val,n_sources=n,mean=float(x.mean()),
                median=float(np.median(x)),ci_low=float(np.quantile(sim,.025)),ci_high=float(np.quantile(sim,.975)),
                positive_fraction=float((x>0).mean()),negative_fraction=float((x<0).mean())))
    if results:
        with out.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    return results


def report(out,directions,reversible_rows,args):
    def fmt(v):return f'{v:+.3g}' if finite(v) else 'NA'
    def cell(row):return f"{fmt(row['mean'])} [{fmt(row['ci_low'])}, {fmt(row['ci_high'])}]" if row else 'NA'
    d={(r['checkpoint'],r['variant'],r['estimator'],r['objective'],r['metric']):r for r in directions if r['quantity']=='budget_directional'}
    v={(r['checkpoint'],r['estimator'],r['evaluation'],r['objective'],r['metric']):r for r in reversible_rows if r['quantity']=='delta_vs_native'}
    lines=['# Eq.51 component diagnostics — frozen checkpoints','',
      'No persistent training. All parameter interventions were single reversible AdamW steps on raw weights with their matching moments.',
      'B=all-mask one-step, inverse variance; C=all-mask completed DDPM, final K reverse steps differentiated, uniform weighting.',
      'Primary matrices show the auxiliary-only directional effect at the matched gradient budget, not finite changes and not the native+auxiliary total.',
      'Lower sticking speed and higher cancellation are desirable; movement-energy or swing-speed decreases may indicate suppression, not improvement.',
      'Bootstrap intervals resample source motions, not training seeds; optimizer interventions are local and cannot establish long-term effects.',
      'Near-floor/occupancy masks are fixed at the current output for gradient diagnostics; finite-step evaluation recomputes masks. Free is not identical to airborne.',
      'Native MAR changes are measured on disjoint motions with fixed plans and paired random draws. No text-prior or long-term training claim.',
      '']
    for cp in args.models:
        for var in args.variants:
            for est in ESTIMATORS:
                lines += [f'## {cp} / {var} / {est}: budgeted gradient directions','',
                          '| Objective | '+' | '.join(PRIMARY)+' |','|---|'+'---:|'*len(PRIMARY)]
                for obj in OBJECTIVES:
                    lines.append('| '+obj+' | '+' | '.join(cell(d.get((cp,var,est,obj,m))) for m in PRIMARY)+' |')
                lines.append('')
    if v:
        for cp in args.models:
            for est in ESTIMATORS:
                for mode in ('allmask_ddpm','native_mar'):
                    if not any(k[:3]==(cp,est,mode) for k in v):continue
                    lines += [f'## {cp} / {est}: reversible {mode} differences vs native-only','',
                              '| Objective | '+' | '.join(PRIMARY)+' |','|---|'+'---:|'*len(PRIMARY)]
                    for obj in (*COMP,'full_eq51'):
                        lines.append('| '+obj+' | '+' | '.join(cell(v.get((cp,est,mode,obj,m))) for m in PRIMARY)+' |')
                    lines.append('')
    lines += ['## Interpretation checklist','',
      '1. Does sticking-only reduce stick speed and increase cancellation while preserving root/relative movement and swing?',
      '2. Do sliding/free terms independently suppress movement, or does sticking alone already do so?',
      '3. Do height/pitch oppose sticking or alter movement? Consult gradient_cosines_summary.csv and finite-step results.',
      '4. Are incentives present at P0/A, or altered by B/C training? Compare raw and EMA direction matrices.',
      '5. Does local all-mask behavior transfer to native MAR? Do not infer transfer from a decrease in the training residual alone.',
      '6. Missing cells indicate absent contact regimes or unavailable gradients; do not treat missing values as zeros.',
      '7. Equal Euclidean gradient budgets do not imply equal AdamW displacements; see incremental_adamw_norm.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    args=args_parse();repo=args.repo.resolve();T=load_campaign(repo);C=T.C
    dev=torch.device(args.device);torch.cuda.set_device(dev);torch.set_num_threads(4)
    out=(args.output or (repo/'experiments/manuscript_sampled_likelihood/results/component_gradient_diagnostics')).resolve()
    out.mkdir(parents=True,exist_ok=True)
    start=time.time();C.seed_all(args.seed,dev)
    model,ema,opt,names,_=T.model_init(dev);model.eval();ema.eval()
    ae,p3,mean,std,meann,stdn=C.load_frozen(dev)
    params=[dict(model.named_parameters())[n] for n in names]
    manifest=json.loads((repo/'experiments/manuscript_sampled_likelihood/checkpoint_manifest.json').read_text())
    checkpoints={k:manifest[v] for k,v in {'P0':'initializer_P0','A':'A_plus1000','B':'B_plus1000','C':'C_plus1000'}.items()}
    def dataset(split):
        C.seed_all(args.seed,dev)
        return T.Text2MotionDataset(meann,stdn,str(C.DATA/f'{split}.txt'),'t2m',str(C.DATA/'new_joint_vecs'),str(C.DATA/'texts'),4,196,20,evaluation=False)
    valds=dataset('val')
    vi=source_indices(valds,C.DATA/'val.txt',args.matrix_motions+(0 if args.skip_reversible else args.cal_batches*args.holdout_size),args.seed+11)
    matrix_data=[make_data(T,model,ae,p3,mean,std,valds,[idx],dev,args.seed+100+i) for i,idx in enumerate(vi[:args.matrix_motions])]
    cal_data=[];val_data=[]
    if not args.skip_reversible:
        trainds=dataset('train')
        ti=source_indices(trainds,C.DATA/'train.txt',args.cal_batches*args.cal_size,args.seed+12)
        for i in range(args.cal_batches):
            cal_data.append(make_data(T,model,ae,p3,mean,std,trainds,ti[i*args.cal_size:(i+1)*args.cal_size],dev,args.seed+200+i))
            val_data.append(make_data(T,model,ae,p3,mean,std,valds,vi[args.matrix_motions+i*args.holdout_size:args.matrix_motions+(i+1)*args.holdout_size],dev,args.seed+300+i))
        del trainds
    del valds
    (out/'manifest.json').write_text(json.dumps(dict(status='running',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        device=torch.cuda.get_device_name(dev),checkpoints=checkpoints,trainable_names=names,
        matrix_sources=[x['ids'][0] for x in matrix_data],calibration_sources=[x['ids'] for x in cal_data],
        intervention_holdout_sources=[x['ids'] for x in val_data],
        mode='eval-mode frozen gradient attribution; one temporary raw AdamW step',
        weighting='B inverse posterior variance, C uniform; equal auxiliary gradient cap with max coefficient 10; no smoothed history',
        metrics='valid fixed-plan support velocities, canonical physical units, independent geometric near-floor proxies'),indent=2)+'\n')
    sinks={k:CsvSink(out/f'{k}.csv') for k in ('directions','cosines','reversible')}
    try:
        for cp in args.models:
            ck=torch.load(checkpoints[cp]['path'],map_location='cpu',weights_only=False)
            if list(ck['optimizer_param_names'])!=names:raise RuntimeError(f'{cp} optimizer parameter-name order mismatch')
            for var in args.variants:
                model.load_state_dict(ck[f'{var}_contact'],strict=False)
                model.eval()
                for est in ESTIMATORS:
                    for i,dat in enumerate(matrix_data):
                        for draw in range(args.draws):
                            # Independent draws, identical across all checkpoints and variants.
                            matrix_case(T,model,params,ae,p3,mean,std,dat,est,args.seed+10000+100*i+draw,
                                        draw,cp,var,args,sinks)
                        sinks['directions'].flush();sinks['cosines'].flush()
                    print(f'MATRIX {cp} {var} {est} complete: {len(matrix_data)} sources x {args.draws} draws',flush=True)
            if not args.skip_reversible:
                model.load_state_dict(ck['raw_contact'],strict=False);ema.load_state_dict(ck['ema_contact'],strict=False)
                opt.load_state_dict(ck['optimizer']);C.optimizer_state_to_parameters(opt)
                model.eval()
                for est in ESTIMATORS:
                    for i,(cal,val) in enumerate(zip(cal_data,val_data)):
                        reversible(T,model,ema,opt,names,params,ae,p3,mean,std,cal,val,est,cp,i,
                                   args.seed+20000+i,args,sinks['reversible'])
                        print(f'REVERSIBLE {cp} {est} block {i+1}/{len(cal_data)} complete',flush=True)
            del ck;gc.collect();torch.cuda.empty_cache()
    finally:
        for s in sinks.values():s.close()
    d=aggregate(out/'directions.csv',out/'gradient_directions_summary.csv',
        ['checkpoint','variant','estimator','objective','metric'],['budget_directional','unit_directional','gradient_cosine','metric_value','native_directional'],args.bootstrap,args.seed)
    aggregate(out/'cosines.csv',out/'gradient_cosines_summary.csv',
        ['checkpoint','variant','estimator','objective','other'],['cosine','gradient_norm','objective_value'],args.bootstrap,args.seed+1)
    v=aggregate(out/'reversible.csv',out/'reversible_summary.csv',
        ['checkpoint','variant','estimator','evaluation','objective','metric'],['delta_vs_native','delta_vs_initial','relative_delta_vs_native','incremental_adamw_norm'],args.bootstrap,args.seed+2)
    report(out,d,v,args)
    p=out/'manifest.json';m=json.loads(p.read_text());m.update(status='complete',elapsed_seconds=time.time()-start);p.write_text(json.dumps(m,indent=2)+'\n')
    print(f'DONE: {out}',flush=True)


if __name__=='__main__':main()
