#!/usr/bin/env python3
"""Frozen target/AE feasibility and motion attenuation audit. No optimizer or training.
Run on research/gated-physical-likelihood (2da2a6a or compatible). Uses its exact
Eq.51 partition, P3, AE and coordinate recovery. Output-only; no checkpoint writes.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, random, sys, time
from pathlib import Path
from collections import defaultdict

SCALES = (0., .25, .5, .75, .9, .95, 1., 1.05, 1.25)
# Principal rays plus a smaller factorial grid. All share the (1,1) reference.
PAIRS = sorted(set([(a,1.) for a in SCALES]+[(1.,a) for a in SCALES]+[(a,a) for a in SCALES]
                   +[(a,b) for a in (.5,.75,.9,1.,1.1) for b in (.5,.75,.9,1.,1.1)]))
PARTS = ('contact_height','air_height','flat_pitch','other_pitch','stick_velocity','slide_velocity','free_velocity')
ROUTES = ('gt_direct','ae_direct','gt_encode_decode')

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); return mod

def args_parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd()); p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',type=Path,required=True); p.add_argument('--merge',nargs='+',type=Path)
    p.add_argument('--seed',type=int,default=2026121901); p.add_argument('--motions',type=int,default=128)
    p.add_argument('--shard',type=int,default=0); p.add_argument('--shards',type=int,default=1)
    p.add_argument('--posterior-draws',type=int,default=2); p.add_argument('--chunk',type=int,default=8)
    p.add_argument('--bootstrap',type=int,default=4000); return p.parse_args()

def dump_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))

def float_or_nan(x):
    try:return float(x)
    except (ValueError,TypeError):return float('nan')

def stats(rows,out,bootstrap,seed):
    import numpy as np
    rng=np.random.default_rng(seed)
    # Each draw is compared only to its own fixed path and route reference.
    key=lambda r:(r['source'],r['draw'],r['route'])
    base={key(r):r for r in rows if float(r['root_scale'])==float(r['foot_scale'])==1.}
    mets=['full_eq51','velocity_gated','constraint_only','stick_velocity','stick_speed','root_energy_stick',
          'relative_energy_stick','cancellation','root_travel','swing_speed','contact_height_abs',
          'penetration_depth_mean','feature_mse_gt','joint_rmse_gt','latent_mse_gt','knee_ankle_length_rmse_gt']
    groups=defaultdict(lambda:defaultdict(list)); comparisons=defaultdict(lambda:defaultdict(list))
    for r in rows:
        b=base[key(r)]; a,c=float(r['root_scale']),float(r['foot_scale'])
        g=(r['route'],a,c)
        for m in mets:
            v=float_or_nan(r[m]); z=float_or_nan(b[m])
            if math.isfinite(v) and math.isfinite(z):groups[(*g,m)][r['source']].append(v-z)
        # Relative reduction is normalized per source/draw; zero baseline is excluded.
        for m in ('full_eq51','velocity_gated','constraint_only','stick_velocity'):
            v=float_or_nan(r[m]); z=float_or_nan(b[m])
            if math.isfinite(v) and z>1e-9:groups[(*g,m+'_relative')][r['source']].append((v-z)/z)
    # Paired AE - GT at the unperturbed point, identical sampled geometry/path.
    refs={(r['source'],r['draw'],r['route']):r for r in base.values()}
    for (s,d,route),r in refs.items():
        if route!='ae_direct':continue
        gt=refs[(s,d,'gt_direct')]
        for m in mets+['stick_over_1sigma','stick_over_2sigma','stick_over_3sigma','stick_count']:
            v=float_or_nan(r[m]); z=float_or_nan(gt[m])
            if math.isfinite(v) and math.isfinite(z):comparisons[m][s].append(v-z)
    def summarize(vals):
        x=np.asarray([np.mean(v) for v in vals.values()]); n=len(x)
        sim=x[rng.integers(0,n,(bootstrap,n))].mean(axis=1)
        return dict(n_sources=n,mean=float(x.mean()),median=float(np.median(x)),ci_low=float(np.quantile(sim,.025)),ci_high=float(np.quantile(sim,.975)),negative_fraction=float((x<0).mean()),positive_fraction=float((x>0).mean()))
    summary=[dict(route=k[0],root_scale=k[1],foot_scale=k[2],metric=k[3],**summarize(v)) for k,v in sorted(groups.items()) if v]
    pair=[dict(metric=k,**summarize(v)) for k,v in sorted(comparisons.items()) if v]
    # Report absolute baseline values as well as the paired differences.
    baseline_groups=defaultdict(lambda:defaultdict(list))
    for r in base.values():
        for m in mets+['stick_over_1sigma','stick_over_2sigma','stick_over_3sigma','stick_count']:
            x=float_or_nan(r[m]);
            if math.isfinite(x):baseline_groups[(r['route'],m)][r['source']].append(x)
    absolute=[dict(route=k[0],metric=k[1],**summarize(v)) for k,v in sorted(baseline_groups.items()) if v]
    dump_csv(out/'suppression_summary.csv',summary);dump_csv(out/'ae_minus_gt.csv',pair);dump_csv(out/'baseline_summary.csv',absolute)
    lookup={(r['route'],r['root_scale'],r['foot_scale'],r['metric']):r for r in summary}
    def fmt(r):return 'NA' if not r else f"{r['mean']:+.5g} [{r['ci_low']:+.5g}, {r['ci_high']:+.5g}]"
    lines=['# Frozen target feasibility audit','',
           'No generator updates, optimizer steps, or posterior refits. All physics values are unweighted Eq.51 residuals; at fixed virtual-observation variance the NLL differs by a positive factor and a constant. Latent MSE is clean-target substitution cost, not a measured generator likelihood or full native forward loss.',
           'Direct support-velocity interventions preserve support height and pitch but can distort leg bone lengths; the encoder-decoder route tests realizability in the frozen AE range, not plausibility under the generator prior. Source-cluster paired bootstrap averages posterior draws within each source.', '', '## Unperturbed AE minus GT', '', '| Metric | Mean difference [95% CI] |', '|---|---:|']
    lines += [f"| {r['metric']} | {fmt(r)} |" for r in pair]
    for route in ROUTES:
        lines += ['',f'## {route}: paired difference from (1,1)','', '| Root scale | Foot scale | Gated risk | Sticking risk | Root travel | Latent target MSE | Knee-ankle length RMSE |','|---:|---:|---:|---:|---:|---:|---:|']
        for a,b in ((.95,1.),(1.,.95),(.95,.95),(.75,1.),(1.,.75),(.75,.75),(.5,.5),(0.,0.),(1.05,1.05)):
            lines.append(f'| {a} | {b} | '+' | '.join(fmt(lookup.get((route,a,b,m))) for m in ('velocity_gated','stick_velocity','root_travel','latent_mse_gt','knee_ankle_length_rmse_gt'))+' |')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')

def main():
    args=args_parse();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.merge:
        manifests=[json.loads((p/'manifest.json').read_text()) for p in args.merge]
        if any(m['status']!='complete' for m in manifests):raise RuntimeError('Incomplete worker')
        rows=[r for p in args.merge for r in read_csv(p/'cases.csv')]
        ids=[(r['source'],r['draw'],r['route'],r['root_scale'],r['foot_scale']) for r in rows]
        if len(ids)!=len(set(ids)):raise RuntimeError('Duplicate worker rows; use nonoverlapping shards')
        dump_csv(out/'cases.csv',rows);stats(rows,out,args.bootstrap,args.seed)
        (out/'manifest.json').write_text(json.dumps(dict(status='complete',workers=manifests,n_rows=len(rows)),indent=2));return
    import torch
    import numpy as np
    from torch.utils.data._utils.collate import default_collate
    repo=args.repo.resolve();sys.path.insert(0,str(repo));root=repo/'experiments/manuscript_sampled_likelihood'
    T=load(root/'campaign.py','target_feasibility_campaign'); G=load(root/'physmard_gated_likelihood_diagnostics.py','gated_feasibility')
    from utils.motion_process import recover_from_ric,recover_root_rot_pos,qrot
    from models.foot_contact.source.geometry import FOOT_JOINTS
    from models.foot_contact.source.model import support_point_positions
    dev=torch.device(args.device);torch.cuda.set_device(dev);torch.set_num_threads(2);T.C.seed_all(args.seed,dev)
    # Only the existing frozen text encoder is used from the generator.
    model,ema,opt,names,p0=T.model_init(dev);model.eval().requires_grad_(False);del ema,opt,p0;torch.cuda.empty_cache()
    ae,p3,mean,std,meann,stdn=T.C.load_frozen(dev)
    ds=T.Text2MotionDataset(meann,stdn,str(T.C.DATA/'val.txt'),'t2m',str(T.C.DATA/'new_joint_vecs'),str(T.C.DATA/'texts'),4,196,20,evaluation=False)
    ids=set(x.strip() for x in (T.C.DATA/'val.txt').read_text().splitlines() if x.strip())
    pool=[i for i,s in enumerate(ds.name_list) if s in ids]
    panel=random.Random(args.seed).sample(pool,args.motions)
    selected=list(enumerate(panel))[args.shard::args.shards]
    feet=[tuple(FOOT_JOINTS[s][:2]) for s in ('left','right')]
    def joints(x):return recover_from_ric(x.float()*std[None,None]+mean[None,None],22)
    def decode(z):return T.PhysMARD.decoder_time_major(ae.decode(z)).float()
    def components(x,g,s,n):
        raw,vs,j=T.residual_components(x,g,s,n,mean,std,p3.calibration)
        hs=G.gated_geometry_terms(j,g,s,n,p3.calibration)
        if not (torch.allclose(hs['contact_height']+hs['air_height'],raw['height'],rtol=5e-4,atol=2e-5) and torch.allclose(hs['flat_pitch']+hs['other_pitch'],raw['pitch'],rtol=5e-4,atol=2e-5) and torch.allclose(sum(vs.values()),raw['velocity'],rtol=5e-4,atol=2e-5)):
            raise RuntimeError('Production Eq.51 partition mismatch')
        return {**hs,**vs},j
    def kinematics(j,g,s):
        B,F=j.shape[:2];an=torch.stack([j[:,:,a] for a,t in feet],1);to=torch.stack([j[:,:,t] for a,t in feet],1)
        pts=support_point_positions(an.reshape(B*2,F,3),to.reshape(B*2,F,3),g.reshape(B*2,6)).reshape(B,2,F,3,3)
        prev,cur=s[:,:,:-1],s[:,:,1:];ix=torch.where(cur>=5,2,1)[...,None,None].expand(-1,-1,-1,1,3)
        p1=pts[:,:,1:].gather(3,ix).squeeze(3);p0=pts[:,:,:-1].gather(3,ix).squeeze(3)
        v=(p1[...,(0,2)]-p0[...,(0,2)])*20.;u=(j[:,1:,0,(0,2)]-j[:,:-1,0,(0,2)])[:,None]*20.;w=v-u
        stick=(prev==cur)&((cur==1)|(cur==3)|(cur==5));air=(prev==0)&(cur==0)
        return pts,u.expand_as(v),w,v,stick,air
    def perturb(x,g,s,n,pairs):
        # Shift both ankle and toe of each foot by the SAME world horizontal
        # translation, so the local sole geometry and pitch are unchanged.
        # Integrate (b-1)W using the SAME destination support point as Eq.48.
        # Root-velocity channels are multiplied by a, leaving yaw and y intact.
        phys=x*std[None,None]+mean[None,None];j=joints(x[:,:n]);_,u,w,v,_,_=kinematics(j,g,s[...,:n]);q,_=recover_root_rot_pos(phys[:,:n]);B=len(pairs)
        a=torch.tensor([p[0] for p in pairs],device=dev);b=torch.tensor([p[1] for p in pairs],device=dev)
        y=phys.expand(B,-1,-1).clone();y[:,:n,1:3]*=a[:,None,None]
        shift=torch.cat([torch.zeros_like(w[:,:,:1]),torch.cumsum(w/20.,dim=2)],2)*(b[:,None,None,None]-1.)
        xyz=torch.zeros(B,2,n,3,device=dev,dtype=y.dtype);xyz[...,(0,2)]=shift
        qs=q[:,None].expand(B,2,n,4).contiguous();local=qrot(qs,xyz.contiguous())
        for f,(ank,toe) in enumerate(feet):
            for joint in (ank,toe):y[:,:n,4+3*(joint-1):7+3*(joint-1)]+=local[:,f]
        norm=(y-mean[None,None])/std[None,None];norm[:,n:]=x[:,n:]
        # Enforce exact unchanged baseline (avoid normalization roundoff).
        for i,pair in enumerate(pairs):
            if pair==(1.,1.):norm[i]=x[0]
        return norm,u,w
    def emit(x,z,g,s,n,gt,zgt,pairs,route,source,draw,ref_u=None,ref_w=None):
        B=len(x);g=g.expand(B,*g.shape[1:]).contiguous();s=s.expand(B,*s.shape[1:]).contiguous();lens=torch.full((B,),n,device=dev,dtype=torch.long)
        # All physical metrics use unpadded frames; latent cost uses valid tokens.
        x=x[:,:n];s=s[...,:n];terms,j=components(x,g,s,lens);pts,u,w,v,stick,air=kinematics(j,g,s)
        sq=lambda a:a.square().sum(-1)
        def masked(a,m):
            count=m.sum((1,2));return torch.where(count>0,(a*m).sum((1,2))/count.clamp_min(1),torch.full_like(count,float('nan'),dtype=a.dtype))
        eu=masked(sq(u),stick);ew=masked(sq(w),stick);cross=masked(2*(u*w).sum(-1),stick)
        speed=sq(v).sqrt();sel=pts.gather(3,torch.where(s>=5,2,1)[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)
        contact=s!=0;gtj=joints(gt[:,:n]);root=j[:,:,0,(0,2)];sd=torch.as_tensor(p3.calibration['stick_speed_sd'],device=dev)
        # Knee-to-ankle distances (HumanML3D left/right knee 4/5, ankle 7/8).
        lengths=lambda jj:torch.linalg.vector_norm(jj[:,:,[7,8]]-jj[:,:,[4,5]],dim=-1)
        d={**terms,'full_eq51':sum(terms.values()),'velocity_gated':sum(terms[k] for k in G.ARM_PARTS['velocity_gated']),
           'constraint_only':sum(terms[k] for k in G.ARM_PARTS['constraint_only']),
           'stick_count':stick.sum((1,2)), 'stick_speed':masked(speed,stick), 'root_energy_stick':eu,'relative_energy_stick':ew,
           'cancellation':-cross/(eu+ew+1e-8),'root_travel':torch.linalg.vector_norm(root[:,1:]-root[:,:-1],dim=-1).sum(1),
           'swing_speed':masked(speed,air),'contact_height_abs':masked(sel[...,1].abs(),contact),
           'penetration_depth_mean':torch.relu(-pts[:,:,:,1:,1]).mean((1,2,3)),
           'feature_mse_gt':(x-gt[:,:n]).square().mean((1,2)), 'joint_rmse_gt':(j-gtj).square().sum(-1).mean((1,2)).sqrt(),
           'latent_mse_gt':(z[:,:,:n//4]-zgt[:,:,:n//4]).square().mean((1,2)),
           'knee_ankle_length_rmse_gt':(lengths(j)-lengths(gtj)).square().mean((1,2)).sqrt(),
           **{f'stick_over_{k}sigma':masked((speed>k*sd).float(),stick) for k in (1,2,3)}}
        if ref_u is not None:
            a=torch.tensor([p[0] for p in pairs],device=dev)[:,None,None,None];b=torch.tensor([p[1] for p in pairs],device=dev)[:,None,None,None]
            d['velocity_identity_max_error']=(v-(a*ref_u+b*ref_w)).abs().amax((1,2,3))
        else:d['velocity_identity_max_error']=torch.full((B,),float('nan'),device=dev)
        values={k:v.detach().cpu().tolist() for k,v in d.items()}
        rows=[]
        for i,(a,b) in enumerate(pairs):rows.append(dict(source=source,draw=draw,route=route,frames=n,root_scale=a,foot_scale=b,**{k:v[i] for k,v in values.items()}))
        return rows
    manifest=dict(status='running',seed=args.seed,shard=args.shard,shards=args.shards,posterior_draws=args.posterior_draws,source_ids=[ds.name_list[i] for _,i in selected],pairs=PAIRS,notes='Frozen P3 plans from GT, same geometry/path for GT and AE; no training; latent MSE is candidate substitution cost.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));started=time.time();allrows=[]
    with torch.no_grad(),(out/'cases.csv').open('w',newline='') as f:
        writer=None
        for ordinal,idx in selected:
            T.C.seed_all(args.seed+10000+ordinal,dev)
            cap,gt,frames=default_collate([ds[idx]]);gt=gt.to(dev,dtype=torch.float32);frames=frames.to(dev,dtype=torch.long);n=int(frames.item());source=str(ds.name_list[idx]);n=(n//4)*4;frames.fill_(n)
            if n<4:raise RuntimeError(f'Invalid length {source}: {n}')
            zgt=ae.encode(gt);rec=decode(zgt);txt=model.encode_text(cap)
            for draw in range(args.posterior_draws):
                T.C.seed_all(args.seed+100000+ordinal*100+draw,dev);g,s=p3.sample(gt,frames,txt,mean,std);s=s[...,:gt.shape[1]]
                for off in range(0,len(PAIRS),args.chunk):
                    pairs=PAIRS[off:off+args.chunk]; batch=[]
                    for route,x in [('gt_direct',gt),('ae_direct',rec)]:
                        cand,u,w=perturb(x,g,s,n,pairs);z=ae.encode(cand)
                        batch+=emit(cand,z,g,s,n,gt,zgt,pairs,route,source,draw,u,w)
                        if route=='gt_direct':batch+=emit(decode(z),z,g,s,n,gt,zgt,pairs,'gt_encode_decode',source,draw)
                    if writer is None:writer=csv.DictWriter(f,fieldnames=list(batch[0]));writer.writeheader()
                    writer.writerows(batch);allrows.extend(batch)
                f.flush()
            print(f'{source}: {n} frames, {args.posterior_draws} fixed-path draws',flush=True)
    stats(allrows,out,args.bootstrap,args.seed);manifest.update(status='complete',n_rows=len(allrows),elapsed_seconds=time.time()-started);(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('DONE',out,flush=True)

if __name__=='__main__':main()
