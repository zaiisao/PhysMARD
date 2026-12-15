#!/usr/bin/env python3
"""Frozen, reversible movement-constrained PIDM diagnostic.
Run on research/gated-physical-likelihood (2da2a6a or compatible).
Calibrate a low-dimensional displacement subspace using surrogate root VJPs
and finite differences of completed native MAR. No persistent training.
"""
from __future__ import annotations
import argparse, csv, gc, importlib.util, json, math, time, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def args_parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', choices=['P0','A'], required=True)
    p.add_argument('--estimator', choices=['B','C'], required=True)
    p.add_argument('--seed', type=int, default=2026121901)
    p.add_argument('--blocks', type=int, default=2)
    p.add_argument('--cal-size', type=int, default=4)
    p.add_argument('--holdout-size', type=int, default=4)
    p.add_argument('--rank', type=int, default=5, help='Maximum displacement subspace dimension, including ordinary PIDM displacement')
    p.add_argument('--budget', type=float, default=.10)
    p.add_argument('--K', type=int, default=3)
    p.add_argument('--mar', type=int, default=18)
    p.add_argument('--cfg', type=float, default=4.5)
    p.add_argument('--fd', type=float, default=.5, help='Central difference step relative to full B incremental displacement')
    p.add_argument('--bootstrap', type=int, default=4000)
    p.add_argument('--skip-allmask', action='store_true')
    return p.parse_args()


def root_vectors(T, pred, dat, mean, std):
    """Per-source vector of world xz root velocities at valid stick transitions.
    Double support is counted twice, consistent with the existing metrics.
    Each vector is normalized by sqrt(number of transitions), not coordinates.
    Empty vectors are kept for sources without sticking; never interpret as zero error.
    """
    out=[]
    for i,n in enumerate(dat['frames'].tolist()):
        x=pred[i:i+1,:n].float()*std[None,None]+mean[None,None]
        joints=T.recover_from_ric(x,22)
        root=joints[0,:,0,:][...,[0,2]]
        u=(root[1:]-root[:-1])*20.
        s=dat['states'][i,:,:n]; a,b=s[:,:-1],s[:,1:]
        mask=(a==b)&((b==1)|(b==3)|(b==5))
        v=u[None].expand(2,-1,-1)[mask]
        out.append(v.reshape(-1)/math.sqrt(max(1,v.shape[0])))
    return out


def pack(vectors):
    nonempty=[v for v in vectors if v.numel()]
    if not nonempty: raise RuntimeError('No sticking transitions in calibration block')
    return torch.cat(nonempty)/math.sqrt(len(nonempty))


def rms_errors(cur, ref):
    return [float(torch.linalg.vector_norm(a-b).detach().cpu()) if a.numel() else float('nan') for a,b in zip(cur,ref)]


def solve_frontier(r,J,levels=(0.,.25,.5,.75,1.)):
    """Solve tiny convex subproblems in an orthonormal displacement basis.
    a=e1 is ordinary auxiliary displacement. All candidates obey ||a||<=1.
    r is native-vs-frozen root drift; J maps coefficients to root changes.
    Constraints refer to total drift vs frozen checkpoint, not vs native.
    """
    r=np.asarray(r,dtype=np.float64); J=np.asarray(J,dtype=np.float64)
    d=J.shape[1]; e=np.zeros(d); e[0]=1.; zero=np.zeros(d)
    # Normalize for numerically well-scaled constraints (physical units reported separately).
    scale=max(np.linalg.norm(r),np.linalg.norm(J,ord=2),1e-12)
    rs=r/scale; Js=J/scale
    def err(a): return float(np.dot(rs+Js@a,rs+Js@a))
    def derr(a): return 2*Js.T@(rs+Js@a)
    ball={'type':'ineq','fun':lambda a:1.-a@a,'jac':lambda a:-2*a}
    m=minimize(err,zero,jac=derr,constraints=[ball],method='SLSQP',options={'ftol':1e-12,'maxiter':200})
    if not m.success or np.linalg.norm(m.x)>1.00001: raise RuntimeError('Minimum-drift subproblem: '+m.message)
    lo=math.sqrt(max(0.,err(m.x))); hi=math.sqrt(max(0.,err(e)))
    hi=max(lo,hi)
    out=[('C_min_drift',m.x,lo*scale,True)]
    for f in levels[1:]:
        tol=lo+f*(hi-lo)
        constraint={'type':'ineq','fun':lambda a,t=tol:t*t-err(a),'jac':lambda a:-derr(a)}
        s=minimize(lambda a:float((a-e)@(a-e)),m.x,jac=lambda a:2*(a-e),constraints=[ball,constraint],method='SLSQP',options={'ftol':1e-11,'maxiter':200})
        feasible=np.linalg.norm(s.x)<=1.00001 and err(s.x)<=tol*tol+1e-8
        if feasible: out.append((f'C_{f:.2f}',s.x,tol*scale,bool(s.success)))
    return out,scale


@torch.no_grad()
def set_vector(model,names,v):
    p=dict(model.named_parameters()); off=0
    for name in names:
        a=p[name]; k=a.numel(); a.copy_(v[off:off+k].view_as(a).to(a.dtype)); off+=k
    assert off==v.numel()


def orthogonalize(v,basis,base):
    v=v.float()
    # Twice-reorthogonalized modified Gram-Schmidt, no dense parameter Jacobian.
    initial=base.norm(v)
    for _ in range(2):
        for q in basis: v=v-torch.dot(v,q)*q
    n=base.norm(v)
    return v/n if math.isfinite(n) and n>max(1e-12,1e-5*initial) else None


@torch.no_grad()
def generate(T,model,ae,dat,mean,std,seed,args,mode):
    if mode=='native_mar':
        T.C.seed_all(seed+401,dat['motion'].device)
        z=model.generate(dat['captions'],dat['tok'],timesteps=args.mar,cond_scale=args.cfg,temperature=1.,hard_pseudo_reorder=False,geometry=dat['geom'],contact_states=dat['states'][...,:int(dat['frames'].max())])
        return T.PhysMARD.decoder_time_major(ae.decode(z)).float()
    pred,_,_=T.fullmask_sampled(model,ae,dat['captions'],dat['geom'],dat['states'],dat['tok'],dat['frames'],mean,std,args.K,seed,tail_checkpoint=False,grad=False)
    return pred


@torch.no_grad()
def evaluate(T,base,model,ae,dat,mean,std,seed,args):
    modes=['native_mar']+([] if args.skip_allmask else ['allmask_ddpm'])
    out={}
    for mode in modes:
        pred=generate(T,model,ae,dat,mean,std,seed,args,mode)
        vec=root_vectors(T,pred,dat,mean,std)
        metrics=base.batch_metrics(T,pred,dat,mean,std)
        out[mode]=([v.detach() for v in vec],[{k:base.scalar(v) for k,v in row.items()} for row in metrics])
    rec=[]
    for i in range(len(dat['ids'])):
        for retry in range(33):
            T.C.seed_all(seed+701+i+1009*retry,dat['motion'].device)
            try:
                d=T.C.batch_native(model,dat['lat'][i:i+1],dat['captions'][i:i+1],dat['tok'][i:i+1],dat['geom'][i:i+1],dat['states'][i:i+1]); break
            except ValueError as exc:
                if 'No valid masked tokens selected' not in str(exc) or retry==32: raise
        rec.append({'native_loss':base.scalar(d['loss'])})
    out['native_reconstruction']=(None,rec)
    return out


def run_block(T,base,model,ema,opt,names,params,ae,p3,mean,std,cal,val,args,block,writer,front):
    seed=args.seed+20000+block; eseed=seed+100000
    snap=T.C.snapshot(model,ema,opt,names); initial=base.state_vector(model,names)
    try:
        # Existing gated gradient partition and mask retry, no repeat of component matrices.
        gg,pred,terms,meta,_=base.compute_gradients(T,model,params,ae,p3,mean,std,cal,args.estimator,seed,args.K)
        ng=gg['native']; pg=gg['velocity_gated']; alpha=min(10.,args.budget*base.norm(ng)/max(base.norm(pg),1e-12))
        # VJP proposal directions are obtained at the frozen checkpoint from the
        # differentiable estimator. Actual MAR finite differences below calibrate them.
        h=pack(root_vectors(T,pred,cal,mean,std)); proposals=[]
        gen=torch.Generator(device=h.device); gen.manual_seed(seed+111)
        for i in range(max(0,args.rank-1)):
            v=h.detach() if i==0 else torch.randn(h.shape,device=h.device,generator=gen)
            v=v/v.norm().clamp_min(1e-12)
            proposals.append(base.flat_grad((h*v).sum(),params,retain=i<args.rank-2))
        del h,pred,terms,meta,gg
        def restore(): T.C.restore(model,ema,opt,names,snap)
        def adam(scale):
            restore(); base.assign_flat(model,names,ng+scale*alpha*pg); opt.step()
            return base.state_vector(model,names)
        def collect():
            return {split:evaluate(T,base,model,ae,dat,mean,std,eseed,args) for split,dat in [('cal',cal),('holdout',val)]}
        restore(); ref=collect()
        native_vec=adam(0.); native=collect()
        full_vec=adam(1.); full=collect()
        delta=full_vec-native_vec; budget=base.norm(delta)
        if budget<=1e-12: raise RuntimeError('Ordinary PIDM incremental displacement is zero')
        basis=[delta/budget]
        for v in proposals:
            q=orthogonalize(v,basis,base)
            if q is not None: basis.append(q)
        del proposals
        refh=pack(ref['cal']['native_mar'][0]); nh=pack(native['cal']['native_mar'][0]); bh=pack(full['cal']['native_mar'][0]); r=nh-refh
        columns=[bh-nh]
        # Finite differences on the actual sampler, with identical RNG/plan.
        # First column is a secant to actual full AdamW B; other columns central.
        for q in basis[1:]:
            pp=[]
            for sign in (-1.,1.):
                set_vector(model,names,native_vec+sign*args.fd*budget*q)
                pred=generate(T,model,ae,cal,mean,std,eseed,args,'native_mar')
                pp.append(pack(root_vectors(T,pred,cal,mean,std)))
            columns.append((pp[1]-pp[0])/(2*args.fd))
        J=torch.stack(columns,dim=1).detach().cpu().double().numpy(); rr=r.detach().cpu().double().numpy()
        candidates,_=solve_frontier(rr,J)
        def record(label,values,vec,method,tol=float('nan'),predicted=float('nan'),solver_ok=True,coef=None):
            actual_norm=base.norm(vec-native_vec)
            calerr=float(torch.linalg.vector_norm(pack(values['cal']['native_mar'][0])-refh).cpu())
            hoerr=float(torch.linalg.vector_norm(pack(values['holdout']['native_mar'][0])-pack(ref['holdout']['native_mar'][0])).cpu())
            feas=calerr<=tol+max(1e-8,1e-4*tol) if math.isfinite(tol) else None
            front.writerow(dict(checkpoint=args.checkpoint,estimator=args.estimator,seed=args.seed,block=block,arm=label,method=method,rank=len(basis),alpha=alpha,full_budget=budget,incremental_norm=actual_norm,total_norm=base.norm(vec-initial),target_rms=tol,predicted_rms=predicted,cal_rms=calerr,holdout_rms=hoerr,cal_feasible=feas,holdout_feasible=hoerr<=tol+max(1e-8,1e-4*tol) if math.isfinite(tol) else None,solver_ok=solver_ok,coefficients=json.dumps(coef.tolist()) if coef is not None else ''))
            for split,dat in [('cal',cal),('holdout',val)]:
                for mode,(vectors,metrics) in values[split].items():
                    if vectors is not None:
                        ef=rms_errors(vectors,ref[split][mode][0]); en=rms_errors(vectors,native[split][mode][0])
                    for i,met in enumerate(metrics):
                        met=dict(met)
                        if vectors is not None: met.update(root_trajectory_rms=ef[i],root_trajectory_rms_vs_native=en[i])
                        for key,value in met.items():
                            if key=='root_trajectory_rms': bv=0. if math.isfinite(value) else float('nan'); nv=rms_errors(native[split][mode][0],ref[split][mode][0])[i]
                            elif key=='root_trajectory_rms_vs_native': bv=rms_errors(ref[split][mode][0],native[split][mode][0])[i]; nv=0. if math.isfinite(value) else float('nan')
                            else: bv=ref[split][mode][1][i].get(key,float('nan')); nv=native[split][mode][1][i].get(key,float('nan'))
                            writer.writerow(dict(checkpoint=args.checkpoint,estimator=args.estimator,seed=args.seed,block=block,split=split,source=dat['ids'][i],evaluation=mode,arm=label,metric=key,initial=bv,native_only=nv,after=value,delta_vs_initial=value-bv,delta_vs_native=value-nv,incremental_norm=actual_norm,target_rms=tol,cal_feasible=feas))
        record('initial',ref,initial,'frozen'); record('A_native',native,native_vec,'adamw'); record('B_1.00',full,full_vec,'adamw')
        for f in (.125,.25,.5,.75):
            v=adam(f); record(f'B_{f:.3f}',collect(),v,'adamw')
        # Projection is a direct parameter displacement, not an AdamW step.
        # Optimizer state remains frozen/restored; evaluate actual feasibility.
        for label,a,tol,ok in candidates:
            v=native_vec.clone()
            for k,q in enumerate(basis): v.add_(q,alpha=float(a[k])*budget)
            set_vector(model,names,v)
            record(label,collect(),v,'direct_projected_displacement',tol,float(np.linalg.norm(rr+J@a)),ok,a)
        print(f'block {block} rank={len(basis)} budget={budget:.6g} native drift={float(r.norm()):.6g} full drift={float((bh-refh).norm()):.6g}',flush=True)
    finally:
        T.C.restore(model,ema,opt,names,snap)
        if not torch.equal(initial,base.state_vector(model,names)): raise RuntimeError('Restoration failed')


def main():
    args=args_parse(); repo=args.repo.resolve(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    if (out/'rows.csv').exists(): raise RuntimeError('Output already exists; use a fresh output directory')
    gated=load_module(repo/'experiments/manuscript_sampled_likelihood/physmard_gated_likelihood_diagnostics.py','gated')
    base=gated.load_base(repo); gated.install(base,[args.estimator],False)
    sys.path.insert(0,str(repo))
    T=base.load_campaign(repo); C=T.C; dev=torch.device(args.device); torch.cuda.set_device(dev); torch.set_num_threads(4); C.seed_all(args.seed,dev)
    model,ema,opt,names,_=T.model_init(dev); model.eval(); ema.eval(); ae,p3,mean,std,meann,stdn=C.load_frozen(dev)
    manifest=json.loads((repo/'experiments/manuscript_sampled_likelihood/checkpoint_manifest.json').read_text()); cp=manifest[{'P0':'initializer_P0','A':'A_plus1000'}[args.checkpoint]]
    ck=torch.load(cp['path'],map_location='cpu',weights_only=False)
    if list(ck['optimizer_param_names'])!=names: raise RuntimeError('Optimizer parameter-name mismatch')
    model.load_state_dict(ck['raw_contact'],strict=False); ema.load_state_dict(ck['ema_contact'],strict=False); opt.load_state_dict(ck['optimizer']); C.optimizer_state_to_parameters(opt); del ck
    params=[dict(model.named_parameters())[n] for n in names]
    def dataset(split):
        C.seed_all(args.seed,dev)
        return T.Text2MotionDataset(meann,stdn,str(C.DATA/f'{split}.txt'),'t2m',str(C.DATA/'new_joint_vecs'),str(C.DATA/'texts'),4,196,20,evaluation=False)
    td=dataset('train'); vd=dataset('val'); ti=base.source_indices(td,C.DATA/'train.txt',args.blocks*args.cal_size,args.seed+12); vi=base.source_indices(vd,C.DATA/'val.txt',args.blocks*args.holdout_size,args.seed+11)
    mf=dict(status='running',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},checkpoint=cp,device=torch.cuda.get_device_name(dev),method='surrogate root VJP subspace; actual MAR calibration; direct projected displacement; conditional matched coupling; no persistent training')
    (out/'manifest.json').write_text(json.dumps(mf,indent=2)+'\n'); start=time.time()
    fields='checkpoint estimator seed block split source evaluation arm metric initial native_only after delta_vs_initial delta_vs_native incremental_norm target_rms cal_feasible'.split()
    ff='checkpoint estimator seed block arm method rank alpha full_budget incremental_norm total_norm target_rms predicted_rms cal_rms holdout_rms cal_feasible holdout_feasible solver_ok coefficients'.split()
    with (out/'rows.csv').open('w',newline='') as f,(out/'frontier.csv').open('w',newline='') as g:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); front=csv.DictWriter(g,fieldnames=ff); front.writeheader()
        for i in range(args.blocks):
            cal=base.make_data(T,model,ae,p3,mean,std,td,ti[i*args.cal_size:(i+1)*args.cal_size],dev,args.seed+200+i)
            val=base.make_data(T,model,ae,p3,mean,std,vd,vi[i*args.holdout_size:(i+1)*args.holdout_size],dev,args.seed+300+i)
            run_block(T,base,model,ema,opt,names,params,ae,p3,mean,std,cal,val,args,i,writer,front); f.flush();g.flush();gc.collect();torch.cuda.empty_cache()
    base.aggregate(out/'rows.csv',out/'summary.csv',['checkpoint','estimator','split','evaluation','arm','metric'],['after','delta_vs_native','delta_vs_initial'],args.bootstrap,args.seed)
    mf.update(status='complete',elapsed_seconds=time.time()-start); (out/'manifest.json').write_text(json.dumps(mf,indent=2)+'\n'); print(f'DONE {out}',flush=True)

def merge():
    p=argparse.ArgumentParser(); p.add_argument('--merge',nargs='+',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    out=a.output; out.mkdir(parents=True,exist_ok=True)
    rows=[]; fronts=[]
    for worker in a.merge:
        m=json.loads((worker/'manifest.json').read_text())
        if m['status']!='complete': raise RuntimeError(f'Incomplete worker {worker}')
        with (worker/'rows.csv').open() as f: rows.extend(csv.DictReader(f))
        with (worker/'frontier.csv').open() as f: fronts.extend(csv.DictReader(f))
    def write(name,data):
        if not data:return
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write('rows.csv',rows);write('frontier.csv',fronts)
    # Calibration-only choice of the strongest attenuated B at no greater measured drift.
    # Held-out data are used only for evaluation, not selection.
    key=lambda r:tuple(r[k] for k in ('checkpoint','estimator','seed','block'))
    groups=defaultdict(list); met=defaultdict(list)
    for r in fronts:groups[key(r)].append(r)
    for r in rows:
        if r['evaluation']=='native_mar' and r['metric']=='stick_speed' and math.isfinite(float(r['after'])):met[key(r),r['arm'],r['split']].append(float(r['after']))
    matches=[]
    for k,fs in groups.items():
        for c in fs:
            if not c['arm'].startswith('C_'):continue
            feasible=[b for b in fs if (b['arm'].startswith('B_') or b['arm']=='A_native') and float(b['cal_rms'])<=float(c['cal_rms'])+1e-8 and met[k,b['arm'],'cal']]
            if not feasible or not met[k,c['arm'],'holdout']:continue
            b=min(feasible,key=lambda z:np.mean(met[k,z['arm'],'cal']))
            if not met[k,b['arm'],'holdout']:continue
            matches.append(dict(checkpoint=k[0],estimator=k[1],seed=k[2],block=k[3],C=c['arm'],B=b['arm'],C_cal_drift=c['cal_rms'],B_cal_drift=b['cal_rms'],C_holdout_drift=c['holdout_rms'],B_holdout_drift=b['holdout_rms'],C_cal_feasible=c['cal_feasible'],C_holdout_feasible=c['holdout_feasible'],C_holdout_stick=float(np.mean(met[k,c['arm'],'holdout'])),B_holdout_stick=float(np.mean(met[k,b['arm'],'holdout'])),delta_stick=float(np.mean(met[k,c['arm'],'holdout'])-np.mean(met[k,b['arm'],'holdout'])),delta_drift=float(c['holdout_rms'])-float(b['holdout_rms'])))
    write('calibration_matched_comparisons.csv',matches)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    summary=[]
    for cp,est in sorted({(r['checkpoint'],r['estimator']) for r in fronts}):
        fs=[r for r in fronts if (r['checkpoint'],r['estimator'])==(cp,est)]; fig,ax=plt.subplots(figsize=(8,5))
        for arm in sorted({r['arm'] for r in fs}):
            rr=[r for r in fs if r['arm']==arm and met[key(r),arm,'holdout']]
            if not rr:continue
            x=float(np.mean([float(r['holdout_rms']) for r in rr])); y=float(np.mean([np.mean(met[key(r),arm,'holdout']) for r in rr])); n=len(rr)
            marker='^' if arm.startswith('C_') else 'o'; ax.scatter(x,y,marker=marker);ax.annotate(arm,(x,y),fontsize=8,xytext=(3,3),textcoords='offset points')
            summary.append(dict(checkpoint=cp,estimator=est,arm=arm,blocks=n,mean_holdout_root_rms=x,mean_holdout_stick_speed=y,mean_incremental_norm=float(np.mean([float(r['incremental_norm']) for r in rr])),cal_feasible_fraction=float(np.mean([r['cal_feasible']=='True' for r in rr])) if arm.startswith('C_') else '',holdout_feasible_fraction=float(np.mean([r['holdout_feasible']=='True' for r in rr])) if arm.startswith('C_') else ''))
        ax.set(xlabel='Mean held-out root trajectory RMS error (m/s)',ylabel='Mean held-out sticking speed (m/s)',title=f'{cp} / estimator {est}: actual native MAR');fig.tight_layout();fig.savefig(out/f'frontier_{cp}_{est}.png',dpi=150);plt.close(fig)
    write('frontier_summary.csv',summary)
    # Source-clustered paired bootstrap over all workers (not over independent seeds).
    agg=defaultdict(lambda:defaultdict(list));rng=np.random.default_rng(17)
    for r in rows:
        if r['split']!='holdout':continue
        v=float(r['delta_vs_native'])
        if math.isfinite(v):agg[tuple(r[k] for k in ('checkpoint','estimator','evaluation','arm','metric'))][r['source']].append(v)
    boot=[]
    for k,d in sorted(agg.items()):
        x=np.array([np.mean(v) for v in d.values()]); sims=x[rng.integers(0,len(x),(4000,len(x)))].mean(1)
        boot.append(dict(**dict(zip(('checkpoint','estimator','evaluation','arm','metric'),k)),sources=len(x),mean_delta_vs_native=float(x.mean()),ci_low=float(np.quantile(sims,.025)),ci_high=float(np.quantile(sims,.975))))
    write('paired_source_bootstrap.csv',boot)
    lines=['# Movement-constrained PIDM: frozen diagnostic','','All points are actual finite native MAR interventions; C uses direct low-rank projected displacements, not AdamW. Calibration chooses candidates; holdout is not used in the solver. Constraints refer to the frozen checkpoint. A and B are replayed only as paired controls.','','| Checkpoint | Estimator | Arm | Blocks | Root RMS | Stick speed | Cal feasible | Holdout feasible |','|---|---|---|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['checkpoint']} | {r['estimator']} | {r['arm']} | {r['blocks']} | {r['mean_holdout_root_rms']:.6g} | {r['mean_holdout_stick_speed']:.6g} | {r['cal_feasible_fraction']} | {r['holdout_feasible_fraction']} |")
    lines+=['','Calibration-matched comparisons are in calibration_matched_comparisons.csv (negative delta_stick favors C, delta_drift reports held-out movement difference). No matching comparator means no valid calibration comparison, not a win. See paired_source_bootstrap.csv for source-clustered intervals versus native. The plot is descriptive over blocks, not a proof of dominance. A failed low-rank local projection does not rule out globally feasible directions. No training was performed.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n');print(f'Merged {len(a.merge)} workers into {out}')

if __name__=='__main__':
    if '--merge' in sys.argv: merge()
    else: main()
