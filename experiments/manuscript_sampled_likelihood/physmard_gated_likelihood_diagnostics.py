#!/usr/bin/env python3
"""PhysMARD: fixed-dimensional gated Gaussian virtual-observation diagnostics.
Run from research/manuscript-sampled-likelihood checkout at 9e85fcb9 or compatible.
Reuses the existing frozen component-diagnostic runner. No persistent training,
checkpoint writes, posterior fitting, or architectural changes. One reversible
AdamW update per candidate/block, followed by matched held-out generation.

Example (one worker):
  python /path/to/physmard_gated_likelihood_diagnostics.py --repo "$PWD" \
    --device cuda:0 --estimator B --models P0 --output /absolute/new/output
Merge completed workers (CPU):
  python /path/to/physmard_gated_likelihood_diagnostics.py --merge /path/to/worker1 /path/to/worker2 --output /path/to/merged
"""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

# Labels deliberately distinct from historical training arms B/C.
ARM_PARTS = {
    'full_eq51': ('contact_height', 'air_height', 'flat_pitch', 'other_pitch', 'stick_velocity', 'slide_velocity', 'free_velocity'),
    'velocity_gated': ('contact_height', 'air_height', 'flat_pitch', 'other_pitch', 'stick_velocity'),
    'height_gated': ('contact_height', 'flat_pitch', 'other_pitch', 'stick_velocity'),
    'constraint_only': ('contact_height', 'flat_pitch', 'stick_velocity'),
}
PRIMARY = ('stick_speed', 'cancellation', 'root_energy_stick', 'relative_energy_stick',
           'root_travel', 'swing_speed', 'contact_height_abs', 'air_height',
           'penetration_depth_mean', 'penetration_fraction', 'airborne_fraction',
           'pose_temporal_rms', 'near_floor_speed', 'stick_acceleration', 'native_loss')


def gated_geometry_terms(joints, geometry, states, lengths, calibration):
    """Exact partition of current Eq.51 height/pitch into applicable/other entries.
    Uses the current ball/toe support point and calibrated scales, not an old
    incompatible geometry representation. Inactive mean residual coordinates
    are zero; conceptual Gaussian observation dimensionality is unchanged.
    """
    import torch
    from models.foot_contact.source.geometry import FOOT_JOINTS
    from models.foot_contact.source.model import (
        GEOMETRY_DIM, foot_frame, flat_ankle_to_toe_angle, support_point_positions,
    )
    b, f = joints.shape[:2]
    geom = geometry.detach().reshape(b * 2, GEOMETRY_DIM)
    states = states[..., :f]
    valid = torch.arange(f, device=joints.device)[None, None] < lengths[:, None, None]
    ank = torch.stack([joints[:, :, FOOT_JOINTS[s][0]] for s in ('left', 'right')], dim=1)
    toe = torch.stack([joints[:, :, FOOT_JOINTS[s][1]] for s in ('left', 'right')], dim=1)
    ank = torch.where(valid[..., None], ank, torch.zeros_like(ank))
    unit = torch.zeros_like(ank); unit[..., 0] = 1
    toe = torch.where(valid[..., None], toe, ank + unit)
    pts = support_point_positions(ank.reshape(b*2,f,3), toe.reshape(b*2,f,3), geom).reshape(b,2,f,3,3)
    idx = torch.where(states >= 5, 2, 1)
    h = pts.gather(3, idx[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)[...,1]
    air = states == 0
    flat = (states == 1) | (states == 2)
    def scale(k):
        return torch.as_tensor(calibration[k], device=joints.device, dtype=joints.dtype).detach()
    hm = torch.where(air, scale('air_height_mean'), torch.zeros_like(h))
    hs = torch.where(air, scale('air_height_sd'), scale('contact_height_sd'))
    h2 = ((h - hm) / hs).square()
    _, _, _, pitch = foot_frame(ank.reshape(b*2,f,3), toe.reshape(b*2,f,3))
    pitch = pitch.reshape(b,2,f)
    flat_angle = flat_ankle_to_toe_angle(geom).reshape(b,2)
    if not torch.isfinite(flat_angle).all():
        raise ValueError('Undefined Eq.46 flat-pitch target in sampled geometry')
    pm = torch.where(flat, flat_angle[...,None], scale('other_pitch_mean'))
    ps = torch.where(flat, scale('flat_pitch_sd'), scale('other_pitch_sd'))
    p2 = ((pitch - pm) / ps).square()
    def reduce(v, mask):
        return (v * (valid & mask).to(v.dtype)).sum((1,2))
    return {'contact_height': reduce(h2, ~air), 'air_height': reduce(h2, air),
            'flat_pitch': reduce(p2, flat), 'other_pitch': reduce(p2, ~flat)}


def load_base(repo):
    f = repo / 'experiments/manuscript_sampled_likelihood/physmard_eq51_component_diagnostics.py'
    spec = importlib.util.spec_from_file_location('eq51_diagnostics_base', f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def install(base, estimators, include_height):
    import numpy as np
    import torch
    arms = ['velocity_gated'] + (['height_gated'] if include_height else []) + ['constraint_only']
    base.COMP = tuple(arms)
    base.OBJECTIVES = ('native', 'full_eq51', *arms)
    base.ESTIMATORS = tuple(estimators)
    base.PRIMARY = PRIMARY
    old_reversible = base.reversible

    def gradients(T, model, params, ae, p3, mean, std, dat, est, seed, K):
        mask_retry = 0
        while True:
            # A short sequence can receive an empty valid-token mask when the
            # random subset lands entirely in padding. Retry only that draw,
            # deterministically, without changing the selected source or count.
            T.C.seed_all(seed + mask_retry, dat['motion'].device)
            try:
                native = T.C.batch_native(model, dat['lat'], dat['captions'], dat['tok'], dat['geom'], dat['states'])
                break
            except ValueError as exc:
                if 'No valid masked tokens selected' not in str(exc) or mask_retry >= 32:
                    raise
                mask_retry += 1
        ng = base.flat_grad(native['loss'], params, retain=False)
        aux, pred, meta = T.calc_aux(model, ae, native, dat['captions'], dat['tok'], dat['frames'], dat['motion'],
                                    dat['geom'], dat['states'], mean, std, p3.calibration, est, 1, K, seed+7919)
        raw, vs, joints = T.residual_components(pred, dat['geom'], dat['states'], dat['frames'], mean, std, p3.calibration)
        hs = gated_geometry_terms(joints, dat['geom'], dat['states'], dat['frames'], p3.calibration)
        # Only essential correctness check: partitions must reproduce production residual.
        for lhs, rhs, name in [(hs['contact_height']+hs['air_height'], raw['height'], 'height'),
                               (hs['flat_pitch']+hs['other_pitch'], raw['pitch'], 'pitch'),
                               (sum(vs.values()), raw['velocity'], 'velocity')]:
            if not torch.allclose(lhs.detach(), rhs.detach(), rtol=5e-4, atol=2e-5):
                raise RuntimeError(f'Eq.51 {name} partition mismatch')
        weight = torch.ones(len(dat['ids']), device=pred.device, dtype=torch.float64)
        if est == 'B':
            sig = torch.as_tensor(model.DiffMLPs.train_diffusion.posterior_variance, device=pred.device, dtype=torch.float64)
            weight = 1 / (2 * sig[meta['physics_t'].clamp_min(1)])
        parts = {k: (v.double()*weight).mean().float()*model.c_pidm for k,v in {**hs,**vs}.items()}
        terms = {k: sum(parts[p] for p in ARM_PARTS[k]) for k in base.OBJECTIVES if k != 'native'}
        if not torch.allclose(terms['full_eq51'].detach(), aux.detach(), rtol=5e-4, atol=2e-6):
            raise RuntimeError(f'Full Eq.51 loss mismatch: {base.scalar(terms["full_eq51"])} vs {base.scalar(aux)}')
        meta['native_mask_retry'] = mask_retry
        gg = {'native': ng}
        for k, term in terms.items():
            gg[k] = base.flat_grad(term, params)
        return gg, pred, terms, meta, base.scalar(native['loss'])

    def matrix(T, model, params, ae, p3, mean, std, dat, est, seed, draw, model_id, variant, args, sinks):
        gg,pred,terms,meta,native_loss = gradients(T,model,params,ae,p3,mean,std,dat,est,seed,args.K)
        metrics,counts=base.metrics_one(T,pred,dat['geom'],dat['states'],int(dat['frames'][0]),mean,std)
        norms={k:base.norm(g) for k,g in gg.items()}; nn=norms['native']
        common=dict(checkpoint=model_id,variant=variant,estimator=est,source=dat['ids'][0],draw=draw,seed=seed,
                    native_mask_retry=meta.get('native_mask_retry',0),
                    timestep=base.scalar(meta['physics_t'].float().mean()) if meta['physics_t'] is not None else '',
                    stick_count=counts['stick'],air_count=counts['air'],slide_count=counts['slide'],free_count=counts['free'])
        for k,g in gg.items():
            for l,h in gg.items():
                sinks['cosines'].add(dict(**common,objective=k,other=l,gradient_norm=norms[k],other_norm=norms[l],
                    cosine=base.cosine(g,h),dot=base.dot(g,h),objective_value=native_loss if k=='native' else base.scalar(terms[k])))
        for met,m in metrics.items():
            if met in ('energy_identity_error','near_floor_fraction','airborne_fraction','penetration_fraction') or not m.requires_grad:
                continue
            mg=base.flat_grad(m,params); mv=base.scalar(m); mn=base.norm(mg)
            for k,g in gg.items():
                gn=norms[k]; deriv=-base.dot(mg,g); cs=base.cosine(mg,g)
                scale=(min(10.,args.budget*nn/gn) if gn>base.EPS else 0.) if k!='native' else 1.
                sinks['directions'].add(dict(**common,objective=k,metric=met,metric_value=mv,metric_grad_norm=mn,
                    objective_grad_norm=gn,gradient_cosine=cs,raw_directional=deriv,unit_directional=base.safe_ratio(deriv,gn),
                    budget_scale=scale,budget_directional=deriv*scale,native_directional=-base.dot(mg,gg['native']),
                    budget_relative_directional=base.safe_ratio(deriv*scale,abs(mv))))
            del mg

    def reversible(T, model, ema, opt, names, params, ae, p3, mean, std, cal, val, est, model_id, block, seed, args, sink):
        # Base runner restores model, EMA and AdamW before every candidate. Also
        # restore the process RNG at the end, including Python and NumPy.
        device=cal['motion'].device
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state(device))
        try:
            return old_reversible(T,model,ema,opt,names,params,ae,p3,mean,std,cal,val,est,model_id,block,seed,args,sink)
        finally:
            random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state(rng[3],device)

    base.compute_gradients=gradients
    base.matrix_case=matrix
    base.reversible=reversible
    # The historical report refers to unrelated component arms; generate ours after main.
    base.report=lambda *a,**kw: None


def rows(path):
    if path.exists():
        with path.open(newline='') as f:
            yield from csv.DictReader(f)


def write_csv(path, data):
    if not data:
        return
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)


def number(x):
    try: return float(x)
    except (ValueError,TypeError): return math.nan


def paired_summary(paths, out, boot=4000, seed=20261218):
    """Pair within worker/context first, then cluster on actual source ID across workers.
    Native-only finite comparisons use native_loss etc. Never sum component AdamW steps.
    """
    import numpy as np
    pairs=[('velocity_gated','full_eq51'),('constraint_only','velocity_gated'),
           ('constraint_only','full_eq51'),('height_gated','velocity_gated'),('constraint_only','height_gated')]
    grouped=defaultdict(lambda:defaultdict(list)); rng=np.random.default_rng(seed)
    details=[]
    for path in paths:
        for filename in ('directions.csv','reversible.csv'):
            matrix=filename=='directions.csv'
            keys=('checkpoint','variant','estimator','source','draw','seed','metric') if matrix else (
                'checkpoint','variant','estimator','calibration_block','source','eval_seed','evaluation','metric')
            index=defaultdict(dict)
            for r in rows(path/filename):
                index[tuple(r[k] for k in keys)][r['objective']]=r
            for k, armrows in index.items():
                ctx=dict(zip(keys,k))
                comparisons=pairs if matrix else pairs+[(a,'native') for a in ARM_PARTS]
                for a,b in comparisons:
                    if a not in armrows or b not in armrows: continue
                    col='budget_directional' if matrix else 'after'
                    v=number(armrows[a][col])-number(armrows[b][col])
                    if not math.isfinite(v): continue
                    mode='matrix_aux_only' if matrix else ctx['evaluation']
                    key=(ctx['checkpoint'],ctx['variant'],ctx['estimator'],mode,a+' minus '+b,ctx['metric'])
                    grouped[key][ctx['source']].append(v)
                    details.append(dict(worker=str(path),checkpoint=key[0],variant=key[1],estimator=key[2],mode=key[3],
                                        contrast=key[4],metric=key[5],source=ctx['source'],value=v,
                                        context=ctx.get('seed',ctx.get('eval_seed',''))))
    result=[]
    for k, bysource in sorted(grouped.items()):
        x=np.asarray([np.mean(v) for v in bysource.values()]); n=len(x)
        sims=x[rng.integers(0,n,(boot,n))].mean(1)
        result.append(dict(zip(('checkpoint','variant','estimator','mode','contrast','metric'),k),n_sources=n,
                           mean=float(x.mean()),ci_low=float(np.quantile(sims,.025)),ci_high=float(np.quantile(sims,.975)),
                           positive_fraction=float((x>0).mean())))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'paired_contrasts.csv',details);write_csv(out/'paired_contrasts_summary.csv',result)
    lines=['# Gated Gaussian likelihood: paired frozen-checkpoint diagnostics','',
           'No persistent training. Matrix rows are first-order auxiliary-only effects at the same 10% gradient budget;',
           'finite rows are matched one-step AdamW output differences. A positive delta is not universally beneficial.',
           'B estimator = one-step inverse posterior variance; C estimator = sampled K-step, uniform weighting.',
           'The estimator contrast also changes weighting, so comparisons are within estimator.',
           'Source IDs are clustered across draws and workers. Few-source cells are descriptive.',
           'All arms retain fixed residual dimensionality, frozen P3, current support landmarks and calibrated active scales.',
           'Constraint-only uses flat pitch only (no physically unjustified population-mean nonflat pitch).',
           'This tests permission for sliding/free movement; it does not enforce positive sliding speed or airborne clearance.',
           'No inference-model or full posterior changes, no gradient projection, no normalized sticking term.','',
           '| Checkpoint | Variant | Estimator | Evaluation | Contrast | Metric | n | Mean [95% source-bootstrap CI] |',
           '|---|---|---|---|---|---|---:|---:|']
    for r in result:
        if r['metric'] not in PRIMARY: continue
        if r['mode'] not in ('matrix_aux_only','native_mar','native_reconstruction'): continue
        lines.append(f"| {r['checkpoint']} | {r['variant']} | {r['estimator']} | {r['mode']} | {r['contrast']} | {r['metric']} | {r['n_sources']} | {r['mean']:+.6g} [{r['ci_low']:+.6g}, {r['ci_high']:+.6g}] |")
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return len(result)


def main():
    # Wrapper options only. All model/dataset/optimizer settings are inherited from
    # the already executed base script. Forward its arguments without translation.
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--repo',type=Path,default=Path.cwd())
    p.add_argument('--output',type=Path)
    p.add_argument('--estimator',choices=['B','C','both'],default='both')
    p.add_argument('--split-height-pitch',action='store_true')
    p.add_argument('--merge',nargs='+',type=Path)
    a,rest=p.parse_known_args()
    if a.merge:
        if not a.output: p.error('--merge requires --output')
        paths=[x.resolve() for x in a.merge]
        for path in paths:
            m=json.loads((path/'manifest.json').read_text())
            if m.get('status')!='complete': raise RuntimeError(f'Incomplete worker {path}')
        n=paired_summary(paths,a.output.resolve())
        (a.output/'merged_manifest.json').write_text(json.dumps({'workers':[str(x) for x in paths],'contrasts':n},indent=2)+'\n')
        print(f'Merged {len(paths)} workers into {a.output}',flush=True);return
    repo=a.repo.resolve()
    out=(a.output or repo/'experiments/manuscript_sampled_likelihood/results/gated_likelihood_diagnostics').resolve()
    if '--help' not in rest and (out/'manifest.json').exists():
        raise RuntimeError(f'Use a new output directory, not {out}')
    b=load_base(repo)
    install(b,('B','C') if a.estimator=='both' else (a.estimator,),a.split_height_pitch)
    sys.argv=[sys.argv[0], '--repo',str(repo),'--output',str(out),*rest]
    if '--models' not in rest: sys.argv+=['--models','P0']
    b.main()
    mpath=out/'manifest.json';m=json.loads(mpath.read_text())
    m.update(status='summarizing',observation_arms={k:ARM_PARTS[k] for k in b.OBJECTIVES if k!='native'},
             estimators=list(b.ESTIMATORS),wrapper='gated_gaussian_v1',
             constraint_only_pitch='flat only; no positive clearance or sliding-speed constraint')
    mpath.write_text(json.dumps(m,indent=2)+'\n')
    paired_summary([out],out)
    m['status']='complete';mpath.write_text(json.dumps(m,indent=2)+'\n')
    print(f'Gated likelihood report: {out/"REPORT.md"}',flush=True)

if __name__=='__main__': main()
