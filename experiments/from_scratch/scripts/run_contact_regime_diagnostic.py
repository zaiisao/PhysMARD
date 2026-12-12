#!/usr/bin/env python3
"""Continuous regional clearance, kinematics, and B6 posterior audit on saved 256 panel.

Uses saved native generations; never applies reference-time masks to generated motions.
The canonical plane is fixed at the HumanML3D world y=0 convention. Each sequence is
reported with B6 elevated-level evidence so stair/multilevel cases can be separated.
"""
import importlib.util
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
sys.path.insert(0, str(ROOT))
sys.path.extend([
    '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f',
    '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance',
])

from original_raw_B6_source.inference import load_model as load_b6_model
from models.AE import AE_models
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import infer_coherent_paths_and_points

PANEL = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
REF = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
AE_CKPT = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
MEAN = Path('/disk4/jaehoon/HumanML3D/Mean.npy')
STD = Path('/disk4/jaehoon/HumanML3D/Std.npy')
OUT = ROOT / 'experiments/from_scratch/diagnostics/contact_regime'
FPS = 20.0
REGIONS = ('HEEL', 'PAD', 'TOE_TIP')
THRESHOLDS_M = (0.005, 0.010, 0.020, 0.040, 0.060)


def entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return -(p * np.log(p)).sum(-1)


def weighted_quantiles(x, w, q=(.1,.5,.9)):
    x=np.asarray(x).ravel(); w=np.asarray(w).ravel(); ok=np.isfinite(x)&np.isfinite(w)&(w>0)
    if not ok.any(): return []
    x=x[ok]; w=w[ok]; ix=np.argsort(x); x=x[ix]; w=w[ix]
    c=np.cumsum(w)-.5*w; c/=w.sum()
    return np.interp(q,c,x).tolist()


def runs(mask):
    x = np.asarray(mask, bool)
    d = np.diff(np.r_[False, x, False].astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def series_stats(points):
    """points [T,3,3] in world metres, regions x/y/z."""
    h = points[..., 1]
    v = np.zeros_like(points)
    v[1:] = (points[1:] - points[:-1]) * FPS
    hv = np.linalg.norm(v[..., [0, 2]], axis=-1)
    near_any = np.min(np.abs(h), axis=-1) <= 0.02
    ep = [b-a for a, b in runs(near_any)]
    out = {
        'clearance_mm': np.quantile(h * 1000, [0, .01, .05, .25, .5, .75, .95, .99, 1]).tolist(),
        'vertical_speed_mps': np.quantile(v[..., 1], [0, .05, .25, .5, .75, .95, 1]).tolist(),
        'horizontal_speed_mps': np.quantile(hv, [0, .05, .25, .5, .75, .95, 1]).tolist(),
        'per_region': {},
        'threshold_sensitivity': {},
        'near_ground_episode_duration_s_at_20mm': (np.asarray(ep, float) / FPS).tolist(),
        'near_ground_transition_rate_per_s_at_20mm': float(np.sum(near_any[1:] != near_any[:-1]) / max((len(near_any)-1)/FPS, 1/FPS)),
    }
    for r, name in enumerate(REGIONS):
        out['per_region'][name] = {
            'clearance_mm': np.quantile(h[:, r] * 1000, [0, .01, .05, .25, .5, .75, .95, .99, 1]).tolist(),
            'vertical_speed_mps': np.quantile(v[:, r, 1], [0, .05, .25, .5, .75, .95, 1]).tolist(),
            'horizontal_speed_mps': np.quantile(hv[:, r], [0, .05, .25, .5, .75, .95, 1]).tolist(),
            'penetration_gt_1mm_fraction': float(np.mean(h[:, r] < -0.001)),
            'penetration_gt_5mm_fraction': float(np.mean(h[:, r] < -0.005)),
        }
    min_abs = np.min(np.abs(h), axis=-1)
    min_signed = h[np.arange(len(h)), np.argmin(np.abs(h), axis=-1)]
    near_v = hv[np.arange(len(h)), np.argmin(np.abs(h), axis=-1)]
    for th in THRESHOLDS_M:
        active = min_abs <= th
        ep_frames=np.asarray([b-a for a,b in runs(active)],dtype=float)
        out['threshold_sensitivity'][str(int(th*1000))+'mm'] = {
            'coverage': float(active.mean()),
            'signed_clearance_quantiles_mm': np.quantile(min_signed[active]*1000, [0,.1,.5,.9,1]).tolist() if active.any() else [],
            'horizontal_speed_quantiles_mps': np.quantile(near_v[active], [0,.1,.5,.9,1]).tolist() if active.any() else [],
            'penetration_gt_5mm_fraction': float(np.mean(min_signed[active] < -0.005)) if active.any() else None,
            'episode_count':int(len(ep_frames)),
            'mean_episode_duration_s':float(ep_frames.mean()/FPS) if len(ep_frames) else 0.0,
            'median_episode_duration_s':float(np.median(ep_frames)/FPS) if len(ep_frames) else 0.0,
            'p90_episode_duration_s':float(np.percentile(ep_frames,90)/FPS) if len(ep_frames) else 0.0,
        }
    return out


def summarize_b6(res):
    p = np.asarray(res['state'], dtype=np.float64)  # [side,T,state], averaged over geometry and support-level posterior
    g, s, sl, air = p[..., 1:].sum(-1), p[..., [1,3,5]].sum(-1), p[..., [2,4,6]].sum(-1), p[..., 0]
    gb = np.stack([g, 1-g], -1)
    cs = np.stack([s / np.maximum(g, 1e-12), sl / np.maximum(g, 1e-12)], -1)
    pred = p.argmax(-1)
    q = res['state_level'][..., 1:, :].sum(-1).sum(-1) if 'state_level' in res else g
    levels = np.asarray(res['levels'])
    noncanonical_mass = 0.0
    if 'state_level' in res:
        slv = np.abs(levels) >= 0.05
        if slv.any(): noncanonical_mass = float(res['state_level'][..., 1:, slv].sum() / max(res['state_level'][..., 1:, :].sum(), 1e-12))
    transitions = np.sum(pred[:, 1:] != pred[:, :-1], axis=-1)
    durations_s = max((p.shape[1]-1)/FPS, 1/FPS)
    return {
        'grounded_probability_mean': float(g.mean()), 'sticking_probability_mean': float(s.mean()),
        'sliding_probability_mean': float(sl.mean()), 'airborne_probability_mean': float(air.mean()),
        'grounded_airborne_entropy_nats_mean': float(entropy(np.stack([g,1-g],-1)).mean()),
        'conditional_stick_slide_entropy_nats_given_contact': float((entropy(cs)*g).sum()/max(g.sum(),1e-12)),
        'map_state_transition_count_per_foot': transitions.astype(int).tolist(),
        'map_state_transition_rate_per_s_per_foot': (transitions/durations_s).astype(float).tolist(),
        'noncanonical_support_level_contact_mass_fraction': noncanonical_mass,
    }


def contact_weighted_geometry(points, state_prob):
    """Continuous clearance/velocity distribution weighted by B6 grounded-state posterior.

    B6 states 1-4 use PAD and 5-6 use TOE_TIP, matching the coherent evaluator.
    This remains a teacher-weighted proxy, and is reported alongside B6-free proximity.
    """
    pts=np.asarray(points); p=np.asarray(state_prob)
    d=np.zeros_like(pts); d[1:]=(pts[1:]-pts[:-1])*FPS
    pad=p[...,1:5].sum(-1); tip=p[...,5:7].sum(-1); g=pad+tip
    y=np.divide(pad*pts[...,1,1]+tip*pts[...,2,1],g,out=np.zeros_like(g),where=g>1e-8)
    vpad=np.linalg.norm(d[...,1,:][...,[0,2]],axis=-1); vtip=np.linalg.norm(d[...,2,:][...,[0,2]],axis=-1)
    vh=np.divide(pad*vpad+tip*vtip,g,out=np.zeros_like(g),where=g>1e-8)
    return {'grounded_weighted_clearance_mm_mean':float((y*g).sum()/max(g.sum(),1e-12)*1000),
            'grounded_weighted_abs_clearance_mm_mean':float((np.abs(y)*g).sum()/max(g.sum(),1e-12)*1000),
            'grounded_weighted_clearance_quantiles_mm':weighted_quantiles(y*1000,g),
            'grounded_weighted_horizontal_speed_quantiles_mps':weighted_quantiles(vh,g),
            'grounded_weighted_below_5mm_fraction':float((g*(y < -0.005)).sum()/max(g.sum(),1e-12)),
            'grounded_weighted_above_20mm_fraction':float((g*(y > 0.020)).sum()/max(g.sum(),1e-12)),
            'grounded_weighted_mass':float(g.sum())}


def cluster_bootstrap_delta(rows_a, rows_b, key_fn, category=None, n_boot=4000, seed=20261212):
    pairs=[]
    for a,b in zip(rows_a,rows_b):
        if category is not None and a['category']!=category: continue
        va=key_fn(a); vb=key_fn(b)
        if va is None or vb is None or not np.isfinite(va) or not np.isfinite(vb): continue
        cluster=a['motion_id'].split('_')[-1].lstrip('M')
        pairs.append((cluster,float(va)-float(vb)))
    if not pairs: return {'n':0}
    clusters=sorted(set(x[0] for x in pairs)); vals={c:[d for k,d in pairs if k==c] for c in clusters}
    rng=np.random.default_rng(seed); boot=np.empty(n_boot)
    for j in range(n_boot):
        chosen=rng.choice(clusters,len(clusters),replace=True)
        boot[j]=np.mean([d for c in chosen for d in vals[c]])
    return {'n_motions':len(pairs),'n_source_clusters':len(clusters),'mean_delta':float(np.mean([x[1] for x in pairs])),'ci95':np.percentile(boot,[2.5,97.5]).tolist()}


def near_ground_speed_motion_mean(row):
    vals=[row[foot]['threshold_sensitivity']['20mm']['horizontal_speed_quantiles_mps'][2]
          for foot in ('left','right') if len(row[foot]['threshold_sensitivity']['20mm']['horizontal_speed_quantiles_mps'])>=3]
    return float(np.mean(vals)) if vals else None


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    items = json.loads(PANEL.read_text())['items']
    train_mean, train_std = np.load(MEAN), np.load(STD)
    eval_mean = np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
    refz = np.load(REF, allow_pickle=False)
    refs = refz['normalized_motions']
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_CKPT, map_location='cpu', weights_only=False)['ae']); ae.eval()
    spec = importlib.util.spec_from_file_location('ui_contact_regime', '/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_b6_model('cpu', checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval(); b6.requires_grad_(False)
    cfg = ui.Config(name='contact_regime_audit', arm='unrestricted')
    gen7 = ROOT/'experiments/from_scratch/diagnostics/phase7_pilot/generations'
    gen9 = ROOT/'experiments/from_scratch/diagnostics/phase9_pilot/generations'
    sources = {'recorded': None, 'AE_reconstructed': None}
    for arm in ('A','B','C'):
        for weight, suffix in [('raw','mardm'),('ema','ema_mardm')]:
            p = gen7/f'{arm}_101000_{suffix}_256.npz'
            if p.exists(): sources[f'{arm}_101k_{weight}'] = p
    for arm in ('P','Q'):
        for weight, suffix in [('raw','mardm'),('ema','ema_mardm')]:
            p = gen9/f'{arm}_103000_{suffix}_256.npz'
            if p.exists(): sources[f'{arm}_103k_{weight}'] = p
    # Outputs store per-motion aggregate quantiles/probabilities and continuous 2-D histograms.
    result = {'panel_n':len(items), 'coordinate_convention':'HumanML3D world coordinates, 20Hz, fixed canonical support plane y=0; no per-frame floor refit', 'sources':{}, 'excluded_or_flagged':{}, 'limitations':['B6 posterior is a contact proxy, not load/force ground truth.', 'Generated motions are analyzed with their own B6 posterior; no reference-time mask is transferred to them.', 'The geometric clearance proxy uses posterior-mean foot geometry for all three regions; region geometry uncertainty is not integrated in the clearance histograms.', 'Near-plane foot points below y=0 are a signed-clearance proxy; they are not by themselves proof of load-bearing contact or mesh collision.']}
    for name, path in sources.items():
        motions = []
        if name == 'recorded':
            motions = [refs[i,:int(row['frames'])].astype(np.float32)*eval_std+eval_mean for i,row in enumerate(items)]
        elif name == 'AE_reconstructed':
            for i,row in enumerate(items):
                L=int(row['frames']); x=refs[i,:L].astype(np.float32)*eval_std+eval_mean
                xn=(x-train_mean)/train_std; pad=(-L)%4
                if pad: xn=np.pad(xn,((0,pad),(0,0)),mode='edge')
                with torch.no_grad(): dec=ae.decode(ae.encode(torch.from_numpy(xn[None]).float())).squeeze(0).numpy()[:L]
                motions.append(dec*train_std+train_mean)
        else:
            z=np.load(path,allow_pickle=False)
            arr=z['normalized_motions']
            motions=[arr[i,:int(row['frames'])].astype(np.float32)*eval_std+eval_mean for i,row in enumerate(items)]
        per=[]; all_points=[]; state_aggs=[]; contact_y=[]; contact_v=[]; contact_w=[]
        for i,(row,motion) in enumerate(zip(items,motions)):
            L=int(row['frames']); joints=recover_from_ric(motion)
            pot=ui.foot_potentials(b6,joints,samples=8,seed=734101+int(row['panel_index']))
            post=ui.infer(pot,cfg)
            pts=pot['mean_points'].transpose(1,0,2,3).astype(np.float32)  # [T,side,region,xyz]
            stats=series_stats(pts[:,0])
            # combine left and right regional observations without pooling time labels
            right=series_stats(pts[:,1])
            state=summarize_b6(post)
            cw=[contact_weighted_geometry(pts[:,side],post['state'][side]) for side in range(2)]
            per.append({'panel_index':int(row['panel_index']),'motion_id':row['motion_id'],'category':row.get('category','other'),'length':L,'left':stats,'right':right,'b6':state,'b6_weighted_contact_geometry':cw})
            all_points.extend([pts[:,0],pts[:,1]])
            pr=np.asarray(post['state']); delta=np.zeros_like(pts); delta[1:]=(pts[1:]-pts[:-1])*FPS
            for side in range(2):
                pad=pr[side,:,1:5].sum(-1); tip=pr[side,:,5:7].sum(-1); g=pad+tip
                yy=np.divide(pad*pts[:,side,1,1]+tip*pts[:,side,2,1],g,out=np.zeros_like(g),where=g>1e-8)
                vp=np.linalg.norm(delta[:,side,1,:][:,[0,2]],axis=-1); vt=np.linalg.norm(delta[:,side,2,:][:,[0,2]],axis=-1)
                vv=np.divide(pad*vp+tip*vt,g,out=np.zeros_like(g),where=g>1e-8)
                contact_y.extend(yy.tolist()); contact_v.extend(vv.tolist()); contact_w.extend(g.tolist())
            state_aggs.append(state)
            if i % 32 == 31: print(f'{name}: {i+1}/{len(motions)} motions',flush=True)
        categories=['overall']+sorted(set(r.get('category','other') for r in items))
        cat_summary={}
        for cat in categories:
            ix=list(range(len(items))) if cat=='overall' else [j for j,r in enumerate(items) if r.get('category','other')==cat]
            if not ix: continue
            b6keys=['grounded_probability_mean','sticking_probability_mean','sliding_probability_mean','airborne_probability_mean','grounded_airborne_entropy_nats_mean','conditional_stick_slide_entropy_nats_given_contact','noncanonical_support_level_contact_mass_fraction']
            cat_summary[cat]={'n_motions':len(ix),'mean_b6':{k:float(np.mean([state_aggs[j][k] for j in ix])) for k in b6keys}}
            cat_summary[cat]['b6_weighted_contact_geometry']={
                k:float(np.mean([per[j]['b6_weighted_contact_geometry'][side][k] for j in ix for side in (0,1)]))
                for k in ['grounded_weighted_clearance_mm_mean','grounded_weighted_abs_clearance_mm_mean','grounded_weighted_below_5mm_fraction','grounded_weighted_above_20mm_fraction']}
            cat_summary[cat]['regional_clearance_speed']={}
            for region in REGIONS:
                cat_summary[cat]['regional_clearance_speed'][region]={}
                for foot in ('left','right'):
                    cat_summary[cat]['regional_clearance_speed'][region][foot]={
                        'mean_motion_median_clearance_mm':float(np.mean([per[j][foot]['per_region'][region]['clearance_mm'][4] for j in ix])),
                        'mean_motion_median_horizontal_speed_mps':float(np.mean([per[j][foot]['per_region'][region]['horizontal_speed_mps'][3] for j in ix])),
                        'penetration_gt_1mm_fraction_mean':float(np.mean([per[j][foot]['per_region'][region]['penetration_gt_1mm_fraction'] for j in ix])),
                        'penetration_gt_5mm_fraction_mean':float(np.mean([per[j][foot]['per_region'][region]['penetration_gt_5mm_fraction'] for j in ix])),
                    }
            cat_summary[cat]['proximity_threshold_sensitivity']={}
            for threshold in (5,10,20,40,60):
                entries=[per[j][foot]['threshold_sensitivity'][f'{threshold}mm'] for j in ix for foot in ('left','right')]
                cat_summary[cat]['proximity_threshold_sensitivity'][f'{threshold}mm']={
                    'mean_foot_motion_coverage':float(np.mean([e['coverage'] for e in entries])),
                    'mean_near_episode_duration_s':float(np.mean([e['mean_episode_duration_s'] for e in entries if e['episode_count']])) if any(e['episode_count'] for e in entries) else 0.0,
                    'mean_near_ground_horizontal_speed_mps':float(np.mean([e['horizontal_speed_quantiles_mps'][2] for e in entries if e['horizontal_speed_quantiles_mps']])),
                    'near_proximity_penetration_gt_5mm_fraction_mean':float(np.mean([e['penetration_gt_5mm_fraction'] for e in entries if e['penetration_gt_5mm_fraction'] is not None])),
                }
        # Summarize paired foot/region frame distributions by concatenating already fixed regions.
        combined={}
        for region_i,region in enumerate(REGIONS):
            hs=[]; vs=[]; vz=[]; labels=[]
            for j,pts in enumerate(all_points):
                d=np.zeros_like(pts); d[1:]=(pts[1:]-pts[:-1])*FPS
                hs.append(pts[:,region_i,1]*1000); vs.append(np.linalg.norm(d[:,region_i][:,[0,2]],axis=-1)); vz.append(d[:,region_i,1])
            h=np.concatenate(hs); v=np.concatenate(vs); vv=np.concatenate(vz)
            hist,he,ve=np.histogram2d(h,v,bins=(np.linspace(-100,150,51),np.linspace(0,3,61)))
            combined[region]={'clearance_quantiles_mm':np.quantile(h,[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist(),'vertical_speed_quantiles_mps':np.quantile(vv,[0,.05,.25,.5,.75,.95,1]).tolist(),'horizontal_speed_quantiles_mps':np.quantile(v,[0,.05,.25,.5,.75,.95,1]).tolist(),'penetration_gt_1mm_fraction':float((h < -1).mean()),'penetration_gt_5mm_fraction':float((h < -5).mean()),'clearance_x_horizontal_speed_histogram':{'counts':hist.astype(int).tolist(),'clearance_edges_mm':he.tolist(),'speed_edges_mps':ve.tolist()}}
        ch,che,cve=np.histogram2d(np.asarray(contact_y)*1000,np.asarray(contact_v),bins=(np.linspace(-100,150,51),np.linspace(0,3,61)),weights=np.asarray(contact_w))
        combined_contact={'weighted_clearance_quantiles_mm':weighted_quantiles(np.asarray(contact_y)*1000,contact_w),
                          'weighted_horizontal_speed_quantiles_mps':weighted_quantiles(contact_v,contact_w),
                          'weighted_below_5mm_fraction':float(np.average(np.asarray(contact_y)<-.005,weights=np.asarray(contact_w))),
                          'weighted_above_20mm_fraction':float(np.average(np.asarray(contact_y)>.020,weights=np.asarray(contact_w))),
                          'clearance_x_horizontal_speed_weighted_histogram':{'counts':ch.tolist(),'clearance_edges_mm':che.tolist(),'speed_edges_mps':cve.tolist()}}
        result['sources'][name]={'per_motion':per,'by_category':cat_summary,'continuous_region_distributions':combined,'b6_weighted_contact_distribution':combined_contact,'near_ground_thresholds_m':list(THRESHOLDS_M)}
        print(f'completed {name} ({time.time()-t0:.1f}s)',flush=True)
    refrows=result['sources']['recorded']['per_motion']
    flagged=[{'motion_id':r['motion_id'],'panel_index':r['panel_index'],'category':r['category'],'noncanonical_contact_mass_fraction':r['b6']['noncanonical_support_level_contact_mass_fraction']} for r in refrows if r['b6']['noncanonical_support_level_contact_mass_fraction']>.05]
    result['excluded_or_flagged']={'single_plane_screen':'Reference B6 posterior places >5% contact mass on support levels at |h|>=50mm; these are flagged for the controlled single-plane subset and reported individually. This is a conservative screening proxy, not verified stair annotation.','n_flagged':len(flagged),'flagged_reference_motions':flagged}
    flagged_idx={r['panel_index'] for r in flagged}
    eligible_idx={r['panel_index'] for r in refrows if r['panel_index'] not in flagged_idx}
    fixed_plane={
        'selection_rule':'exclude reference motions with >5% B6 contact posterior mass on support levels at |h|>=50mm; this is a screening proxy, not external terrain verification',
        'n_included':len(eligible_idx),'n_flagged':len(flagged),'sources':{}
    }
    single_plane_rows={name:[r for r in obj['per_motion'] if r['panel_index'] in eligible_idx] for name,obj in result['sources'].items()}
    metric_fns={
        'grounded_probability':lambda r:r['b6']['grounded_probability_mean'],
        'sticking_probability':lambda r:r['b6']['sticking_probability_mean'],
        'sliding_probability':lambda r:r['b6']['sliding_probability_mean'],
        'airborne_probability':lambda r:r['b6']['airborne_probability_mean'],
        'grounded_airborne_entropy_nats':lambda r:r['b6']['grounded_airborne_entropy_nats_mean'],
        'conditional_stick_slide_entropy_given_contact_nats':lambda r:r['b6']['conditional_stick_slide_entropy_nats_given_contact'],
        'near20_coverage':lambda r:np.mean([r[f]['threshold_sensitivity']['20mm']['coverage'] for f in ('left','right')]),
        'near20_horizontal_speed_mps':near_ground_speed_motion_mean,
        'near20_episode_duration_s':lambda r:np.mean([r[f]['threshold_sensitivity']['20mm']['mean_episode_duration_s'] for f in ('left','right')]),
        'B6_weighted_signed_clearance_mm':lambda r:np.mean([x['grounded_weighted_clearance_mm_mean'] for x in r['b6_weighted_contact_geometry']]),
        'B6_weighted_abs_clearance_mm':lambda r:np.mean([x['grounded_weighted_abs_clearance_mm_mean'] for x in r['b6_weighted_contact_geometry']]),
        'B6_weighted_below_5mm_fraction':lambda r:np.mean([x['grounded_weighted_below_5mm_fraction'] for x in r['b6_weighted_contact_geometry']]),
        'PAD_frame_median_clearance_mm':lambda r:np.mean([r[f]['per_region']['PAD']['clearance_mm'][4] for f in ('left','right')]),
        'PAD_frames_below_5mm_fraction':lambda r:np.mean([r[f]['per_region']['PAD']['penetration_gt_5mm_fraction'] for f in ('left','right')]),
    }
    for name,rows in single_plane_rows.items():
        fixed_plane['sources'][name]={}
        for cat in ['overall','walking','stationary','running','jumping','dancing']:
            sub=rows if cat=='overall' else [r for r in rows if r['category']==cat]
            if not sub: continue
            fixed_plane['sources'][name][cat]={'n_motions':len(sub),'motion_mean_metrics':{k:float(np.nanmean([fn(r) for r in sub if fn(r) is not None])) for k,fn in metric_fns.items()}}
    fixed_plane['paired_bootstrap_Qema_minus_recorded']={}
    for cat in ['overall','walking','stationary','running','jumping','dancing']:
        ra=single_plane_rows['Q_103k_ema']; rb=single_plane_rows['recorded']
        kwargs={} if cat=='overall' else {'category':cat}
        fixed_plane['paired_bootstrap_Qema_minus_recorded'][cat]={
            key:cluster_bootstrap_delta(ra,rb,fn,seed=seed,**kwargs)
            for key,fn,seed in [('near20_coverage',metric_fns['near20_coverage'],601),('near20_horizontal_speed_mps',metric_fns['near20_horizontal_speed_mps'],602),('grounded_probability',metric_fns['grounded_probability'],603)]
        }
    result['fixed_plane_screen_summary']=fixed_plane
    comparisons={}
    for a,b in [('Q_103k_ema','recorded'),('Q_103k_ema','P_103k_ema'),('Q_103k_raw','P_103k_raw')]:
        if a not in result['sources'] or b not in result['sources']: continue
        ra=result['sources'][a]['per_motion']; rb=result['sources'][b]['per_motion']
        comparisons[f'{a}_minus_{b}']={}
        # Paired source-motion cluster intervals; generation/reference contrasts are descriptive.
        comparisons[f'{a}_minus_{b}']['20mm_near_ground_coverage']=cluster_bootstrap_delta(ra,rb,lambda r:np.mean([r[f]['threshold_sensitivity']['20mm']['coverage'] for f in ('left','right')]),seed=12)
        comparisons[f'{a}_minus_{b}']['20mm_near_ground_horizontal_speed_mps']=cluster_bootstrap_delta(ra,rb,near_ground_speed_motion_mean,seed=13)
        comparisons[f'{a}_minus_{b}']['B6_grounded_probability']=cluster_bootstrap_delta(ra,rb,lambda r:r['b6']['grounded_probability_mean'],seed=14)
        comparisons[f'{a}_minus_{b}']['B6_conditional_stick_slide_entropy']=cluster_bootstrap_delta(ra,rb,lambda r:r['b6']['conditional_stick_slide_entropy_nats_given_contact'],seed=15)
        for cat in ('walking','stationary','running','jumping','dancing'):
            comparisons[f'{a}_minus_{b}'][cat]={
                '20mm_near_ground_coverage':cluster_bootstrap_delta(ra,rb,lambda r:np.mean([r[f]['threshold_sensitivity']['20mm']['coverage'] for f in ('left','right')]),category=cat,seed=20),
                '20mm_near_ground_horizontal_speed_mps':cluster_bootstrap_delta(ra,rb,near_ground_speed_motion_mean,category=cat,seed=21),
                'B6_grounded_probability':cluster_bootstrap_delta(ra,rb,lambda r:r['b6']['grounded_probability_mean'],category=cat,seed=22),
            }
    result['paired_source_motion_cluster_bootstrap']=comparisons
    full_json=json.dumps(result,separators=(',',':'))
    with gzip.open(OUT/'contact_regime_results.json.gz','wt',encoding='utf-8') as f: f.write(full_json)
    compact={'panel_n':result['panel_n'],'coordinate_convention':result['coordinate_convention'],'excluded_or_flagged':result['excluded_or_flagged'],'fixed_plane_screen_summary':result['fixed_plane_screen_summary'],'paired_source_motion_cluster_bootstrap':result['paired_source_motion_cluster_bootstrap'],'limitations':result['limitations'],'sources':{name:{k:v for k,v in src.items() if k!='per_motion'} for name,src in result['sources'].items()}}
    (OUT/'contact_regime_summary.json').write_text(json.dumps(compact,indent=2)+'\n')
    # Synchronized continuous distribution plot for B/C/P/Q EMA and recorded/AE.
    tags=[n for n in ('recorded','AE_reconstructed','B_101k_ema','C_101k_ema','P_103k_ema','Q_103k_ema') if n in result['sources']]
    fig,axs=plt.subplots(len(tags),3,figsize=(12,2.0*len(tags)),sharex=True,sharey=True)
    for ri,tag in enumerate(tags):
        for ci,region in enumerate(REGIONS):
            obj=result['sources'][tag]['continuous_region_distributions'][region]['clearance_x_horizontal_speed_histogram']
            h=np.asarray(obj['counts']); he=np.asarray(obj['clearance_edges_mm']); ve=np.asarray(obj['speed_edges_mps'])
            axs[ri,ci].pcolormesh(he,ve,h.T,shading='auto',norm=matplotlib.colors.LogNorm(vmin=1,vmax=max(2,h.max())))
            axs[ri,ci].axvline(0,color='white',lw=.7,alpha=.8); axs[ri,ci].set_title(f'{tag} / {region}',fontsize=8)
            if ci==0: axs[ri,ci].set_ylabel('horizontal speed (m/s)')
    for ax in axs[-1]: ax.set_xlabel('signed clearance to fixed y=0 plane (mm)')
    fig.tight_layout(); fig.savefig(OUT/'clearance_horizontal_speed_joint.png',dpi=160); plt.close(fig)
    print(f'Wrote contact regime results and plot; runtime {time.time()-t0:.1f}s',flush=True)


if __name__=='__main__': main()
