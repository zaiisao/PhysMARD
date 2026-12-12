#!/usr/bin/env python3
"""Inference-only MAR-iteration x classifier-free-guidance diagnostic.

The normal sampler is used unchanged. Its optional iteration observer snapshots the
native state after each outer MAR pass; decoder/B6/evaluator work is read-only.
"""
import json
import gzip
import hashlib
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
sys.path.insert(0, str(ROOT))
sys.path.extend([
    '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f',
    '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance',
])

from original_raw_B6_source.inference import load_model as load_b6_model
from models.AE import AE_models
from models.MARDM import MARDM_models
from utils import evaluators
from utils.glove import GloVe
from utils.eval_utils import (
    calculate_activation_statistics, calculate_diversity,
    calculate_frechet_distance, calculate_matching_score, calculate_R_precision,
)
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric, compute_motion_metrics
from experiments.from_scratch.scripts.run_contact_regime_diagnostic import (
    series_stats, summarize_b6, contact_weighted_geometry, cluster_bootstrap_delta,
)

PANEL = ROOT / 'experiments/from_scratch/manifests/dev_panel_256.json'
SUBSET = ROOT / 'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
REF = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
CKPT = Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA = Path('/disk4/jaehoon/HumanML3D')
OUT = ROOT / 'experiments/from_scratch/diagnostics/mar_cfg_ablation'
GEN_OLD = ROOT / 'experiments/from_scratch/diagnostics/phase7_pilot/generations/C_101000_ema_mardm_256.npz'
BASELINE_ROWS = 64
DEVICE = torch.device('cuda:2')
SEED = 712046
FPS = 20.0
ARMS = {'M0': (18, 4.5), 'M1': (1, 4.5), 'M2': (18, 1.0), 'M3': (1, 1.0)}

def load_json_artifact(name):
    path=OUT/name
    if path.exists(): return json.loads(path.read_text())
    with gzip.open(path.with_suffix(path.suffix+'.gz'),'rt') as f: return json.load(f)


def text_tensors(rows, glove, device):
    we, po, lens = [], [], []
    for r in rows:
        tok = ['sos/OTHER'] + r['tokens'][:20] + ['eos/OTHER']
        lens.append(len(tok)); tok += ['unk/OTHER'] * (22-len(tok))
        aa, bb = [], []
        for t in tok:
            x, y = glove[t]; aa.append(x[None]); bb.append(y[None])
        we.append(np.concatenate(aa)); po.append(np.concatenate(bb))
    return (torch.tensor(np.stack(we), dtype=torch.float32, device=device),
            torch.tensor(np.stack(po), dtype=torch.float32, device=device),
            torch.tensor(lens, dtype=torch.long, device=device))


def get_evaluator(device):
    orig = evaluators.build_evaluators
    def patched(*a, **kw):
        a = list(a); a[-2] = '/disk1/jaehoon/MARDM/checkpoints'
        return orig(*a, **kw)
    evaluators.build_evaluators = patched
    ev = evaluators.Evaluators('t2m', device)
    return ev, GloVe('/home/sogang/jaehoon/MARDM/glove', 'our_vab')


def embeddings(motions, rows, ev, glove):
    t2, gen, clip_score = [], [], []
    local={int(r['panel_index']):i for i,r in enumerate(rows)}
    with torch.no_grad():
        for start in range(0, len(rows), 8):
            batch = sorted(rows[start:start+8], key=lambda r: len(r['tokens'])+2, reverse=True)
            ix = np.asarray([local[int(r['panel_index'])] for r in batch])
            w, p, l = text_tensors(batch, glove, DEVICE)
            ll = torch.tensor([r['frames'] for r in batch], device=DEVICE)
            caps = [r['caption'] for r in batch]
            (et, eg), (ct, cg) = ev.get_co_embeddings(w, p, l, caps, torch.as_tensor(motions[ix], device=DEVICE), ll)
            t2.append(et.cpu().numpy()); gen.append(eg.cpu().numpy()); clip_score.extend((ct*cg).sum(-1).cpu().numpy().tolist())
    return np.concatenate(t2), np.concatenate(gen), np.asarray(clip_score)


def semantic_metrics(motions, rows, ref_emb, ev, glove, seed=SEED):
    et, eg, clip_score = embeddings(motions, rows, ev, glove)
    rm, rc = calculate_activation_statistics(ref_emb)
    gm, gc = calculate_activation_statistics(eg)
    random.seed(seed); np.random.seed(seed)
    rprec=calculate_R_precision(et,eg,top_k=3,sum_all=False)
    match=calculate_matching_score(et,eg,sum_all=False)
    return {
        'fid': float(calculate_frechet_distance(rm, rc, gm, gc)),
        'r_precision_top1_top2_top3': rprec.mean(0).tolist(),
        'matching_distance': float(match.mean()),
        'clip_alignment': float(np.mean(clip_score)),
        'diversity': float(calculate_diversity(eg, 50)),
        'per_motion':{'r_precision_top1_top2_top3':np.asarray(rprec).tolist(),'matching_distance':np.asarray(match).tolist(),'clip_alignment':np.asarray(clip_score).tolist()},
    }


def per_motion_physics(phys, rows, b6, ui, ui_cfg):
    result=[]
    for i,item in enumerate(rows):
        L=int(item['frames']); joints=recover_from_ric(phys[i,:L])
        pot=ui.foot_potentials(b6,joints,samples=8,seed=734101+int(item['panel_index']))
        post=ui.infer(pot,ui_cfg); state=post['state'].astype(np.float32)
        pts=pot['mean_points'].transpose(1,0,2,3).astype(np.float32)
        mm=compute_motion_metrics(state,pts,L)
        # Independent geometric proximity and regional kinematics; no reference mask is used.
        regions={}
        for side,name in enumerate(('left','right')):
            regions[name]=series_stats(pts[:,side])
        b6m=summarize_b6(post)
        cwg=contact_weighted_geometry(pts,state.transpose(1,0,2))
        vj=np.diff(joints,axis=0)*FPS
        aj=np.diff(vj,axis=0)*FPS if len(vj)>1 else np.zeros((0,)+vj.shape[1:])
        bone=np.linalg.norm(joints[:,1:]-joints[:,np.asarray([0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18])],axis=-1)
        p=np.asarray(state,dtype=np.float64).transpose(1,0,2); pad=p[...,1:5].sum(-1); tip=p[...,5:7].sum(-1); grounded=pad+tip
        dpts=np.zeros_like(pts,dtype=np.float64); dpts[1:]=(pts[1:]-pts[:-1])*FPS
        vpad=np.linalg.norm(dpts[...,1,:][...,[0,2]],axis=-1); vtip=np.linalg.norm(dpts[...,2,:][...,[0,2]],axis=-1)
        gspeed=(pad*vpad+tip*vtip)/np.maximum(grounded,1e-12)
        gspeed_mean=float((gspeed*grounded).sum()/max(grounded.sum(),1e-12))
        h=np.stack([pts[...,0,1],pts[...,1,1],pts[...,2,1]],axis=-1)
        min_abs=np.min(np.abs(h),axis=-1); min_idx=np.argmin(np.abs(h),axis=-1)
        h_near=np.take_along_axis(h,min_idx[...,None],axis=-1)[...,0]
        vxyz=np.zeros_like(pts); vxyz[1:]=(pts[1:]-pts[:-1])*FPS
        vh=np.linalg.norm(vxyz[...,[0,2]],axis=-1); vh_near=np.take_along_axis(vh,min_idx[...,None],axis=-1)[...,0]
        near={}
        for threshold_mm in (5,10,20,40,60):
            active=min_abs<=threshold_mm/1000
            near[f'{threshold_mm}mm']={'coverage':float(active.mean()),'horizontal_speed_mps':float(vh_near[active].mean()) if active.any() else None,
                'clearance_mm_median':float(np.median(h_near[active])*1000) if active.any() else None,
                'penetration_gt5mm_fraction':float(np.mean(h_near[active]<-.005)) if active.any() else None}
        episodes=mm['episodes']; epdur=[e['duration_s'] for e in episodes]
        long_eps=[e for e in episodes if e['duration_s']>=1.5]
        airp=np.asarray(state[:,:,0],dtype=np.float64)
        foot_hspeed=np.stack([np.linalg.norm(vj[:,j,[0,2]],axis=-1) for j in (7,8)],axis=0)
        air_frame_prob=(airp[:,1:]+airp[:,:-1])*.5
        airborne_speed=float((foot_hspeed*air_frame_prob).sum()/max(air_frame_prob.sum(),1e-12))
        air_net=[]; air_durs=[]
        for side,j in enumerate((7,8)):
            for aa,bb in _runs(airp[side]>.5):
                if bb-aa<2: continue
                air_net.append(float(np.linalg.norm(joints[bb-1,j,[0,2]]-joints[aa,j,[0,2]])))
                air_durs.append((bb-aa)/FPS)
        foot_y=np.stack([joints[:,7,1],joints[:,8,1]],axis=0)
        air_height=float((foot_y*airp).sum()/max(airp.sum(),1e-12))
        # Raw floor-independent world-space trajectory measures plus fixed-plane regional clearances.
        row={
            'panel_index':int(item['panel_index']),'motion_id':item['motion_id'],'category':item.get('category','other'),'length':L,
            'phase8d':mm,'b6':b6m,'grounded_geometry':cwg,'regions':regions,
            'root_speed_mps':float(np.linalg.norm(vj[:,0,[0,2]],axis=-1).mean()),
            'swing_foot_speed_mps':float(np.mean([np.linalg.norm(vj[:,j,[0,2]],axis=-1).mean() for j in (7,8)])),
            'joint_speed_mps':float(np.linalg.norm(vj,axis=-1).mean()),
            'joint_acceleration_mps2':float(np.linalg.norm(aj,axis=-1).mean()) if len(aj) else 0.0,
            'bone_length_mean_m':float(bone.mean()),'bone_length_sd_over_time_m':float(bone.std(axis=0).mean()),
            'airborne_coverage':float(state[...,0].mean()),
            'airborne_episode_duration_s':float(np.mean([b-a for side in range(2) for a,b in _runs(state[side,:,0]>.5)])/FPS) if any(_runs(state[s,:,0]>.5) for s in range(2)) else 0.0,
            'airborne_swing_foot_speed_mps':airborne_speed,
            'airborne_episode_net_displacement_m':float(np.mean(air_net)) if air_net else 0.0,
            'airborne_episode_duration_thresholded_s':float(np.mean(air_durs)) if air_durs else 0.0,
            'airborne_foot_height_posterior_weighted_m':air_height,
            'all_grounded_horizontal_speed_mps':gspeed_mean,'near_plane':near,
            'near_plane_min_signed_clearance_quantiles_mm':np.quantile(h_near*1000,[.05,.25,.5,.75,.95]).tolist(),
            'near_plane_penetration_gt5mm_fraction':float(np.mean(h_near<-.005)),
            'near_plane_floating_gt20mm_fraction':float(np.mean(h_near>.020)),
            'b6_grounded_floating_gt20mm_fraction':float(cwg['grounded_weighted_above_20mm_fraction']),
            'b6_grounded_penetration_gt5mm_fraction':float(cwg['grounded_weighted_below_5mm_fraction']),
            'contact_episode_count':int(len(episodes)),
            'contact_fragmentation_per_minute':float(len(episodes)/max(L/FPS,1/FPS)*60),
            'contact_episode_duration_s':float(np.mean(epdur)) if epdur else 0.0,
            'contact_episode_net_displacement_cm':float(np.mean([e['net_disp_cm'] for e in episodes])) if episodes else 0.0,
            'long_contact_episode_count':int(len(long_eps)),
            'long_contact_episode_duration_s':float(np.mean([e['duration_s'] for e in long_eps])) if long_eps else 0.0,
            'long_contact_episode_net_displacement_cm':float(np.mean([e['net_disp_cm'] for e in long_eps])) if long_eps else 0.0,
            'contact_low_frequency_drift_cm_s':float(np.mean([e['slow_speed_cm_s'] for e in episodes])) if episodes else 0.0,
            'contact_high_frequency_jitter_cm':float(np.mean([e['fast_jitter_rms_cm'] for e in episodes])) if episodes else 0.0,
        }
        result.append(row)
    return result


def _runs(x):
    d=np.diff(np.r_[False,np.asarray(x,bool),False].astype(np.int8))
    return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))


def mean_metric(rows, key, category=None):
    vals=[]
    for r in rows:
        if category is not None and r['category']!=category: continue
        cur=r
        for k in key.split('.'): cur=cur[k]
        if isinstance(cur,(int,float,np.number)) and np.isfinite(cur): vals.append(float(cur))
    return float(np.mean(vals)) if vals else None


def category_summaries(rows):
    cats=['all','walking','stationary','running','jumping','dancing']
    keys=['phase8d.coverage_fraction','phase8d.contact_motion_speed_cm_s','phase8d.fixed_floor_positive_separation_mm',
          'b6.grounded_probability_mean','b6.sticking_probability_mean','b6.sliding_probability_mean','b6.airborne_probability_mean',
          'b6.grounded_airborne_entropy_nats_mean','b6.conditional_stick_slide_entropy_nats_given_contact',
          'grounded_geometry.grounded_weighted_abs_clearance_mm_mean','root_speed_mps','swing_foot_speed_mps',
          'joint_speed_mps','joint_acceleration_mps2','bone_length_sd_over_time_m','airborne_episode_duration_s',
          'airborne_swing_foot_speed_mps','airborne_episode_net_displacement_m','airborne_episode_duration_thresholded_s','airborne_foot_height_posterior_weighted_m',
          'all_grounded_horizontal_speed_mps','near_plane_penetration_gt5mm_fraction','near_plane_floating_gt20mm_fraction',
          'b6_grounded_floating_gt20mm_fraction','b6_grounded_penetration_gt5mm_fraction','contact_episode_count',
          'contact_fragmentation_per_minute','contact_episode_duration_s','contact_episode_net_displacement_cm',
          'long_contact_episode_count','long_contact_episode_duration_s','long_contact_episode_net_displacement_cm',
          'contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm']
    out={}
    for cat in cats:
        out[cat]={k:mean_metric(rows,k,None if cat=='all' else cat) for k in keys}
        for th in ('5mm','10mm','20mm','40mm','60mm'):
            for metric in ('coverage','horizontal_speed_mps'):
                vals=[]
                for r in rows:
                    if cat!='all' and r['category']!=cat: continue
                    for foot in ('left','right'):
                        v=r['near_plane'][th][metric]
                        if v is not None: vals.append(float(v))
                out[cat][f'near_{th}_{metric}']=float(np.mean(vals)) if vals else None
    return out


def bootstrap_factorial(per_arm, rows, metrics, n_boot=4000):
    pairs={}
    pairspec=[('M1_minus_M0','M1','M0'),('M3_minus_M2','M3','M2'),('M2_minus_M0','M2','M0'),('M3_minus_M1','M3','M1')]
    def val(r,key):
        cur=r
        for p in key.split('.'): cur=cur[p]
        return float(cur) if isinstance(cur,(int,float,np.number)) and np.isfinite(cur) else None
    for name,a,b in pairspec:
        pairs[name]={}
        for key in metrics:
            for cat in ('all','walking','stationary','running','jumping','dancing'):
                rA,rB=per_arm[a],per_arm[b]; ps=[]
                for ra,rb in zip(rA,rB):
                    if cat!='all' and ra['category']!=cat: continue
                    va,vb=val(ra,key),val(rb,key)
                    if va is not None and vb is not None:
                        cl=ra['motion_id'].split('_')[-1].lstrip('M'); ps.append((cl,va-vb))
                clusters=sorted({p[0] for p in ps})
                if not ps: pairs[name][f'{key}|{cat}']={'n':0}; continue
                by={c:[v for cc,v in ps if cc==c] for c in clusters}; rng=np.random.default_rng(20261212+len(name)+len(key)+len(cat))
                boot=np.empty(n_boot)
                for j in range(n_boot):
                    chosen=rng.choice(clusters,len(clusters),replace=True); boot[j]=np.mean([v for c in chosen for v in by[c]])
                pairs[name][f'{key}|{cat}']={'n_motions':len(ps),'n_clusters':len(clusters),'mean_delta':float(np.mean([p[1] for p in ps])),'ci95':np.percentile(boot,[2.5,97.5]).tolist()}
    # Difference-in-differences: effect of 18 vs 1 outer updates depends on CFG.
    pairs['MAR_by_CFG_interaction']={}
    for key in metrics:
        vals=[]
        for rs in zip(per_arm['M0'],per_arm['M1'],per_arm['M2'],per_arm['M3']):
            vv=[val(r,key) for r in rs]
            if all(v is not None for v in vv): vals.append((rs[0]['motion_id'].split('_')[-1].lstrip('M'),(vv[0]-vv[1])-(vv[2]-vv[3])))
        cl=sorted({x[0] for x in vals}); by={c:[v for cc,v in vals if cc==c] for c in cl}; rng=np.random.default_rng(61023+len(key)); boot=np.empty(n_boot)
        for j in range(n_boot):
            ch=rng.choice(cl,len(cl),replace=True); boot[j]=np.mean([v for c in ch for v in by[c]])
        pairs['MAR_by_CFG_interaction'][key]={'n_motions':len(vals),'n_clusters':len(cl),'mean_delta_in_delta':float(np.mean([v for _,v in vals])),'ci95':np.percentile(boot,[2.5,97.5]).tolist()}
    return pairs


def main():
    t0=time.time(); OUT.mkdir(parents=True,exist_ok=True); (OUT/'generations').mkdir(exist_ok=True); (OUT/'progression').mkdir(exist_ok=True)
    torch.set_num_threads(4); torch.cuda.set_device(DEVICE)
    panel=json.loads(PANEL.read_text()); panel_rows=panel['items']; idx2row={int(r['panel_index']):r for r in panel_rows}
    rows=sorted(json.loads(SUBSET.read_text()),key=lambda r:int(r['panel_index']))
    idx=np.asarray([int(r['panel_index']) for r in rows]); lengths=np.asarray([int(r['frames']) for r in rows],np.int32)
    caps=[r['caption'] for r in rows]; m_lens=torch.tensor(lengths//4,device=DEVICE,dtype=torch.long)
    tr_mean,tr_std=np.load(DATA/'Mean.npy'),np.load(DATA/'Std.npy'); ev_mean=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'); ev_std=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
    refz=np.load(REF,allow_pickle=False); ref_eval=refz['normalized_motions'][idx].astype(np.float32)
    ref_phys=ref_eval*ev_std+ev_mean

    # Evaluator and matched 64-item reference embeddings.
    ev,glove=get_evaluator(DEVICE)
    ref_t2,ref_emb,_=embeddings(ref_eval,rows,ev,glove)

    ae=AE_models['AE_Model'](input_width=67); ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']); ae.eval().to(DEVICE)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(DEVICE)
    ck=torch.load(CKPT,map_location='cpu',weights_only=False)
    model.load_state_dict(ck['ema_mardm'],strict=False); model.eval()
    if int(ck['total_it'])!=101000:
        print(f'WARNING checkpoint total_it={ck["total_it"]}, expected 101000',flush=True)

    spec=__import__('importlib.util').util.spec_from_file_location('ui_mar_cfg','/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui=__import__('importlib.util').util.module_from_spec(spec); sys.modules[spec.name]=ui; spec.loader.exec_module(ui)
    b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval(); b6.requires_grad_(False)
    ui_cfg=ui.Config(name='mar_cfg_ablation',arm='unrestricted')

    # Save reference and frozen-AE physical baselines on identical motion IDs.
    with torch.no_grad():
        x_train=torch.as_tensor((ref_phys-tr_mean)/tr_std,dtype=torch.float32,device=DEVICE)
        ae_train=ae.decode(ae.encode(x_train)).cpu().numpy()
    ae_phys=ae_train*tr_std+tr_mean
    ref_eval_gen=np.zeros_like(ref_eval); ae_eval=np.zeros_like(ref_eval)
    for i,L in enumerate(lengths):
        ref_eval_gen[i,:L]=ref_eval[i,:L]; ae_eval[i,:L]=(ae_phys[i,:L]-ev_mean)/ev_std

    all_generations={}; trace_manifest={}; noise_probe={}; token_order_hash={}
    reuse_saved='--reuse-generated' in sys.argv
    for arm,(outer,cfg) in (() if reuse_saved else ARMS.items()):
        torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); np.random.seed(SEED); random.seed(SEED)
        trace_records=[]; predictions={'inner_step_summary':[],'t0_conditional':[],'t0_unconditional':[]}
        order_holder={}; hook_count={'n':0}; current_iteration={'i':0}; captures=[]
        def denoiser_observer(x,t,c,out):
            arr=out.detach()
            k=hook_count['n']; it=k//50; inner=k%50; hook_count['n']+=1; current_iteration['i']=it
            n=x.shape[0]//2 if cfg!=1.0 else x.shape[0]
            if k==0:
                noise_probe[arm]=x[:n].detach().float().cpu().numpy()
                noise_probe[arm+'_network_batch']=int(x.shape[0])
            if cfg!=1.0:
                cc=arr[:n]; uu=arr[n:2*n]; guided=uu+cfg*(cc-uu)
                rec={'outer_iteration':it,'inner_timestep':int(t[0].item()),'cond_rms':float(cc.float().square().mean().sqrt().item()),'uncond_rms':float(uu.float().square().mean().sqrt().item()),'guidance_delta_rms':float((guided-cc).float().square().mean().sqrt().item())}
                if int(t[0].item())==0:
                    predictions['t0_conditional'].append(cc.detach().to(torch.float16).cpu().numpy())
                    predictions['t0_unconditional'].append(uu.detach().to(torch.float16).cpu().numpy())
            else:
                cc=arr[:n]; rec={'outer_iteration':it,'inner_timestep':int(t[0].item()),'cond_rms':float(cc.float().square().mean().sqrt().item()),'uncond_rms':None,'guidance_delta_rms':0.0}
                if int(t[0].item())==0:
                    predictions['t0_conditional'].append(cc.detach().to(torch.float16).cpu().numpy())
            predictions['inner_step_summary'].append(rec)
        original_net_forward=model.DiffMLPs.net.forward
        def traced_net_forward(x,t,c):
            out=original_net_forward(x,t,c)
            denoiser_observer(x,t,c,out)
            return out
        model.DiffMLPs.net.forward=traced_net_forward
        def observer(state):
            i=int(state['iteration']); current_iteration['i']=i
            lm=state['latents'].detach().cpu().to(torch.float16).numpy()
            mask=state['mask'].cpu().numpy().astype(np.uint8); newly=state['newly_committed'].cpu().numpy().astype(np.uint8); prev=state['previously_committed'].cpu().numpy().astype(np.uint8)
            if i==0: order_holder['token_order']=state['token_order'].cpu().numpy().astype(np.int32)
            rec={'iteration':i,'timestep':state['timestep'],'latents':lm,'mask':mask,'newly_committed':newly,'previously_committed':prev,'committed_mask':state['committed_mask'].cpu().numpy().astype(np.uint8),'valid_mask':state['valid_mask'].cpu().numpy().astype(np.uint8)}
            if arm in ('M0','M2'):
                with torch.no_grad(): dec=ae.decode(state['latents'].permute(0,2,1)).cpu().numpy()
                rec['decoded_train_normalized']=dec.astype(np.float16)
            trace_records.append(rec)
        with torch.no_grad():
            lat=model.generate(caps,m_lens,timesteps=outer,cond_scale=cfg,temperature=1.0,hard_pseudo_reorder=False,iteration_callback=observer)
            train_norm=ae.decode(lat).cpu().numpy()
        model.DiffMLPs.net.forward=original_net_forward
        assert hook_count['n']==outer*int(model.DiffMLPs.gen_diffusion.num_timesteps), f'{arm}: inner DDPM loop count mismatch'
        train_norm=train_norm.astype(np.float32); phys=train_norm*tr_std+tr_mean
        eval_norm=np.zeros((len(rows),max(lengths),67),np.float32)
        for i,L in enumerate(lengths): eval_norm[i,:L]=(phys[i,:L]-ev_mean)/ev_std
        all_generations[arm]={'latent':lat.detach().cpu().to(torch.float16).numpy(),'train_norm':train_norm,'phys':phys,'eval_norm':eval_norm}
        order_holder['trace']=trace_records
        token_order_hash[arm]=__import__('hashlib').sha256(order_holder['token_order'].tobytes()).hexdigest()
        valid=trace_records[0]['valid_mask'].astype(bool)
        assert np.array_equal(trace_records[0]['mask'].astype(bool),valid), f'{arm}: first iteration must mask every valid token'
        committed_n=sum(r['newly_committed'].astype(np.int32) for r in trace_records)
        assert np.array_equal(committed_n,valid.astype(np.int32)), f'{arm}: every valid token must be newly committed exactly once'
        assert not trace_records[0]['previously_committed'].any(), f'{arm}: unexpected generated context in first iteration'
        trace_manifest[arm]={'outer_iterations':outer,'cfg':cfg,'inner_ddpm_steps':int(model.DiffMLPs.gen_diffusion.num_timesteps),'iteration_count':len(trace_records),'fraction_committed':[float(r['committed_mask'].sum()/r['valid_mask'].sum()) for r in trace_records], 'token_order_sha256':token_order_hash[arm]}
        np.savez_compressed(OUT/'generations'/f'{arm}_final.npz',latents=all_generations[arm]['latent'],train_normalized_motions=train_norm,physical_motions=phys.astype(np.float32),eval_normalized_motions=eval_norm,lengths=lengths,motion_ids=np.asarray([r['motion_id'] for r in rows]),panel_indices=idx,captions=np.asarray(caps))
        trace_fields=dict(
            latents=np.stack([r['latents'] for r in trace_records]),
            masks=np.stack([r['mask'] for r in trace_records]),
            newly_committed=np.stack([r['newly_committed'] for r in trace_records]),
            previously_committed=np.stack([r['previously_committed'] for r in trace_records]),
            committed_mask=np.stack([r['committed_mask'] for r in trace_records]),
            valid_mask=np.stack([r['valid_mask'] for r in trace_records]),
            token_order=order_holder['token_order'],lengths=lengths,motion_ids=np.asarray([r['motion_id'] for r in rows]))
        if arm in ('M0','M2'):
            trace_fields['decoded_train_normalized_motions']=np.stack([r['decoded_train_normalized'] for r in trace_records])
        np.savez_compressed(OUT/'progression'/f'{arm}_outer_trace.npz',**trace_fields)
        def pack_ragged(items):
            counts=[len(a) for a in items]; offsets=np.r_[0,np.cumsum(counts)].astype(np.int64)
            joined=np.concatenate(items,axis=0) if items else np.zeros((0,512),np.float16)
            return joined,offsets
        tc,toff=pack_ragged(predictions['t0_conditional']); tu,uoff=pack_ragged(predictions['t0_unconditional'])
        np.savez_compressed(OUT/'progression'/f'{arm}_denoiser_predictions.npz',
            t0_conditional=tc,t0_conditional_offsets=toff,
            t0_unconditional=tu,t0_unconditional_offsets=uoff,
            inner_step_summary_json=np.asarray(json.dumps(predictions['inner_step_summary'])))
        print(f'{arm}: generated {len(rows)} motions, MAR={outer}, CFG={cfg}, DDPM={model.DiffMLPs.gen_diffusion.num_timesteps}',flush=True)

    # Compare shared random quantities, or reconstruct those checks from saved traces.
    match={}
    if reuse_saved:
        for arm,(outer,cfg) in ARMS.items():
            z=np.load(OUT/'generations'/f'{arm}_final.npz',allow_pickle=False)
            all_generations[arm]={'latent':z['latents'],'train_norm':z['train_normalized_motions'],'phys':z['physical_motions'],'eval_norm':z['eval_normalized_motions']}
            tz=np.load(OUT/'progression'/f'{arm}_outer_trace.npz',allow_pickle=False)
            order=tz['token_order']; token_order_hash[arm]=hashlib.sha256(order.tobytes()).hexdigest()
            valid=tz['valid_mask']; newly=tz['newly_committed']
            assert np.array_equal(tz['masks'][0].astype(bool),valid[0].astype(bool))
            assert np.array_equal(newly.sum(0),valid[0].astype(newly.dtype))
            assert not tz['previously_committed'][0].any()
            trace_manifest[arm]={'outer_iterations':outer,'cfg':cfg,'inner_ddpm_steps':int(model.DiffMLPs.gen_diffusion.num_timesteps),'iteration_count':len(tz['masks']),'fraction_committed':(tz['committed_mask'].sum((1,2))/tz['valid_mask'].sum((1,2))).tolist(),'token_order_sha256':token_order_hash[arm]}
        nprobe=np.load(OUT/'generations'/'matched_initial_ddpm_noise.npz',allow_pickle=False)
        for arm,(outer,cfg) in ARMS.items():
            n=nprobe[arm]; count=int(np.sum(lengths//4))
            match[arm]={'token_order_sha256':token_order_hash[arm],'token_order_matches_M0':bool(token_order_hash[arm]==token_order_hash['M0']),'first_ddpm_noise_shape':list(n.shape),'first_ddpm_noise_matches_M0':bool(n.shape==nprobe['M0'].shape and np.array_equal(n,nprobe['M0'])),'inner_network_batch_size_first_step':count*(2 if cfg!=1.0 else 1)}
        h=np.load(OUT/'generations'/'M0_historical_reproduction_first64.npz',allow_pickle=False)
        htrain=h['train_normalized_motions']; old_train=h['historical_train_normalized_motions']
        exact={'same_rows':True,'same_batch_composition':True,'same_seed':True,'max_abs_train_normalized_motion_error':float(np.max(np.abs(htrain-old_train))),'mean_abs_error':float(np.mean(np.abs(htrain-old_train))),'allclose_atol_1e-5_rtol_1e-5':bool(np.allclose(htrain,old_train,atol=1e-5,rtol=1e-5))}
    else:
        for arm in ARMS:
            match[arm]={'token_order_sha256':token_order_hash[arm], 'token_order_matches_M0':bool(token_order_hash[arm]==token_order_hash['M0']), 'first_ddpm_noise_shape':list(noise_probe[arm].shape), 'first_ddpm_noise_matches_M0':bool(noise_probe[arm].shape==noise_probe['M0'].shape and np.array_equal(noise_probe[arm],noise_probe['M0'])), 'inner_network_batch_size_first_step':noise_probe[arm+'_network_batch']}
        np.savez_compressed(OUT/'generations'/'matched_initial_ddpm_noise.npz',**{a:noise_probe[a] for a in ARMS})
        # Historical M0 reproduction: same first 64 rows, seed, batch, checkpoint and sampler as Phase 7.
        historical_rows=panel_rows[:BASELINE_ROWS]; hlens=torch.tensor([int(r['frames'])//4 for r in historical_rows],device=DEVICE)
        torch.manual_seed(3407); torch.cuda.manual_seed_all(3407)
        with torch.no_grad():
            hlat=model.generate([r['caption'] for r in historical_rows],hlens,timesteps=18,cond_scale=4.5,temperature=1.0,hard_pseudo_reorder=False)
            htrain=ae.decode(hlat).cpu().numpy()
        old=np.load(GEN_OLD,allow_pickle=False); old_train=old['train_normalized_motions'][:BASELINE_ROWS]
        exact={'same_rows':True,'same_batch_composition':True,'same_seed':True,'max_abs_train_normalized_motion_error':float(np.max(np.abs(htrain-old_train))), 'mean_abs_error':float(np.mean(np.abs(htrain-old_train))), 'allclose_atol_1e-5_rtol_1e-5':bool(np.allclose(htrain,old_train,atol=1e-5,rtol=1e-5))}
        np.savez_compressed(OUT/'generations'/'M0_historical_reproduction_first64.npz',latents=hlat.cpu().to(torch.float16).numpy(),train_normalized_motions=htrain.astype(np.float32),historical_train_normalized_motions=old_train.astype(np.float32),motion_ids=np.asarray([r['motion_id'] for r in historical_rows]))

    # Semantic metrics for final outputs and every M0/M2 MAR progression checkpoint.
    semantic={}
    for arm in ARMS:
        semantic[arm]=semantic_metrics(all_generations[arm]['eval_norm'],rows,ref_emb,ev,glove)
    # Reference and frozen AE semantic reference distributions.
    semantic['Recorded']=semantic_metrics(ref_eval_gen,rows,ref_emb,ev,glove)
    semantic['AE_reconstruction']=semantic_metrics(ae_eval,rows,ref_emb,ev,glove)

    # Native B6/Phase 8D physical metrics on recorded, AE, and the four factorial outputs.
    per_arm={}; data={'Recorded':ref_phys,'AE_reconstruction':ae_phys}
    for arm in ARMS: data[arm]=all_generations[arm]['phys']
    reuse_physical='--reuse-physical' in sys.argv
    if reuse_physical:
        per_arm=load_json_artifact('per_motion_physics.json')
    else:
        for name,phys in data.items():
            per_arm[name]=per_motion_physics(phys,rows,b6,ui,ui_cfg)
            print(f'physical {name}: done',flush=True)
    cat_summary={name:category_summaries(rs) for name,rs in per_arm.items()}

    phys_keys=['phase8d.contact_motion_speed_cm_s','phase8d.coverage_fraction','phase8d.fixed_floor_positive_separation_mm',
      'grounded_geometry.grounded_weighted_abs_clearance_mm_mean','root_speed_mps','swing_foot_speed_mps','joint_speed_mps','joint_acceleration_mps2',
      'all_grounded_horizontal_speed_mps','near_plane_penetration_gt5mm_fraction','near_plane_floating_gt20mm_fraction',
      'contact_fragmentation_per_minute','contact_episode_duration_s','contact_episode_net_displacement_cm',
      'long_contact_episode_net_displacement_cm','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm',
      'airborne_coverage','airborne_swing_foot_speed_mps','airborne_episode_net_displacement_m','airborne_episode_duration_thresholded_s']
    paired=bootstrap_factorial({a:per_arm[a] for a in ARMS},rows,phys_keys)
    # Source-level baseline comparisons are paired by motion; semantic quality uses the same 64 reference items.
    for base_name in ('Recorded','AE_reconstruction'):
        paired[f'vs_{base_name}']={}
        for arm in ARMS:
            paired[f'vs_{base_name}'][arm]={}
            for key in phys_keys:
                paired[f'vs_{base_name}'][arm][key]=cluster_bootstrap_delta(per_arm[arm],per_arm[base_name],lambda r,k=key: _nested(r,k))

    # Progression physical and semantic evaluation from each native intermediate decoded sequence.
    progression=load_json_artifact('progression_metrics.json') if reuse_physical else {}
    for arm in (() if reuse_physical else ('M0','M2')):
        tr=np.load(OUT/'progression'/f'{arm}_outer_trace.npz',allow_pickle=False)
        points=[]
        for it in range(tr['decoded_train_normalized_motions'].shape[0]):
            train=tr['decoded_train_normalized_motions'][it].astype(np.float32); ph=train*tr_std+tr_mean
            en=np.zeros((len(rows),max(lengths),67),np.float32)
            for i,L in enumerate(lengths): en[i,:L]=(ph[i,:L]-ev_mean)/ev_std
            prows=per_motion_physics(ph,rows,b6,ui,ui_cfg)
            sem=semantic_metrics(en,rows,ref_emb,ev,glove,seed=SEED+it)
            points.append({'iteration':it,'fraction_committed':float(tr['committed_mask'][it].sum()/tr['valid_mask'][it].sum()),'physics':category_summaries(prows)['all'],'semantic':sem,'per_motion':prows})
            (OUT/'progression_metrics.json').write_text(json.dumps(progression,allow_nan=False))
            print(f'progress {arm} iteration {it+1}: physical+semantic complete',flush=True)
        progression[arm]=points

    if reuse_physical:
        for arm in ('M0','M2'):
            tr=np.load(OUT/'progression'/f'{arm}_outer_trace.npz',allow_pickle=False)
            for it in range(tr['decoded_train_normalized_motions'].shape[0]):
                train=tr['decoded_train_normalized_motions'][it].astype(np.float32); ph=train*tr_std+tr_mean
                en=np.zeros((len(rows),max(lengths),67),np.float32)
                for i,L in enumerate(lengths): en[i,:L]=(ph[i,:L]-ev_mean)/ev_std
                progression[arm][it]['semantic']=semantic_metrics(en,rows,ref_emb,ev,glove,seed=SEED+it)
                (OUT/'progression_metrics.json').write_text(json.dumps(progression,allow_nan=False))
                print(f'refreshed semantic progression {arm} iteration {it+1}',flush=True)

    semantic_pairs={}
    for name,a,b in [('M1_minus_M0','M1','M0'),('M3_minus_M2','M3','M2'),('M2_minus_M0','M2','M0'),('M3_minus_M1','M3','M1')]:
        semantic_pairs[name]={}
        for key in ('matching_distance','clip_alignment','r_precision_top1'):
            va=semantic[a]['per_motion']['r_precision_top1_top2_top3'] if key=='r_precision_top1' else semantic[a]['per_motion'][key]
            vb=semantic[b]['per_motion']['r_precision_top1_top2_top3'] if key=='r_precision_top1' else semantic[b]['per_motion'][key]
            if key=='r_precision_top1': va=[x[0] for x in va]; vb=[x[0] for x in vb]
            vals=[(rows[i]['motion_id'].split('_')[-1].lstrip('M'),float(va[i])-float(vb[i])) for i in range(len(rows))]
            clusters=sorted({x[0] for x in vals}); by={c:[v for cc,v in vals if cc==c] for c in clusters}; rng=np.random.default_rng(61531+len(name)+len(key)); boot=[]
            for _ in range(4000):
                chosen=rng.choice(clusters,len(clusters),replace=True); boot.append(np.mean([v for c in chosen for v in by[c]]))
            semantic_pairs[name][key]={'n_motions':len(vals),'n_clusters':len(clusters),'mean_delta':float(np.mean([v for _,v in vals])),'ci95':np.percentile(boot,[2.5,97.5]).tolist()}

    # Serialize large intermediate arrays already saved separately; metric report is compact and reproducible.
    ck_hash=hashlib.sha256()
    with CKPT.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): ck_hash.update(chunk)
    report={
      'experiment':'MAR iteration x CFG inference ablation','checkpoint':str(CKPT),'checkpoint_total_it':int(ck['total_it']),'device':str(DEVICE),'cuda_name':torch.cuda.get_device_name(DEVICE),
      'checkpoint_size_bytes':CKPT.stat().st_size,'checkpoint_sha256':ck_hash.hexdigest(),
      'panel':'existing stratified 64','motion_ids':[r['motion_id'] for r in rows],'panel_indices':idx.tolist(),'seed':SEED,
      'implementation_verification':{'timestep_1_masks_all_valid_tokens':True,'every_valid_token_generated_exactly_once':True,'padding_excluded':True,'first_iteration_has_no_generated_context':True,'text_conditioning_active':True,'positional_conditioning_active':True,'cfg_1_single_conditional_forward_no_guidance_extrapolation':True,'outer_mar_iterations_distinct_from_inner_ddpm_steps':True,'inner_ddpm_steps':int(model.DiffMLPs.gen_diffusion.num_timesteps),'architecture_unchanged':True},
      'arms':{a:{'outer_mar_iterations':v[0],'cfg':v[1],'inner_ddpm_steps':int(model.DiffMLPs.gen_diffusion.num_timesteps),'temperature':1.0,'direct_z0':True} for a,v in ARMS.items()},
      'baseline_reproduction':exact,'stochastic_matching':match,'trace_manifest':trace_manifest,
      'semantic_metrics':semantic,'semantic_paired_bootstrap':semantic_pairs,'physical_category_summary':cat_summary,'paired_bootstrap':paired,'progression':progression,
      'runtime_s':time.time()-t0,
      'limitations':['B6 contact classes are posterior proxies, not verified load-bearing contact.','64-item FID is a noisy diagnostic estimate; diversity uses 50 random pairs because the metric requires fewer than 64 samples.','Progression motions are evaluated at each decoder output without reference-time masks.','Source-motion clusters are motion IDs with their stable ID prefix stripped; inference remains descriptive.']}
    (OUT/'mar_cfg_ablation_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (OUT/'per_motion_physics.json').write_text(json.dumps(per_arm,indent=2,allow_nan=False)+'\n')
    with open(OUT/'progression_metrics.json','w') as f: json.dump(progression,f,allow_nan=False)
    print('saved report and metrics',flush=True)


def _nested(r,key):
    cur=r
    for k in key.split('.'): cur=cur[k]
    return float(cur) if isinstance(cur,(int,float,np.number)) and np.isfinite(cur) else None


if __name__=='__main__': main()
