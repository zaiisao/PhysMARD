#!/usr/bin/env python3
"""Summarize commitment/decoder drift and render progression/factorial figures."""
import json
import gzip
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
sys.path.insert(0,str(ROOT))
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric

OUT=ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation'
MEAN=np.load('/disk4/jaehoon/HumanML3D/Mean.npy'); STD=np.load('/disk4/jaehoon/HumanML3D/Std.npy')
FPS=20.0


def commitment_analysis():
    out={}
    for arm in ('M0','M2'):
        tr=np.load(OUT/'progression'/f'{arm}_outer_trace.npz',allow_pickle=False)
        z=tr['latents'].astype(np.float32); decoded=tr['decoded_train_normalized_motions'].astype(np.float32)
        masks=tr['previously_committed'].astype(bool); valid=tr['valid_mask'][0].astype(bool)
        niter,B,L,D=z.shape; per_iter=[]
        prev_joints=None
        for it in range(niter):
            ph=decoded[it]*STD+MEAN
            joints=[recover_from_ric(ph[i,:int(tr['lengths'][i])]) for i in range(B)]
            changed_latent=[]; changed_feat=[]; changed_world=[]; changed_root=[]; changed_foot=[]; changed_frac=[]
            if it>0:
                for b in range(B):
                    cm=masks[it,b]
                    if not cm.any(): continue
                    diff=np.abs(z[it,b]-z[it-1,b])
                    changed_latent.append(float(diff[cm].mean()))
                    current_r=ph[b]
                    previous_r=decoded[it-1,b].astype(np.float32)*STD+MEAN
                    fm=np.repeat(cm,4)[:len(current_r)].astype(bool)
                    fm[int(tr['lengths'][b]):]=False
                    if not fm.any(): continue
                    changed_feat.append(float(np.abs(current_r[fm]-previous_r[fm]).mean()))
                    jj=joints[b]; pj=prev_joints[b]
                    # Root integration can move later decoded world positions even where the latent token is fixed.
                    jj0=recover_from_ric(previous_r[:int(tr['lengths'][b])])
                    world_mask=fm[:len(jj)]
                    if not world_mask.any(): continue
                    delta=np.linalg.norm(jj[world_mask]-jj0[world_mask],axis=-1)
                    changed_world.append(float(delta.mean()*100.0))
                    changed_root.append(float(np.linalg.norm(jj[world_mask,0]-jj0[world_mask,0],axis=-1).mean()*100.0))
                    changed_foot.append(float(np.linalg.norm(jj[world_mask][:,[7,8],:][:,:,[0,2]]-jj0[world_mask][:,[7,8],:][:,:,[0,2]],axis=-1).mean()*100.0))
                    changed_frac.append(float(np.mean(delta>0.01)))
            per_iter.append({
                'iteration':it+1,'fraction_committed':float(tr['committed_mask'][it].sum()/tr['valid_mask'][it].sum()),
                'n_previously_committed_tokens':int(masks[it].sum()),
                'latent_change_mean_on_previous_context':float(np.mean(changed_latent)) if changed_latent else None,
                'decoded_feature_change_mean_on_previous_context':float(np.mean(changed_feat)) if changed_feat else None,
                'world_joint_displacement_cm_on_previous_context':float(np.mean(changed_world)) if changed_world else None,
                'root_displacement_cm_on_previous_context':float(np.mean(changed_root)) if changed_root else None,
                'foot_horizontal_displacement_cm_on_previous_context':float(np.mean(changed_foot)) if changed_foot else None,
                'fraction_previous_context_frames_world_shift_gt_1cm':float(np.mean(changed_frac)) if changed_frac else None,
            })
            prev_joints=joints
        out[arm]=per_iter
    (OUT/'commitment_coherence.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out


def _cluster_ci(per_motion,key,category=None,n_boot=2000,seed=61617):
    vals=[]
    for r in per_motion:
        if category and r['category']!=category: continue
        cur=r
        for p in key.split('.'): cur=cur[p]
        if cur is not None and isinstance(cur,(int,float,np.number)) and np.isfinite(cur):
            cl=r['motion_id'].split('_')[-1].lstrip('M'); vals.append((cl,float(cur)))
    if not vals: return None,None
    clusters=sorted({c for c,_ in vals}); by={c:[v for cc,v in vals if cc==c] for c in clusters}
    rng=np.random.default_rng(seed+len(key)+(len(category) if category else 0)); boot=np.empty(n_boot)
    for i in range(n_boot):
        chosen=rng.choice(clusters,len(clusters),replace=True); boot[i]=np.mean([v for c in chosen for v in by[c]])
    return float(np.mean([v for _,v in vals])),np.percentile(boot,[2.5,97.5])


def progression_plot(report):
    prog=report['progression']; fig,axs=plt.subplots(2,3,figsize=(14,8)); axs=axs.ravel()
    specs=[('phase8d.contact_motion_speed_cm_s','B6 contact-point speed (cm/s)','all'),
           ('contact_low_frequency_drift_cm_s','Low-frequency drift (cm/s)','all'),
           ('contact_high_frequency_jitter_cm','High-frequency jitter (cm)','all'),
           ('grounded_geometry.grounded_weighted_abs_clearance_mm_mean','Grounded-weighted |clearance| (mm)','all'),
           ('semantic.fid','FID (64-item; descriptive)','fid'),
           ('semantic.clip_alignment','CLIP text-motion alignment','clip')]
    for ax,(key,label,kind) in zip(axs,specs):
        for arm,color in [('M0','#2563eb'),('M2','#e45756')]:
            xs=[]; means=[]; lows=[]; highs=[]
            for p in prog[arm]:
                xs.append(p['iteration'])
                if kind=='fid':
                    means.append(p['semantic']['fid']); lows.append(np.nan); highs.append(np.nan)
                elif kind=='clip':
                    means.append(p['semantic']['clip_alignment']); lows.append(np.nan); highs.append(np.nan)
                else:
                    mean,ci=_cluster_ci(p['per_motion'],key,seed=61617+p['iteration'])
                    means.append(mean); lows.append(ci[0]); highs.append(ci[1])
            ax.plot(xs,means,'o-',color=color,label=f'{arm}: CFG {4.5 if arm=="M0" else 1.0:g}',ms=3)
            if kind=='all': ax.fill_between(xs,lows,highs,color=color,alpha=.16)
        ax.set_xlabel('Outer MAR iteration'); ax.set_ylabel(label); ax.grid(alpha=.25)
    axs[0].legend(frameon=False,fontsize=8)
    commit_ax=axs[0].twinx()
    for arm,color in [('M0','#2563eb'),('M2','#e45756')]:
        commit_ax.plot([p['iteration'] for p in prog[arm]],[p['fraction_committed'] for p in prog[arm]],ls=':',color=color,alpha=.7)
    commit_ax.set_ylabel('committed-token fraction')
    fig.suptitle('Native MAR progression: physical coherence and semantic quality',y=.995)
    fig.tight_layout(rect=[0,0,1,.97]); fig.savefig(OUT/'mar_progression_physical_semantic.png',dpi=180); plt.close(fig)


def factorial_plot(report):
    s=report['physical_category_summary']; sem=report['semantic_metrics']; paired=report['paired_bootstrap']; sp=report['semantic_paired_bootstrap']
    fig,axs=plt.subplots(2,3,figsize=(14,8)); axs=axs.ravel()
    metrics=[('phase8d.contact_motion_speed_cm_s','Contact speed (cm/s)'),('contact_low_frequency_drift_cm_s','Low-frequency drift (cm/s)'),
             ('contact_high_frequency_jitter_cm','Jitter (cm)'),('phase8d.coverage_fraction','Contact coverage'),('semantic.fid','FID (descriptive)'),('semantic.clip_alignment','CLIP alignment')]
    for ax,(key,label) in zip(axs,metrics):
        for cfg,color in [(4.5,'#2563eb'),(1.0,'#e45756')]:
            x=np.array([1,18]); arms=['M1','M0'] if cfg==4.5 else ['M3','M2']
            y=[]
            for a in arms:
                if key.startswith('semantic.'):
                    y.append(sem[a][key.split('.')[1]])
                else: y.append(s[a]['all'][key])
            ax.plot(x,y,'o-',color=color,label=f'CFG {cfg:g}')
            pair='M0_minus_M1' if cfg==4.5 else 'M2_minus_M3'
            if key.startswith('semantic.') and key.endswith('clip_alignment'):
                ci=sp['M1_minus_M0' if cfg==4.5 else 'M3_minus_M2']['clip_alignment']['ci95']
                # The 18-iteration contrast is the sign-reversed reported one-step delta.
                delta_ci=[-ci[1],-ci[0]]
            elif key.startswith('semantic.'):
                delta_ci=None
            else:
                pkey=f'{key}|all'; pairrec=paired['M1_minus_M0' if cfg==4.5 else 'M3_minus_M2'][pkey]
                ci=pairrec['ci95']; delta_ci=[-ci[1],-ci[0]]
            if delta_ci is not None:
                ax.annotate(f'18−1 Δ {delta_ci[0]:.2g}…{delta_ci[1]:.2g}',xy=(.02,.96 if cfg==4.5 else .86),xycoords='axes fraction',color=color,fontsize=7)
        ax.set_xticks([1,18]); ax.set_xlabel('Outer MAR iterations'); ax.set_ylabel(label); ax.grid(alpha=.25)
    axs[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Factorial screen on the stratified 64-item subset',y=.995)
    fig.tight_layout(rect=[0,0,1,.97]); fig.savefig(OUT/'mar_cfg_factorial_summary.png',dpi=180); plt.close(fig)


def main():
    co=commitment_analysis()
    report=json.loads((OUT/'mar_cfg_ablation_report.json').read_text())
    pm=OUT/'progression_metrics.json'
    if pm.exists(): progression=json.loads(pm.read_text())
    else:
        with gzip.open(pm.with_suffix(pm.suffix+'.gz'),'rt') as f: progression=json.load(f)
    for arm,items in report['progression'].items():
        for item,full in zip(items,progression[arm]):
            item['per_motion']=full['per_motion']
    report['commitment_coherence']=co
    report['artifacts']={'progression_plot':'mar_progression_physical_semantic.png','factorial_plot':'mar_cfg_factorial_summary.png','commitment_analysis':'commitment_coherence.json'}
    (OUT/'mar_cfg_ablation_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    progression_plot(report); factorial_plot(report)
    print('wrote commitment analysis and figures')

if __name__=='__main__': main()
