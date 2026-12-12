#!/usr/bin/env python3
"""Render time-synchronized contact diagnostics for fixed panel walking/stationary examples."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import BoundaryNorm, ListedColormap

ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
sys.path.insert(0,str(ROOT))
sys.path.extend([
 '/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f',
 '/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from original_raw_B6_source.inference import load_model as load_b6_model
from models.AE import AE_models
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import infer_coherent_paths_and_points

PANEL=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
MEAN=np.load('/disk4/jaehoon/HumanML3D/Mean.npy'); STD=np.load('/disk4/jaehoon/HumanML3D/Std.npy')
EVAL_MEAN=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'); EVAL_STD=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
OUT=ROOT/'experiments/from_scratch/diagnostics/contact_regime/representatives'
FPS=20.0
EDGES=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),(9,12),(9,13),(9,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,20)]
TAGS=['recorded','AE_reconstructed','A_101k_ema','B_101k_ema','C_101k_ema','P_103k_ema','Q_103k_ema']


def model_arrays(tag,idx,row,refs,ae,gen_arrays):
    L=int(row['frames'])
    if tag=='recorded': motion=refs[idx,:L].astype(np.float32)*EVAL_STD+EVAL_MEAN
    elif tag=='AE_reconstructed':
        x=refs[idx,:L].astype(np.float32)*EVAL_STD+EVAL_MEAN
        xn=(x-MEAN)/STD; pad=(-L)%4
        if pad: xn=np.pad(xn,((0,pad),(0,0)),mode='edge')
        with torch.no_grad(): dec=ae.decode(ae.encode(torch.from_numpy(xn[None]).float())).squeeze(0).numpy()[:L]
        motion=dec*STD+MEAN
    else: motion=gen_arrays[tag][idx,:L].astype(np.float32)*EVAL_STD+EVAL_MEAN
    joints=recover_from_ric(motion)
    return motion,joints


def make_trace(tag,joints,b6,ui,cfg,panel_idx):
    L=len(joints)
    pot=ui.foot_potentials(b6,joints,samples=8,seed=734101+panel_idx)
    post=ui.infer(pot,cfg)
    pts=pot['mean_points'].transpose(1,0,2,3).astype(np.float32) # T,side,region,xyz
    pr=np.asarray(post['state']).transpose(1,0,2); g=pr[...,1:].sum(-1); stick=pr[..., [1,3,5]].sum(-1); slide=pr[..., [2,4,6]].sum(-1); air=pr[...,0]
    pad=pr[...,1:5].sum(-1); tip=pr[...,5:7].sum(-1)
    h=np.divide(pad*pts[:,:,1,1]+tip*pts[:,:,2,1],g,out=np.zeros_like(g),where=g>1e-8)
    xy=pts[:,:,1][:,:,[0,2]]
    disp=np.linalg.norm(xy-xy[0:1],axis=-1)
    state=pr.argmax(-1).T
    return {'joints':joints,'points':pts,'time':np.arange(L)/FPS,'height':h*1000,'pad_displacement':disp*100,'grounded':g.mean(1),'sticking':stick.mean(1),'sliding':slide.mean(1),'airborne':air.mean(1),'map_state':state,'b6_state_probs':pr}


def render(tag,tr,caption,name):
    j=tr['joints']; t=tr['time']; L=len(t); xlim=(float(j[:,:,0].min()-.15),float(j[:,:,0].max()+.15)); zlim=(float(j[:,:,2].min()-.15),float(j[:,:,2].max()+.15)); ylim=(-.05,float(j[:,:,1].max()+.15))
    fig=plt.figure(figsize=(13,7.5)); gs=fig.add_gridspec(4,2,width_ratios=[1.05,1.5],hspace=.48,wspace=.28)
    ax3=fig.add_subplot(gs[:,0],projection='3d')
    axs=[fig.add_subplot(gs[i,1]) for i in range(4)]
    ax3.set_xlim(*xlim); ax3.set_ylim(*zlim); ax3.set_zlim(*ylim); ax3.set_xlabel('X (m)'); ax3.set_ylabel('Z (m)'); ax3.set_zlabel('Y (m)'); ax3.view_init(elev=12,azim=-70); ax3.set_title(f'Q EMA skeleton — {name}')
    ax3.plot([xlim[0],xlim[1],xlim[1],xlim[0],xlim[0]],[zlim[0],zlim[0],zlim[1],zlim[1],zlim[0]],[0]*5,color='#888888',lw=.7,alpha=.6)
    body=[ax3.plot([],[],[],color='#333333',lw=2.0,marker='o',markersize=2.5)[0] for _ in EDGES]
    ax=axs[0]
    ax.plot(t,tr['height'][:,0],color='#1f77b4',label='left B6-weighted clearance')
    ax.plot(t,tr['height'][:,1],color='#ff7f0e',label='right B6-weighted clearance')
    ax.axhline(0,color='#333333',lw=.8); ax.set_ylabel('clearance (mm)'); ax.legend(fontsize=7,ncol=2,loc='upper right'); ax.set_title('Signed clearance at B6 active PAD/TOE_TIP region')
    ax=axs[1]
    ax.plot(t,tr['pad_displacement'][:,0],color='#1f77b4',label='left PAD')
    ax.plot(t,tr['pad_displacement'][:,1],color='#ff7f0e',label='right PAD')
    ax.set_ylabel('horizontal displacement (cm)'); ax.legend(fontsize=7,ncol=2,loc='upper right'); ax.set_title('World-space PAD displacement from frame 0')
    ax=axs[2]
    for k,c,label in [(0,'#4c78a8','grounded'),(1,'#54a24b','sticking'),(2,'#e45756','sliding'),(3,'#999999','airborne')]:
        vals=[tr['grounded'],tr['sticking'],tr['sliding'],tr['airborne']][k]
        ax.plot(t,vals,color=c,label=label,lw=1.1)
    ax.set_ylim(-.02,1.02); ax.set_ylabel('posterior probability'); ax.legend(fontsize=7,ncol=4,loc='upper right'); ax.set_title('B6 posterior averaged over both feet')
    ax=axs[3]
    state_img=tr['map_state']
    cmap=ListedColormap(['#eeeeee','#55a868','#e45756','#55a868','#e45756','#55a868','#e45756'])
    norm=BoundaryNorm(np.arange(-.5,7.5,1),cmap.N)
    ax.imshow(state_img,aspect='auto',interpolation='nearest',extent=[t[0],t[-1],1.5,-.5],cmap=cmap,norm=norm)
    ax.set_yticks([0,1],['left','right']); ax.set_xlabel('time (s)'); ax.set_title('B6 MAP states: grey air, green stick, red slide')
    cursors=[a.axvline(0,color='#bd1e1e',lw=1) for a in axs]
    for a in axs[:3]: a.set_xlim(t[0],t[-1])
    def update(frame):
        q=j[frame]
        for line,(u,v) in zip(body,EDGES): line.set_data([q[u,0],q[v,0]],[q[u,2],q[v,2]]); line.set_3d_properties([q[u,1],q[v,1]])
        for cursor in cursors: cursor.set_xdata([t[frame],t[frame]])
        return body+cursors
    anim=FuncAnimation(fig,update,frames=L,interval=50,blit=False)
    out=OUT/f'{tag}_{name}_synchronized.gif'; anim.save(out,writer=PillowWriter(fps=12)); plt.close(fig)
    return str(out)


def main():
    OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(8)
    items=json.loads(PANEL.read_text())['items']; indices={49:'walking_49',160:'stationary_160'}
    refz=np.load(REF,allow_pickle=False); refs=refz['normalized_motions']
    ae=AE_models['AE_Model'](input_width=67); ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']); ae.eval()
    paths={}
    gen_arrays={}
    for tag,arm,step in [('A_101k_ema','A',101000),('B_101k_ema','B',101000),('C_101k_ema','C',101000),('P_103k_ema','P',103000),('Q_103k_ema','Q',103000)]:
        d=(ROOT/f'experiments/from_scratch/diagnostics/phase7_pilot/generations/{arm}_101000_ema_mardm_256.npz') if arm in 'ABC' else (ROOT/f'experiments/from_scratch/diagnostics/phase9_pilot/generations/{arm}_103000_ema_mardm_256.npz')
        gen_arrays[tag]=np.load(d,allow_pickle=False)['normalized_motions']
    spec=importlib.util.spec_from_file_location('ui_contact_regime_visuals','/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    ui=importlib.util.module_from_spec(spec); sys.modules[spec.name]=ui; spec.loader.exec_module(ui)
    b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval(); b6.requires_grad_(False)
    cfg=ui.Config(name='contact_regime_visuals',arm='unrestricted')
    traces={}
    for panel_idx,name in indices.items():
        idx=next(i for i,r in enumerate(items) if int(r['panel_index'])==panel_idx); row=items[idx]
        traces[name]={}
        for tag in TAGS:
            _,joints=model_arrays(tag,idx,row,refs,ae,gen_arrays)
            traces[name][tag]=make_trace(tag,joints,b6,ui,cfg,panel_idx)
        # Plot synchronized lines for all sources; free generations have their own time axis and are not phase aligned to Recorded.
        fig,axs=plt.subplots(4,1,figsize=(12,10),sharex=True)
        colors=dict(zip(TAGS,plt.cm.tab10.colors))
        for tag,tr in traces[name].items():
            axs[0].plot(tr['time'],tr['height'].mean(1),color=colors[tag],label=tag,lw=1)
            axs[1].plot(tr['time'],tr['pad_displacement'].mean(1),color=colors[tag],label=tag,lw=1)
            axs[2].plot(tr['time'],tr['grounded'],color=colors[tag],lw=1,label=tag)
            axs[2].plot(tr['time'],tr['sliding'],color=colors[tag],lw=.9,ls='--')
        axs[0].axhline(0,color='#444444',lw=.7); axs[0].set_ylabel('signed clearance (mm)'); axs[0].legend(ncol=4,fontsize=8)
        axs[1].set_ylabel('PAD displacement (cm)'); axs[2].set_ylabel('P(ground) / P(slide)'); axs[2].set_ylim(-.03,1.03)
        # Each source and foot has its own MAP state sequence; no reference labels are transferred.
        rows=[]; labels=[]
        for ti,tag in enumerate(TAGS):
            for side in (0,1): rows.append(traces[name][tag]['map_state'][side]); labels.append(f'{tag} {"L" if side==0 else "R"}')
        axs[3].imshow(np.asarray(rows),aspect='auto',interpolation='nearest',extent=[0,len(rows[0])/FPS,len(rows)-.5,-.5],cmap=ListedColormap(['#eeeeee','#55a868','#e45756','#55a868','#e45756','#55a868','#e45756']),norm=BoundaryNorm(np.arange(-.5,7.5,1),7))
        axs[3].set_yticks(range(len(labels))); axs[3].set_yticklabels(labels,fontsize=7); axs[3].set_ylabel('B6 MAP state'); axs[3].set_xlabel('time within each source clip (s)')
        fig.suptitle(f'{name} — aligned recording/caption selection; generated timing is not reference-phase aligned')
        fig.tight_layout(); png=OUT/f'contact_trace_{name}.png'; fig.savefig(png,dpi=160); plt.close(fig)
        qj=traces[name]['Q_103k_ema']['joints']
        paths[name]=render('Q_103k_ema',traces[name]['Q_103k_ema'],row['caption'],name)
        print(f'rendered {name}: {paths[name]}',flush=True)
    # Slim numerical time-series payload for reproducibility.
    out={name:{tag:{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in tr.items() if k in ['time','height','pad_displacement','grounded','sticking','sliding','airborne','map_state']} for tag,tr in src.items()} for name,src in traces.items()}
    (OUT/'contact_trace_timeseries.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print(f'wrote {len(paths)} animations and 2 synchronized source plots')

if __name__=='__main__': main()
