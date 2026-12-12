#!/usr/bin/env python3
"""Render native M0 iteration-1 versus iteration-18 synchronized B6/trajectory examples."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # register the 3D projection
from matplotlib.animation import FuncAnimation,PillowWriter
from matplotlib.colors import BoundaryNorm,ListedColormap
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace');sys.path.insert(0,str(ROOT))
sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from original_raw_B6_source.inference import load_model
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric
OUT=ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/representatives';OUT.mkdir(parents=True,exist_ok=True)
TRACE=ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/progression/M0_outer_trace.npz'
PANEL=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json'
MEAN=np.load('/disk4/jaehoon/HumanML3D/Mean.npy');STD=np.load('/disk4/jaehoon/HumanML3D/Std.npy');FPS=20.
PARENTS=[0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18]
EDGES=[(p,i+1) for i,p in enumerate(PARENTS)]
CMAP=ListedColormap(['#eeeeee','#55a868','#e45756','#55a868','#e45756','#55a868','#e45756'])
NORM=BoundaryNorm(np.arange(-.5,7.5,1),7)

def infer_trace(physical,item,b6,ui,cfg):
    L=int(item['frames']);j=recover_from_ric(physical[:L])
    pot=ui.foot_potentials(b6,j,samples=8,seed=734101+int(item['panel_index']))
    post=ui.infer(pot,cfg);pts=pot['mean_points'].transpose(1,0,2,3).astype(np.float32)
    st=np.asarray(post['state']);g=st[...,1:].sum(-1);stick=st[..., [1,3,5]].sum(-1);slide=st[..., [2,4,6]].sum(-1);air=st[...,0]
    pad=st[...,1:5].sum(-1);tip=st[...,5:7].sum(-1)
    # Convert B6 arrays [side,T] to [T,side] for the regional point arrays.
    h=np.divide(pad.T*pts[:,:,1,1]+tip.T*pts[:,:,2,1],g.T,out=np.zeros((L,2)),where=g.T>1e-8)
    xy=pts[:,:,1][:,:,[0,2]];disp=np.linalg.norm(xy-xy[0:1],axis=-1)
    return {'joints':j,'time':np.arange(L)/FPS,'clearance_mm':h*1000,'pad_displacement_cm':disp*100,
      'grounded':g.mean(0),'sticking':stick.mean(0),'sliding':slide.mean(0),'airborne':air.mean(0),'map_state':st.argmax(-1),'points':pts}

def render_pair(initial,final,item,name):
    L=min(len(initial['time']),len(final['time']));t=initial['time'][:L]
    fig=plt.figure(figsize=(14,8));gs=fig.add_gridspec(4,2,width_ratios=[1.2,1.5],hspace=.5,wspace=.3)
    # Two side-by-side skeletons occupy the left half.
    gsleft=gs[:,0].subgridspec(1,2,wspace=.15);axs3=[fig.add_subplot(gsleft[0,k],projection='3d') for k in (0,1)]
    plots=[fig.add_subplot(gs[i,1]) for i in range(4)]
    allj=np.concatenate([initial['joints'][:L],final['joints'][:L]],axis=0)
    xr=(float(allj[:,:,0].min()-.12),float(allj[:,:,0].max()+.12));zr=(float(allj[:,:,2].min()-.12),float(allj[:,:,2].max()+.12));yr=(-.05,float(allj[:,:,1].max()+.12))
    bodies=[]
    for ax,tr,title in zip(axs3,[initial,final],['MAR outer iteration 1','MAR outer iteration 18']):
        ax.set_xlim(*xr);ax.set_ylim(*zr);ax.set_zlim(*yr);ax.set_xlabel('X (m)');ax.set_ylabel('Z (m)');ax.set_zlabel('Y (m)');ax.view_init(elev=12,azim=-70);ax.set_title(title)
        ax.plot([xr[0],xr[1],xr[1],xr[0],xr[0]],[zr[0],zr[0],zr[1],zr[1],zr[0]],[0]*5,color='#888888',lw=.7)
        lines=[ax.plot([],[],[],color='#333333',lw=1.8,marker='o',markersize=2)[0] for _ in EDGES];bodies.append(lines)
    colors=['#2563eb','#e45756'];labels=['iteration 1','iteration 18']
    for k,tr in enumerate((initial,final)):
        plots[0].plot(t,tr['clearance_mm'].mean(1),color=colors[k],label=labels[k])
        plots[1].plot(t,tr['pad_displacement_cm'].mean(1),color=colors[k],label=labels[k])
        plots[2].plot(t,tr['grounded'],color=colors[k],label=labels[k]);plots[2].plot(t,tr['sliding'],color=colors[k],ls='--')
        # One MAP-state row per foot for both snapshots.
        for side in (0,1):
            ax=plots[3];ax.imshow(tr['map_state'][side][None,:],aspect='auto',interpolation='nearest',extent=[0,L/FPS,k*2+side+.45,k*2+side-.45],cmap=CMAP,norm=NORM)
    plots[0].axhline(0,color='#333333',lw=.8);plots[0].set_ylabel('signed clearance (mm)');plots[0].legend(fontsize=8);plots[0].set_title('B6 active PAD/TOE_TIP signed clearance')
    plots[1].set_ylabel('PAD displacement (cm)');plots[1].legend(fontsize=8);plots[1].set_title('World-space PAD displacement from frame 0')
    plots[2].set_ylim(-.02,1.02);plots[2].set_ylabel('posterior probability');plots[2].legend(fontsize=8);plots[2].set_title('B6 grounded solid, sliding dashed; mean over feet')
    plots[3].set_yticks([0,1,2,3],['iter1 L','iter1 R','iter18 L','iter18 R']);plots[3].set_xlabel('time (s)');plots[3].set_title('B6 MAP state: grey air, green stick, red slide')
    cursors=[a.axvline(0,color='#111111',lw=.9) for a in plots]
    for ax in plots[:3]:ax.set_xlim(t[0],t[-1])
    fig.suptitle(f'{name} — same caption/length, independent generated samples; no reference contact mask')
    def update(f):
        for ax,tr,ls in zip(axs3,(initial,final),bodies):
            q=tr['joints'][f]
            for line,(u,v) in zip(ls,EDGES):line.set_data([q[u,0],q[v,0]],[q[u,2],q[v,2]]);line.set_3d_properties([q[u,1],q[v,1]])
        for c in cursors:c.set_xdata([t[f],t[f]])
        return [x for ls in bodies for x in ls]+cursors
    anim=FuncAnimation(fig,update,frames=L,interval=50,blit=False)
    path=OUT/f'M0_{name}_iteration1_vs18.gif';anim.save(path,writer=PillowWriter(fps=12));plt.close(fig)
    return str(path)

def main():
    items=json.loads(PANEL.read_text())['items'];rows=json.load(open(ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'))
    report=json.load(open(ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/mar_cfg_ablation_report.json'))
    summ=report['progression']['M0'][-1]['per_motion'];chosen=[]
    for cat in ('walking','stationary'):
        candidates=[r for r in summ if r['category']==cat]
        candidates=sorted(candidates,key=lambda r:r['phase8d']['contact_motion_speed_cm_s'])
        r=candidates[len(candidates)//2]; local=next(i for i,x in enumerate(rows) if int(x['panel_index'])==r['panel_index']);chosen.append((local,rows[local],cat))
    spec=importlib.util.spec_from_file_location('ui_mar_render','/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py');ui=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ui;spec.loader.exec_module(ui)
    b6=load_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval();b6.requires_grad_(False);cfg=ui.Config(name='mar_cfg_progression',arm='unrestricted')
    tr=np.load(TRACE,allow_pickle=False); paths=[]
    for local,item,cat in chosen:
        L=int(item['frames']);a=tr['decoded_train_normalized_motions'][0,local].astype(np.float32)*STD+MEAN;b=tr['decoded_train_normalized_motions'][-1,local].astype(np.float32)*STD+MEAN
        ia=infer_trace(a,item,b6,ui,cfg);ib=infer_trace(b,item,b6,ui,cfg);paths.append(render_pair(ia,ib,item,cat))
        print(paths[-1],flush=True)
    report['artifacts']['representative_animations']=paths
    ROOTREPORT=ROOT/'experiments/from_scratch/diagnostics/mar_cfg_ablation/mar_cfg_ablation_report.json';ROOTREPORT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
