#!/usr/bin/env python3
"""Render synchronized CFG=1 versus CFG=4.5 motion/contact diagnostics."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
from mpl_toolkits.mplot3d import Axes3D  # registers the '3d' projection
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_projected_guidance/representatives'
GEN=ROOT/'experiments/from_scratch/diagnostics/cfg_projected_guidance/phase1_256/generations'
PANEL=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json'
UI_PATH='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
B6_PATH='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt'
FATCAT='/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f'
TEACHER='/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'
FPS=20.; EDGES=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),(9,12),(9,13),(9,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,20)]

def get_motion(model,scale,panel_index):
    d=np.load(GEN/f'{model}_cfg{scale:g}_seed712046_chunk{panel_index//64}.npz',allow_pickle=False)
    ix=np.flatnonzero(d['panel_indices']==panel_index)
    if len(ix)!=1:raise ValueError(f'panel index {panel_index} absent or duplicated')
    return d['physical_motions'][int(ix[0])]

def trace(motion,b6,ui,cfg,panel_index):
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric
    joints=recover_from_ric(motion.astype(np.float32));pot=ui.foot_potentials(b6,joints,samples=8,seed=928301+panel_index)
    post=ui.infer(pot,cfg); pts=pot['mean_points'].transpose(1,0,2,3).astype(np.float32)
    pr=np.asarray(post['state']).transpose(1,0,2)
    ground=pr[...,1:].sum(-1);stick=pr[..., [1,3,5]].sum(-1);slide=pr[..., [2,4,6]].sum(-1);air=pr[...,0]
    pad=pr[...,1:5].sum(-1);tip=pr[...,5:7].sum(-1)
    height=np.divide(pad*pts[:,:,1,1]+tip*pts[:,:,2,1],ground,out=np.zeros_like(ground),where=ground>1e-8)
    xy=pts[:,:,1][:,:,[0,2]];disp=np.linalg.norm(xy-xy[0:1],axis=-1)
    return {'joints':joints,'time':np.arange(len(joints))/FPS,'height_mm':height*1000,'pad_disp_cm':disp*100,
            'ground':ground.mean(1),'stick':stick.mean(1),'slide':slide.mean(1),'air':air.mean(1),'state':pr.argmax(-1).T}

def render(name,row,traces):
    fig=plt.figure(figsize=(12,7.8));gs=fig.add_gridspec(4,2,height_ratios=[1.15,1.15,.75,.75],hspace=.5,wspace=.2)
    axes3=[fig.add_subplot(gs[0:2,i],projection='3d') for i in range(2)]
    axes=[fig.add_subplot(gs[r,:]) for r in (2,3)]
    cfgs=[1.,4.5];colors=['#2471a3','#c0392b'];bones=[];cursors=[]
    for ax,scale,color in zip(axes3,cfgs,colors):
        j=traces[scale]['joints'];bounds=[(j[:,:,k].min()-.15,j[:,:,k].max()+.15) for k in (0,2,1)]
        ax.set_xlim(*bounds[0]);ax.set_ylim(*bounds[1]);ax.set_zlim(*bounds[2]);ax.set_xlabel('X (m)');ax.set_ylabel('Z (m)');ax.set_zlabel('Y (m)');ax.view_init(elev=12,azim=-70)
        ax.set_title(f'Arm C EMA, CFG {scale:g} — {row["category"]}')
        lines=[ax.plot([],[],[],color='#303030',lw=2,marker='o',markersize=2)[0] for _ in EDGES];bones.append(lines)
    t=traces[1.]['time'];ax_disp=axes[0].twinx()
    for scale,color,style in [(1.,colors[0],'-'),(4.5,colors[1],'--')]:
        tr=traces[scale];axes[0].plot(t,tr['height_mm'].mean(1),color=color,ls=style,label=f'CFG {scale:g} clearance');
        ax_disp.plot(t,tr['pad_disp_cm'].mean(1),color=color,ls=style,alpha=.75,label=f'CFG {scale:g} PAD displacement')
        for key,c in [('ground','#4c78a8'),('stick','#54a24b'),('slide','#e45756'),('air','#999999')]:
            axes[1].plot(t,tr[key],color=c,ls=style,lw=1.2,label=f'{key}, CFG {scale:g}')
    axes[0].axhline(0,color='#444444',lw=.7);axes[0].set_ylabel('Clearance (mm)');ax_disp.set_ylabel('PAD displacement (cm)');axes[0].legend(ncol=2,fontsize=8,loc='upper left');ax_disp.legend(ncol=2,fontsize=8,loc='upper right');axes[0].grid(alpha=.2)
    axes[1].set_ylim(-.02,1.02);axes[1].set_ylabel('B6 posterior');axes[1].set_xlabel('Time within generated clip (s)');axes[1].legend(ncol=4,fontsize=7);axes[1].grid(alpha=.2)
    for ax in axes:cursors.append(ax.axvline(0,color='#222222',lw=1))
    fig.suptitle(f'{name}: same caption and duration; free generations are not phase aligned to a reference')
    def update(frame):
        for scale,lines in zip(cfgs,bones):
            q=traces[scale]['joints'][frame]
            for ln,(u,v) in zip(lines,EDGES):ln.set_data([q[u,0],q[v,0]],[q[u,2],q[v,2]]);ln.set_3d_properties([q[u,1],q[v,1]])
        for c in cursors:c.set_xdata([t[frame],t[frame]])
        return [ln for group in bones for ln in group]+cursors
    anim=FuncAnimation(fig,update,frames=range(0,len(t),2),interval=125,blit=False)
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/f'armC_CFG1_vs_CFG4.5_{name}.gif';anim.save(path,writer=PillowWriter(fps=8),dpi=70);plt.close(fig)
    return path

def main():
    torch.set_num_threads(4);device='cuda:0'
    if not torch.cuda.is_available():raise RuntimeError('B6 visualization requires the project CUDA environment')
    torch.cuda.set_device(device);sys.path.extend([FATCAT,TEACHER])
    from original_raw_B6_source.inference import load_model
    spec=importlib.util.spec_from_file_location('cfg_guidance_visual_ui',UI_PATH);ui=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ui;spec.loader.exec_module(ui)
    b6=load_model(device,checkpoint=B6_PATH).eval();b6.requires_grad_(False);cfg=ui.Config(name='cfg_guidance_visuals',arm='unrestricted')
    rows=sorted(json.loads(PANEL.read_text())['items'],key=lambda r:int(r['panel_index']))
    selected=[('walking',49),('stationary',160),('running_circle_turn',15),
              ('leaping_turn',208),('ballet_pivot',63),('shuffle_step',197)]
    result=[]
    for name,panel_index in selected:
        row=next(r for r in rows if int(r['panel_index'])==panel_index)
        traces={s:trace(get_motion('C_VLB_physics',s,panel_index),b6,ui,cfg,panel_index) for s in (1.,4.5)}
        path=render(name,row,traces)
        result.append({'panel_index':panel_index,'motion_id':row['motion_id'],'category':row['category'],'caption':row['caption'],
                       'b6_sliding_probability_cfg1':float(traces[1.]['slide'].mean()),
                       'b6_sliding_probability_cfg4.5':float(traces[4.5]['slide'].mean()),'file':str(path.relative_to(ROOT))})
        print('rendered',path,flush=True)
    (OUT/'cfg_comparison_animation_manifest.json').write_text(json.dumps({'device':torch.cuda.get_device_name(0),'cfg_scales':[1.,4.5],'model':'C_VLB_physics EMA','animation_fps':8,'render_dpi':70,'frame_stride':2,'animations':result,'alignment_note':'same source caption and duration; generated clips are not assumed to share framewise temporal correspondence. The shuffle and pivot examples are caption-selected qualitative controls; B6 sliding probability is not proof that the motion is physically valid.'},indent=2)+'\n')

if __name__=='__main__':main()
