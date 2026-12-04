#!/usr/bin/env python3
"""Render deterministic synchronized fixed-camera clips from saved dev arrays."""
import json, os, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
SRC=Path('/tmp/physmard_validation_source_20261203');sys.path.insert(0,str(SRC));os.chdir(SRC)
from utils.motion_process import recover_from_ric, t2m_kinematic_chain
DATA=Path('/disk4/jaehoon/HumanML3D')
ROOT=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets')
OUT=ROOT/'visual_review'
ARMS=['xstart_48k_ema','z0u_A_control','z0u_B_r0.1','z0u_C_r0.3','z0u_D_r1.0']
NAMES=['48k EMA','A control','B r0.1','C r0.3','D r1.0','Recorded validation motion']
COLORS=['#2673b8','#3a9d5d','#d99427','#8158aa','#c84b46','#555555']

def load_all():
    em=np.load(SRC/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    es=np.load(SRC/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    files=[ROOT/'dev_generated'/'validation_reference_panel_256.npz']+[ROOT/'dev_generated'/a/'generated_dev_panel_256.npz' for a in ARMS]
    values=[]
    for p in files:
        z=np.load(p); norm=z['normalized_motions'].astype(np.float32)
        phys=norm*es[None,None,:]+em[None,None,:]
        j=recover_from_ric(torch.from_numpy(phys),22).numpy()
        values.append((j,z['lengths'].astype(int)))
    return values

def render_one(values, rows, panel_ix, category, out):
    ids=[r['panel_index'] for r in rows]
    all_j=[v[0][panel_ix] for v in values]
    lengths=[int(v[1][panel_ix]) for v in values]
    n=max(lengths)
    xyz=np.concatenate([j[:L] for j,L in zip(all_j,lengths)],axis=0)
    xlim=(float(xyz[:,:,0].min()-.12),float(xyz[:,:,0].max()+.12))
    zlim=(float(xyz[:,:,2].min()-.12),float(xyz[:,:,2].max()+.12))
    ylim=(float(min(0,xyz[:,:,1].min()-.08)),float(max(.35,xyz[:,:,1].max()+.12)))
    fig=plt.figure(figsize=(16,7.4),facecolor='white')
    axes=[fig.add_subplot(2,3,i+1,projection='3d') for i in range(6)]
    chains=t2m_kinematic_chain
    lines=[]; feet=[]
    for m,ax in enumerate(axes):
        ax.set_title(NAMES[m],fontsize=11,pad=2)
        ax.set_xlim(xlim);ax.set_ylim(zlim);ax.set_zlim(ylim)
        if hasattr(ax,'set_box_aspect'):
            ax.set_box_aspect((xlim[1]-xlim[0],zlim[1]-zlim[0],ylim[1]-ylim[0]))
        ax.view_init(elev=20,azim=-64);ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
        # Same world floor plane and camera for all panels.
        ax.plot([xlim[0],xlim[1]],[zlim[0],zlim[0]],[0,0],color='#888888',lw=.6)
        ax.plot([xlim[0],xlim[1]],[zlim[1],zlim[1]],[0,0],color='#aaaaaa',lw=.4)
        ax.plot([xlim[0],xlim[0]],[zlim[0],zlim[1]],[0,0],color='#aaaaaa',lw=.4)
        ax.plot([xlim[1],xlim[1]],[zlim[0],zlim[1]],[0,0],color='#aaaaaa',lw=.4)
        ml=[]
        for chain in chains:
            ln,=ax.plot([],[],[],color=COLORS[m],lw=1.8 if m<5 else 1.5,alpha=.95)
            ml.append(ln)
        lines.append(ml)
        sc=ax.scatter([],[],[],s=14,c=COLORS[m],depthshade=False)
        feet.append(sc)
    caption=rows[0]['caption']
    fig.suptitle(f"{category.replace('_',' ').title()} | panel item {panel_ix} | {caption}\n20 fps; world coordinates; no smoothing or snapping; common fixed camera and Y=0 floor",fontsize=12,y=.98)
    fig.subplots_adjust(top=.88,wspace=.03,hspace=.06)
    def update(frame):
        q=min(frame,n-1)
        for m,ax in enumerate(axes):
            p=all_j[m][min(q,lengths[m]-1)]
            # Plot coordinates as x, z-horizontal, y-vertical.
            for ln,chain in zip(lines[m],chains):
                pp=p[chain]
                ln.set_data(pp[:,0],pp[:,2]);ln.set_3d_properties(pp[:,1])
            idx=[7,10,8,11]
            pp=p[idx];feet[m]._offsets3d=(pp[:,0],pp[:,2],pp[:,1])
        return sum(lines,[])+feet
    ani=FuncAnimation(fig,update,frames=n,interval=50,blit=False)
    ani.save(out,writer=FFMpegWriter(fps=20,codec='libx264',bitrate=3500,extra_args=['-pix_fmt','yuv420p']))
    plt.close(fig)

def main():
    panel=json.loads(Path('/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203/dev_panel_256.json').read_text())
    rows=panel['items']; groups={}
    # Deterministic first manifest entry per selected category; output selection is fixed before scoring.
    for c in ('walking','jumping','deliberate_foot_lift','stationary'):
        row=next(r for r in rows if r['category']==c);groups[c]=row
    values=load_all();OUT.mkdir(parents=True,exist_ok=True)
    manifest={'panel_sha256':__import__('hashlib').sha256(Path('/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203/dev_panel_256.json').read_bytes()).hexdigest(),'selection':'first pre-registered panel item in each requested caption stratum, chosen without generated/reference outcome ranking','fps':20,'fixed_camera':True,'floor_y_m':0,'clips':[]}
    for cat,row in groups.items():
        p=OUT/f'{cat}_panel_{row["panel_index"]}.mp4';render_one(values,[row],row['panel_index'],cat,p)
        manifest['clips'].append({'path':p.name,'panel_index':row['panel_index'],'caption':row['caption'],'category':cat,'motion_id':row['motion_id']})
    (OUT/'visual_review_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    import zipfile
    zp=ROOT/'visual_review_development_panel.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file(): z.write(p,p.name)
    with zipfile.ZipFile(zp) as z:
        if z.testzip() is not None: raise RuntimeError('visual ZIP failed validation')
    print(zp)
if __name__=='__main__':main()
