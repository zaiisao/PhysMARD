#!/usr/bin/env python3
"""Render fixed-seed GT/MARDM/ACMDM side-by-side HumanML3D motion GIFs."""
import json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from utils.motion_process import recover_from_ric
OUT=ROOT/'research/acmdm_foundation_evaluation'
PANEL=json.loads((OUT/'manifests/screening_panel_128.json').read_text())['items']
REF=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/final256/reference_conditions/seed0/recorded_256.npz')
MARDM=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/final256/original_pretrained_seed712046/generations/original_pretrained_ema_mardm_256.npz')
ACMDM=OUT/'artifacts/generated/acmdm_s/ACMDM_S_cfg3_seed712046.npz'
EM=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'); ES=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
EDGES=[(0,2),(2,5),(5,8),(8,11),(0,1),(1,4),(4,7),(7,10),(0,3),(3,6),(6,9),(9,12),(12,15),(9,14),(14,17),(17,19),(19,21),(9,13),(13,16),(16,18),(18,20)]
COLORS=['#c84d4d']*4+['#3b72b4']*4+['#555555']*5+['#555555']*4+['#555555']*4

def recover(feat):
    x=torch.as_tensor(feat*ES+EM,dtype=torch.float32)
    with torch.no_grad(): return recover_from_ric(x[None],22)[0].numpy()

def draw_motion(path,title,seqs,caption):
    n=min(len(x) for x in seqs.values()); names=list(seqs)
    allx=np.concatenate([seqs[k][:n].reshape(-1,3) for k in names])
    # Plot X/Z on the floor plane and Y vertically, with shared bounds.
    lo=allx.min(0);hi=allx.max(0);center=(lo+hi)/2;rad=max(float((hi-lo).max()/2),.35)*1.08
    fig=plt.figure(figsize=(12,4.6),facecolor='white');axes=[fig.add_subplot(1,3,i+1,projection='3d') for i in range(3)]
    for ax,name in zip(axes,names):
        ax.set_title(name,fontsize=11)
        ax.set_xlim(center[0]-rad,center[0]+rad);ax.set_ylim(center[2]-rad,center[2]+rad);ax.set_zlim(max(0,lo[1]-.1),hi[1]+.1)
        ax.set_xlabel('X m');ax.set_ylabel('Z m');ax.set_zlabel('Y m');ax.view_init(elev=13,azim=-70);ax.set_box_aspect((1,1,1))
    fig.suptitle(caption,fontsize=10); artists=[]
    def update(t):
        for a in artists:a.remove()
        artists.clear()
        for ax,name in zip(axes,names):
            p=seqs[name][t]
            for i,(u,v) in enumerate(EDGES):
                artists.extend(ax.plot([p[u,0],p[v,0]],[p[u,2],p[v,2]],[p[u,1],p[v,1]],lw=2.2,color=COLORS[i]))
            artists.append(ax.scatter(p[:,0],p[:,2],p[:,1],s=8,c='#262626',depthshade=False))
        fig.suptitle(f'{caption} — frame {t+1}/{n}',fontsize=10)
        return artists
    ani=FuncAnimation(fig,update,frames=n,interval=50,blit=False)
    ani.save(path,writer=PillowWriter(fps=20),dpi=72);plt.close(fig)

def main():
    ref=np.load(REF,allow_pickle=False);mg=np.load(MARDM,allow_pickle=False);ac=np.load(ACMDM,allow_pickle=False)
    xyz=ac['joints'];lengths=ac['lengths'];categories=['stationary','walking','dancing','jumping'];made=[]
    dest=OUT/'figures'/'representative_motions';dest.mkdir(parents=True,exist_ok=True)
    for category in categories:
        i=next(i for i,r in enumerate(PANEL) if r['category']==category)
        r=PANEL[i];L=int(lengths[i]);seqs={'Recorded HumanML3D':recover(ref['normalized_motions'][i,:L]),'Original MARDM EMA':recover(mg['normalized_motions'][i,:L]),'ACMDM-S EMA CFG 3':xyz[i,:L]}
        name=f'{category}_{r["motion_id"]}_seed712046.gif';draw_motion(dest/name,r['caption'],seqs,r['caption'])
        made.append({'file':str((dest/name).relative_to(ROOT)),'panel_index':i,'motion_id':r['motion_id'],'motion_key':r['motion_key'],'category':category,'caption':r['caption'],'seed':712046,'cfg':3,'frames':L,'models':list(seqs)})
        print(name,flush=True)
    (OUT/'manifests/representative_motions.json').write_text(json.dumps({'coordinate_note':'MARDM and GT recovered through evaluation-normalized HumanML3D 67D features; ACMDM raw canonical XYZ; no smoothing, locking, IK or framewise correction. Shared axes per clip.','items':made},indent=2)+'\n')

if __name__=='__main__': main()
