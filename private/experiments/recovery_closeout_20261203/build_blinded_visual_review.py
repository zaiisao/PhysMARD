#!/usr/bin/env python3
"""Make a caption-selected blinded panel from saved 256-panel arrays."""
import csv, hashlib, json, random, re, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

SRC=Path('/tmp/physmard_validation_source_20261203');sys.path.insert(0,str(SRC))
from utils.motion_process import recover_from_ric, t2m_kinematic_chain
REPO=Path('/home/sogang/jaehoon/MARDM')
PRIVATE=REPO/'private/experiments/recovery_closeout_20261203'
ROOT=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets')
PANEL=PRIVATE/'dev_panel_256.json'
OUT=ROOT/'blinded_motion_review'
ZIP=ROOT/'PHYSMARD_BLINDED_MOTION_REVIEW.zip'
ARMS=['xstart_48k_ema','z0u_A_control','z0u_B_r0.1','z0u_C_r0.3','z0u_D_r1.0']
ARM_NAMES=['Original 48k EMA','A augmented no physics','B weak physics r0.1','C intermediate physics r0.3','D strong physics r1.0']
LABELS=['Generated A','Generated B','Generated C','Generated D','Generated E']
SELECTION_SEED=20261204; BLIND_SEED=241208

def pick(rows, category, patterns, used_ids):
    candidates=[r for r in rows if r['category']==category and r['motion_id'] not in used_ids]
    if not candidates: raise RuntimeError(f'No unused candidate for {category}')
    for pat in patterns:
        for r in candidates:
            if re.search(pat,r['caption'],re.I): return r
    return candidates[0]

def choose(rows):
    selected=[]; used=set()
    def add(cat,pats):
        r=pick(rows,cat,pats,used);selected.append(r);used.add(r['motion_id'])
    for pats in [(r'walks? casually',r'walks? forward'),(r'treadmill',r'walks? slowly'),(r'walks? in a circle',r'walks? around')]:add('walking',pats)
    for pats in [(r'jogg\w* on the spot',r'jogg\w* in place'),(r'runs? forwards? quickly',r'runs? forward'),(r'runs? sideways',r'runs? around')]:add('running',pats)
    for pats in [(r'knees high',r'jumps? up'),(r'jumps? forward',r'leaps?'),(r'flips? backwards|spinning twist',r'jumps?')]:add('jumping',pats)
    for pats in [(r'salsa',r'waltz'),(r'ballet',r'dance\w*')]:add('dancing',pats)
    for pats in [(r'balancing.*one leg|foot.*behind.*kick',r'kicks? .*air'),(r'kicks? (?:each leg|his left leg|her left leg)',r'kicks?')]:add('deliberate_foot_lift',pats)
    for pats in [(r'stands? still.*shuffles?',r'shuffles?'),(r'stands? still',r'person standing')]:add('stationary',pats)
    sliding=[r for r in rows if r['motion_id'] not in used and re.search(r'\b(slid\w*|skid\w*|skat\w*)\b',r['caption'],re.I)]
    if sliding:
        selected.append(sliding[0]);used.add(sliding[0]['motion_id'])
    else:
        # No explicit slide/skate caption exists in this panel: use a distinct shuffle.
        r=pick(rows,'other',[r'quick shuffle|shuffl\w*'],used);selected.append(r);used.add(r['motion_id'])
    if len(selected)!=16: raise RuntimeError(f'Expected 16, got {len(selected)}')
    return selected

def load_arrays():
    mean=np.load(SRC/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    std=np.load(SRC/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    ref=np.load(ROOT/'dev_generated/validation_reference_panel_256.npz')
    zs=[ref]+[np.load(ROOT/'dev_generated'/a/'generated_dev_panel_256.npz') for a in ARMS]
    all_j=[]; lengths=[]
    for z in zs:
        norm=z['normalized_motions'].astype(np.float32)
        phys=norm*std[None,None,:]+mean[None,None,:]
        j=recover_from_ric(torch.from_numpy(phys),22).numpy()
        all_j.append(j);lengths.append(z['lengths'].astype(int))
    return all_j,lengths

def draw_clip(row, panel_ix, all_j, lengths, labels, blind_order, outpath):
    # order is recorded reference then shuffled generated arms; no alteration to trajectories.
    order=[0]+[1+i for i in blind_order]
    joints=[all_j[i][panel_ix] for i in order]
    lens=[int(lengths[i][panel_ix]) for i in order];n=max(lens)
    cat=row['category']
    xyz=np.concatenate([j[:L] for j,L in zip(joints,lens)],axis=0)
    xlim=(float(xyz[:,:,0].min()-.12),float(xyz[:,:,0].max()+.12))
    zlim=(float(xyz[:,:,2].min()-.12),float(xyz[:,:,2].max()+.12))
    ylim=(float(min(0,xyz[:,:,1].min()-.08)),float(max(.35,xyz[:,:,1].max()+.12)))
    fig=plt.figure(figsize=(18,10),facecolor='#f5f5f3')
    axes=[fig.add_subplot(2,3,i+1,projection='3d') for i in range(6)]
    names=['Recorded reference']+labels
    colors=['#333333','#2266aa','#269653','#d28b16','#8054aa','#b5413b']
    lines=[];feet=[]
    gx=np.arange(np.floor(xlim[0]/.25)*.25,xlim[1]+.25,.25)
    gz=np.arange(np.floor(zlim[0]/.25)*.25,zlim[1]+.25,.25)
    for m,ax in enumerate(axes):
        ax.set_facecolor('#f5f5f3');ax.set_title(names[m],fontsize=17,pad=1,color='#222222')
        ax.set_xlim(xlim);ax.set_ylim(zlim);ax.set_zlim(ylim)
        if hasattr(ax,'set_box_aspect'):ax.set_box_aspect((xlim[1]-xlim[0],zlim[1]-zlim[0],ylim[1]-ylim[0]))
        ax.view_init(elev=19,azim=-66);ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
        # Ground grid in world Y=0 (displayed as the vertical z coordinate here).
        for x in gx:ax.plot([x,x],[zlim[0],zlim[1]],[0,0],color='#c9cbc8',lw=.5,alpha=.8)
        for z in gz:ax.plot([xlim[0],xlim[1]],[z,z],[0,0],color='#c9cbc8',lw=.5,alpha=.8)
        ax.plot([xlim[0],xlim[1]],[zlim[0],zlim[0]],[0,0],color='#666666',lw=1.2)
        ml=[]
        for chain in t2m_kinematic_chain:
            ln,=ax.plot([],[],[],color=colors[m],lw=3.2,solid_capstyle='round',alpha=.98)
            ml.append(ln)
        lines.append(ml)
        feet.append(ax.scatter([],[],[],s=55,c='#e03030',depthshade=False,edgecolors='white',linewidths=.5))
    fig.suptitle(row['caption'],fontsize=20,fontweight='bold',y=.98,color='#171717')
    fig.text(.5,.942,f"{cat.replace('_',' ').title()}  |  synchronized 20 fps  |  reference identified; generated identities blinded",ha='center',fontsize=11,color='#555555')
    fig.subplots_adjust(top=.91,wspace=.025,hspace=.035,left=.015,right=.985,bottom=.02)
    def update(frame):
        q=min(frame,n-1)
        for m in range(6):
            p=joints[m][min(q,lens[m]-1)]
            for ln,chain in zip(lines[m],t2m_kinematic_chain):
                pp=p[chain];ln.set_data(pp[:,0],pp[:,2]);ln.set_3d_properties(pp[:,1])
            pp=p[[7,10,8,11]];feet[m]._offsets3d=(pp[:,0],pp[:,2],pp[:,1])
        return sum(lines,[])+feet
    ani=FuncAnimation(fig,update,frames=n,interval=50,blit=False)
    ani.save(outpath,writer=FFMpegWriter(fps=20,codec='libx264',bitrate=4500,extra_args=['-pix_fmt','yuv420p']))
    plt.close(fig)

def main():
    panel=json.loads(PANEL.read_text());rows=panel['items'];chosen=choose(rows)
    if OUT.exists():shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    all_j,lengths=load_arrays();rng=random.Random(BLIND_SEED)
    public=[];answer=[]
    for k,row in enumerate(chosen,1):
        order=list(range(5));rng.shuffle(order)
        clip=f'clip_{k:02d}.mp4'
        draw_clip(row,row['panel_index'],all_j,lengths,LABELS,order,OUT/clip)
        public.append({'clip_id':f'{k:02d}','file':clip,'panel_index':row['panel_index'],'category':row['category'],'caption':row['caption'],'motion_id':row['motion_id'],'reference_label':'Recorded reference'})
        answer.append({'clip_id':f'{k:02d}','file':clip,'mapping':{LABELS[j]:ARM_NAMES[arm] for j,arm in enumerate(order)}})
    manifest={'panel_sha256':hashlib.sha256(PANEL.read_bytes()).hexdigest(),'selection':'caption/category rules fixed in script; no generated outputs or metrics inspected for representative selection','selection_seed':SELECTION_SEED,'blinding_seed':BLIND_SEED,'fps':20,'layout':'2x3 synchronized; recorded reference identified; generated systems independently permuted by clip','motion_alterations':'none: no smoothing, snapping, repositioning, or correction','clips':public}
    (OUT/'clip_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    with (OUT/'review_sheet.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['clip_id','caption','category','generated_label','caption_correctness_1to5','naturalness_1to5','foot_contact_stability_1to5','legitimate_foot_lift_1to5','overall_preference_1to5','short_comment'])
        for item in public:
            for lab in LABELS:w.writerow([item['clip_id'],item['caption'],item['category'],lab,'','','','','',''])
    with (OUT/'ANSWER_KEY_DO_NOT_OPEN_UNTIL_REVIEW_COMPLETE.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['clip_id','file','mapping']);w.writeheader()
        for row in answer:w.writerow({'clip_id':row['clip_id'],'file':row['file'],'mapping':json.dumps(row['mapping'],ensure_ascii=False)})
    readme='''# Blinded PhysMARD motion review\n\nOpen `clip_01.mp4` through `clip_16.mp4` in order. Each is a synchronized six-panel comparison: the recorded validation reference is labeled; five generated motions have clip-specific anonymous labels. The same label can refer to a different model in another clip. Keep `ANSWER_KEY_DO_NOT_OPEN_UNTIL_REVIEW_COMPLETE.csv` closed until scoring is complete.\n\nThe 16 examples were chosen from the frozen validation manifest using caption/category rules before inspecting generated motions or model metrics. Each video uses the saved motions, a fixed world camera and scale, a visible Y=0 floor grid, and synchronized 20 fps playback. No motion was smoothed, snapped, repositioned, or corrected. Red markers show ankle/toe joints to make foot motion easier to see.\n\nUse `review_sheet.csv` to rate each anonymous generated candidate from 1 (poor) to 5 (excellent) for caption correctness, naturalness, foot-contact stability, legitimate foot lift, and overall preference. Use the comment field for brief qualitative notes. The reference is shown for comparison and is not an anonymous candidate.\n\nThis is a small development-only human review, not a test-set evaluation.\n'''
    (OUT/'README.md').write_text(readme)
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):z.write(p,p.name)
    with zipfile.ZipFile(ZIP) as z:
        bad=z.testzip()
        if bad:raise RuntimeError(f'ZIP validation failed: {bad}')
    print(json.dumps({'zip':str(ZIP),'clips':len(public),'selection':public},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
