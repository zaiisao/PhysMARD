#!/usr/bin/env python3
"""Re-render the existing blinded validation motions as fixed orthographic views."""
import csv, hashlib, json, math, shutil, subprocess, sys, zipfile
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

SRC=Path('/tmp/physmard_validation_source_20261203')
sys.path.insert(0,str(SRC))
from utils.motion_process import recover_from_ric,t2m_kinematic_chain

REPO=Path('/home/sogang/jaehoon/MARDM')
PRIVATE=REPO/'private/experiments/recovery_closeout_20261203'
ASSETS=PRIVATE/'validation_artifacts'
OUT=ASSETS/'orthographic_blinded_review'
ZIP=ASSETS/'PHYSMARD_BLINDED_MOTION_REVIEW_ORTHOGRAPHIC.zip'
PANEL=PRIVATE/'dev_panel_256.json'
ARMS=['xstart_48k_ema','z0u_A_control','z0u_B_r0.1','z0u_C_r0.3','z0u_D_r1.0']
LABELS=['Generated A','Generated B','Generated C','Generated D','Generated E']
COLORS=['#333333','#2266aa','#269653','#d28b16','#8054aa','#b5413b']
VIEWS={
 'side':('Side view (world X horizontal, Y vertical)',0,1),
 'front':('Front view (world Z horizontal, Y vertical)',2,1),
 'top':('Top-down view (world X horizontal, Z vertical)',0,2),
 'feet_closeup':('Fixed side close-up (world X horizontal, Y vertical)',0,1),
}

def load_saved():
 mean=np.load(SRC/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
 std=np.load(SRC/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
 files=[ASSETS/'validation_reference_panel_256.npz']+[ASSETS/f'{a}.generated_dev_panel_256.npz' for a in ARMS]
 joints=[];lengths=[]
 for f in files:
  z=np.load(f);physical=z['normalized_motions'].astype(np.float32)*std[None,None,:]+mean[None,None,:]
  joints.append(recover_from_ric(torch.from_numpy(physical),22).numpy());lengths.append(z['lengths'].astype(int))
 return joints,lengths

def inferred_support_points(joints,geometry):
 """Apply fixed anatomical mean geometry to ankle/toe joints; points are proxies."""
 # joints [T,22,3]; geometry [2,3,2] in foot-length coordinates.
 out=np.zeros((2,len(joints),3,3),dtype=np.float32)
 for side,(ankle_i,toe_i) in enumerate(((7,10),(8,11))):
  ankle=joints[:,ankle_i,:];toe=joints[:,toe_i,:];delta=toe-ankle
  length=np.linalg.norm(delta,axis=-1,keepdims=True).clip(1e-6)
  forward=delta/length
  up=np.zeros_like(forward);up[:,1]=1
  up=up-(up*forward).sum(-1,keepdims=True)*forward
  up=up/np.linalg.norm(up,axis=-1,keepdims=True).clip(1e-6)
  for k,(along,height) in enumerate(geometry[side]):
   out[side,:,k]=ankle+length*(along*forward+height*up)
 return out

def draw_one(row,index,all_j,lengths,geom,labels,order,view_key,speed,outpath):
 # Display axes are direct world-coordinate projections, with no 3D camera rotation.
 axis_title,horiz,vert=VIEWS[view_key]
 ids=[0]+[1+i for i in order]
 seq=[all_j[k][index] for k in ids]
 lens=[int(lengths[k][index]) for k in ids]
 n=max(lens);supports=[inferred_support_points(x[:L],geom) for x,L in zip(seq,lens)]
 allp=np.concatenate([x[:L].reshape(-1,3) for x,L in zip(seq,lens)])
 feet_all=np.concatenate([np.concatenate((x[:L,[7,10,8,11],:],s.reshape(L,-1,3)),axis=1).reshape(-1,3)
                          for x,s,L in zip(seq,supports,lens)])
 lo=np.minimum(allp.min(0),0);hi=allp.max(0)
 # Main views use a common panel-wide scale. Close-ups remain world-fixed and
 # zoom the lower-leg height while fitting the entire clip's foot travel.
 if view_key=='top':
  xlim=(float(lo[0]-.15),float(hi[0]+.15));ylim=(float(lo[2]-.15),float(hi[2]+.15))
 elif view_key=='front':
  xlim=(float(lo[2]-.15),float(hi[2]+.15));ylim=(float(lo[1]-.06),float(max(.95,hi[1]+.12)))
 elif view_key=='feet_closeup':
  xlim=(float(feet_all[:,0].min()-.10),float(feet_all[:,0].max()+.10))
  ylim=(float(min(0,feet_all[:,1].min()-.02)),float(max(.48,feet_all[:,1].max()+.04)))
 else:
  xlim=(float(lo[0]-.15),float(hi[0]+.15));ylim=(float(lo[1]-.08),float(max(1.8,hi[1]+.12)))
 fig,axs=plt.subplots(2,3,figsize=(18,11),facecolor='#f7f7f5',sharex=True,sharey=True)
 axs=axs.ravel();names=['Recorded reference']+labels
 side_colors=['#00a5a8','#e36a22'];markers=['s','D','^'];lines=[];joint_markers=[];support_art=[]
 for m,ax in enumerate(axs):
  ax.set_facecolor('#f7f7f5');ax.set_xlim(*xlim);ax.set_ylim(*ylim);ax.set_aspect('equal',adjustable='box')
  ax.set_title(names[m],fontsize=14,pad=5)
  ax.set_xlabel(('World X (m)' if horiz==0 else 'World Z (m)'),fontsize=10)
  ax.set_ylabel(('World Y (m)' if vert==1 else 'World Z (m)'),fontsize=10)
  # Identical stationary world grid and axes limits in all six synchronized panels.
  if vert==1:
   gx=np.arange(math.floor(xlim[0]/.1)*.1,xlim[1]+.1,.1)
   for x in gx:ax.axvline(x,color='#e0e2df',lw=.55,zorder=0)
   ax.axhline(0,color='#555555',lw=1.6,zorder=1)
   if horiz==0:ax.text(xlim[0]+.01,.006,'GROUND Y=0',fontsize=8,color='#444444',va='bottom')
  else:
   gx=np.arange(math.floor(xlim[0]/.25)*.25,xlim[1]+.25,.25)
   gy=np.arange(math.floor(ylim[0]/.25)*.25,ylim[1]+.25,.25)
   for x in gx:ax.axvline(x,color='#e0e2df',lw=.55,zorder=0)
   for y in gy:ax.axhline(y,color='#e0e2df',lw=.55,zorder=0)
  lm=[]
  for chain in t2m_kinematic_chain:
   ln,=ax.plot([],[],color=COLORS[m],lw=2.8 if view_key=='feet_closeup' else 2.0,
               solid_capstyle='round',zorder=3);lm.append(ln)
  lines.append(lm)
  joint_markers.append(ax.scatter([],[],s=48 if view_key=='feet_closeup' else 34,marker='o',
      facecolor=COLORS[m],edgecolor='white',linewidth=.7,zorder=6))
  group=[]
  for side in range(2):
   for k in range(3):
    group.append(ax.scatter([],[],s=48 if view_key=='feet_closeup' else 28,marker=markers[k],
       facecolor=side_colors[side],edgecolor='#263238',linewidth=.7,zorder=7))
  support_art.append(group)
 fig.suptitle(f"{row['caption']}\n{axis_title} | synchronized playback; fixed world coordinates",fontsize=17,fontweight='bold',y=.975)
 legend=[plt.Line2D([0],[0],marker=markers[k],linestyle='None',markerfacecolor='#999999',markeredgecolor='#333333',label=['Inferred heel','Inferred forefoot pad','Inferred toe-tip'][k]) for k in range(3)]
 legend += [plt.Line2D([0],[0],marker='o',linestyle='None',markerfacecolor='white',markeredgecolor='#333333',label='Recovered ankle/toe skeleton joints'),
           plt.Line2D([0],[0],marker='s',linestyle='None',markerfacecolor=side_colors[0],label='Left foot landmarks'),
           plt.Line2D([0],[0],marker='s',linestyle='None',markerfacecolor=side_colors[1],label='Right foot landmarks')]
 fig.legend(handles=legend,loc='lower center',ncol=5,frameon=False,fontsize=10,bbox_to_anchor=(.5,.012))
 fig.subplots_adjust(left=.07,right=.98,top=.89,bottom=.10,wspace=.16,hspace=.22)
 def xy(p):return p[...,horiz],p[...,vert]
 def update(frame):
  q=min(frame,n-1)
  for m in range(6):
   p=seq[m][min(q,lens[m]-1)]
   for ln,chain in zip(lines[m],t2m_kinematic_chain):
    pts=p[chain];xx,yy=xy(pts);ln.set_data(xx,yy)
   recorded=p[[7,10,8,11]];xx,yy=xy(recorded);joint_markers[m].set_offsets(np.c_[xx,yy])
   k=0
   for side in range(2):
    for point in range(3):
     pp=supports[m][side,min(q,lens[m]-1),point];xx,yy=xy(pp)
     support_art[m][k].set_offsets([[xx,yy]]);k+=1
  return sum(lines,[])+joint_markers+sum(support_art,[])
 ani=FuncAnimation(fig,update,frames=n,interval=50,blit=False)
 ani.save(outpath,writer=FFMpegWriter(fps=20,codec='libx264',bitrate=4200,extra_args=['-pix_fmt','yuv420p']))
 plt.close(fig)

def main():
 panel=json.loads(PANEL.read_text());rows=panel['items']
 # Focus the revised package on two existing examples in each requested priority class.
 selected_ids={'01','03','04','05','07','08'}
 old=ASSETS/'PHYSMARD_BLINDED_MOTION_REVIEW.zip'
 with zipfile.ZipFile(old) as z:
  z.extract('clip_manifest.json',ASSETS/'_old_blinded_manifest')
  z.extract('review_sheet.csv',ASSETS/'_old_blinded_manifest')
  z.extract('ANSWER_KEY_DO_NOT_OPEN_UNTIL_REVIEW_COMPLETE.csv',ASSETS/'_old_blinded_manifest')
  z.extract('README.md',ASSETS/'_old_blinded_manifest')
 prev=json.loads((ASSETS/'_old_blinded_manifest/clip_manifest.json').read_text())
 ans=list(csv.DictReader((ASSETS/'_old_blinded_manifest/ANSWER_KEY_DO_NOT_OPEN_UNTIL_REVIEW_COMPLETE.csv').open()))
 answer={r['clip_id']:json.loads(r['mapping']) for r in ans}
 # Population mean anatomy points are visual inference proxies, not landmarks in the RIC array.
 gj=json.loads((REPO/'models/foot_contact/source/support_geometry.json').read_text())['geometry']
 geom=np.asarray([gj['left']['mean'],gj['right']['mean']],dtype=np.float32).reshape(2,3,2)
 all_j,lengths=load_saved()
 if OUT.exists():shutil.rmtree(OUT)
 OUT.mkdir(parents=True,exist_ok=True)
 public=[]
 for c in prev['clips']:
  if c['clip_id'] not in selected_ids:continue
  row=rows[int(c['panel_index'])]
  label_to_arm={'Original 48k EMA':ARMS[0],'A augmented no physics':ARMS[1],
    'B weak physics r0.1':ARMS[2],'C intermediate physics r0.3':ARMS[3],
    'D strong physics r1.0':ARMS[4]}
  # Reuse the exact per-clip label-to-model mapping from the original answer key.
  order=[ARMS.index(label_to_arm[answer[c['clip_id']][lab]]) for lab in LABELS]
  views=[]
  for v in VIEWS:
   files=[]
   normal=f"clip_{int(c['clip_id']):02d}_{v}_normal.mp4"
   half=f"clip_{int(c['clip_id']):02d}_{v}_half_speed.mp4"
   normal_path=OUT/normal
   if not normal_path.exists() or normal_path.stat().st_size<1000:
    normal_path.unlink(missing_ok=True)
    draw_one(row,int(c['panel_index']),all_j,lengths,geom,LABELS,order,v,1,normal_path)
   half_path=OUT/half
   if not half_path.exists() or half_path.stat().st_size<1000:
    half_path.unlink(missing_ok=True)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(normal_path),'-vf','setpts=2*PTS','-vsync','vfr',
      '-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','19',str(half_path)],check=True)
   files.extend([normal,half])
   views.append({'view':v,'normal_speed':files[0],'half_speed':files[1]})
  public.append({'clip_id':c['clip_id'],'panel_index':c['panel_index'],'motion_id':c['motion_id'],
    'category':c['category'],'caption':c['caption'],'reference_label':'Recorded reference',
    'views':views,'answer_key_preserved_from':'original blinded package'})
 # Preserve the exact answer-key rows, unchanged, and retain original review sheet.
 shutil.copy2(ASSETS/'_old_blinded_manifest/ANSWER_KEY_DO_NOT_OPEN_UNTIL_REVIEW_COMPLETE.csv',OUT/'ANSWER_KEY_DO_NOT_OPEN_UNTIL_REVIEW_COMPLETE.csv')
 with (ASSETS/'_old_blinded_manifest/review_sheet.csv').open(newline='') as src, (OUT/'review_sheet.csv').open('w',newline='') as dst:
  reader=csv.DictReader(src);writer=csv.DictWriter(dst,fieldnames=reader.fieldnames);writer.writeheader()
  for item in reader:
   if item['clip_id'] in selected_ids:writer.writerow(item)
 manifest={'source_package_sha256':hashlib.sha256(old.read_bytes()).hexdigest(),
   'panel_sha256':prev['panel_sha256'],'Y_up_coordinate_system':True,
   'renderer_camera':'direct orthographic world-coordinate 2D projections; no Euler angles or perspective camera',
   'panel_layout':'six separate synchronized panels per video (reference plus five generated candidates); shared limits and scale in world coordinates; no display offsets',
   'example_subset':'six existing examples, two each from walking, running and jumping; original clip IDs 01,03,04,05,07,08 selected before rerendering',
   'views':{'side':'world X horizontal, Y vertical, looking along world Z','front':'world Z horizontal, Y vertical, looking along world X','top':'world X horizontal, world Z vertical, looking down world Y','feet_closeup':'world X/Y side projection with fixed static bounds containing the complete clip foot trajectory'},
   'ground':'Y=0; static world grid, fixed limits; no camera tracking or trajectory adjustment',
   'speed':'normal 20 fps and half-speed 10 fps nominal; all source frames retained with doubled timestamps and no interpolation; duration is approximately doubled, with the final-frame interval causing a sub-1% endpoint difference',
   'landmarks':'circle markers are recovered HumanML3D ankle/toe skeleton joints. Square/diamond/triangle marks are inferred heel/pad/tip proxies from per-side SMPL population-mean support geometry applied to each ankle-to-toe frame. These are not recorded mesh points or new teacher predictions.',
   'motion_changes':'none; saved arrays only, no smoothing, snapping, repositioning, regeneration or evaluation',
   'clips':public}
 (OUT/'orthographic_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
 (OUT/'README.md').write_text('''# PhysMARD blinded orthographic motion review\n\nThis focused rerender contains six existing examples: two walking, two running, and two jumping motions. Each example has four fixed axis-aligned orthographic views (side, front, top-down, and lower-leg side close-up), each at normal and half speed. Each video shows six synchronized panels: the recorded reference plus five anonymous generated candidates. The skeletons occupy separate panels instead of being drawn on top of one another. Every panel uses identical fixed world-coordinate limits and scale; no model is shifted for display.\n\nNormal files use 20 fps. Half-speed files retain all source frames, double timestamps, and add no interpolated motion; they play at 10 fps nominal and approximately twice the duration. The original candidate labels and separate answer-key mapping are preserved unchanged.\n\nHumanML3D is Y-up. Views are direct world-coordinate projections, not 3D camera rotations: side is X/Y looking along Z; front is Z/Y looking along X; top is X/Z looking along Y. Ground is Y=0. The grid and camera bounds are stationary in world coordinates. The close-up uses fixed limits that contain the complete foot trajectory across all six motions rather than following a foot.\n\nCircle points indicate recovered ankle/toe skeleton joints. Square, diamond, and triangle markers indicate inferred heel, forefoot-pad, and toe-tip support landmarks from the saved per-side SMPL population-mean geometry applied to the ankle-to-toe frame. These are inferred proxies, not observed mesh vertices or new teacher predictions. Teal and orange distinguish left and right foot landmarks. No motion was changed, regenerated, smoothed, snapped, repositioned, or evaluated.\n\nUse `review_sheet.csv` to rate the five generated candidates. Keep `ANSWER_KEY_DO_NOT_OPEN_UNTIL_REVIEW_COMPLETE.csv` closed until scoring is complete.\n''')
 with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED) as z:
  for f in sorted(OUT.iterdir()):z.write(f,f.name)
 with zipfile.ZipFile(ZIP) as z:
  bad=z.testzip()
  if bad:raise RuntimeError(bad)
 print(json.dumps({'zip':str(ZIP),'clips':len(public),'videos':len([f for f in OUT.glob('*.mp4')]),'bytes':ZIP.stat().st_size},indent=2))

if __name__=='__main__':main()
