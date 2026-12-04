#!/usr/bin/env python3
"""Render metric-selected 256-panel penetration failure cases; never mix with blinded representative panel."""
import json,random,shutil,sys,zipfile
from pathlib import Path
import numpy as np
import torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,FFMpegWriter
SRC=Path('/tmp/physmard_validation_source_20261203');sys.path.insert(0,str(SRC))
from utils.motion_process import recover_from_ric,t2m_kinematic_chain
R=Path('/home/sogang/jaehoon/MARDM');P=R/'private/experiments/recovery_closeout_20261203';A=P/'validation_artifacts';OUT=A/'failure_case_review';ZIP=A/'PHYSMARD_FAILURE_CASES.zip'
ARMS=['xstart_48k_ema','z0u_A_control','z0u_B_r0.1','z0u_C_r0.3','z0u_D_r1.0'];NAMES=['Original 48k EMA','A control','B r0.1','C r0.3','D r1.0'];LABELS=['Generated A','Generated B','Generated C','Generated D','Generated E']
def main():
 panel=json.load(open(P/'dev_panel_256.json'))['items'];metrics=json.load(open(A/'dev_physical_results.json'))['results'];by={x['arm']:x for x in metrics};scores={}
 for arm in ARMS:
  rows=by[arm]['per_sequence'];scores[arm]=sorted(rows,key=lambda r:(r['joint_pen_mean_mm'],r['joint_pen_rate']),reverse=True)
 # Select severe cases as union of each model's worst records; deterministic, no visual ranking.
 ids=[]
 for rank in range(3):
  for arm in ARMS:
   i=scores[arm][rank]['index']
   if i not in ids:ids.append(i)
  if len(ids)>=5:break
 ids=ids[:5]
 mean=np.load(SRC/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32);std=np.load(SRC/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
 files=[np.load(A/'validation_reference_panel_256.npz')]+[np.load(A/f'{arm}.generated_dev_panel_256.npz') for arm in ARMS]
 js=[];ls=[]
 for z in files:
  phys=z['normalized_motions'].astype(np.float32)*std[None,None,:]+mean[None,None,:];js.append(recover_from_ric(torch.from_numpy(phys),22).numpy());ls.append(z['lengths'])
 if OUT.exists():shutil.rmtree(OUT)
 OUT.mkdir(parents=True)
 randomizer=random.Random(990211);public=[];key=[]
 for k,i in enumerate(ids,1):
  order=list(range(5));randomizer.shuffle(order);row=panel[i];joints=[js[0][i]]+[js[1+a][i] for a in order];lens=[int(ls[0][i])]+[int(ls[1+a][i]) for a in order];n=max(lens);xyz=np.concatenate([x[:l] for x,l in zip(joints,lens)]);xl=(xyz[:,:,0].min()-.12,xyz[:,:,0].max()+.12);zl=(xyz[:,:,2].min()-.12,xyz[:,:,2].max()+.12);yl=(min(0,xyz[:,:,1].min()-.08),max(.35,xyz[:,:,1].max()+.12))
  fig=plt.figure(figsize=(18,10),facecolor='#f5f5f3');axs=[fig.add_subplot(2,3,m+1,projection='3d') for m in range(6)];colors=['#333333','#2266aa','#269653','#d28b16','#8054aa','#b5413b'];lines=[];feet=[];gx=np.arange(np.floor(xl[0]/.25)*.25,xl[1]+.25,.25);gz=np.arange(np.floor(zl[0]/.25)*.25,zl[1]+.25,.25)
  for m,ax in enumerate(axs):
   ax.set_facecolor('#f5f5f3');ax.set_title(['Recorded reference']+LABELS if m==0 else '',fontsize=17)
   if m>0:ax.set_title(LABELS[m-1],fontsize=17)
   ax.set_xlim(xl);ax.set_ylim(zl);ax.set_zlim(yl);ax.view_init(elev=19,azim=-66);ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
   for x in gx:ax.plot([x,x],[zl[0],zl[1]],[0,0],color='#c9cbc8',lw=.5)
   for z in gz:ax.plot([xl[0],xl[1]],[z,z],[0,0],color='#c9cbc8',lw=.5)
   ml=[]
   for chain in t2m_kinematic_chain:ln,=ax.plot([],[],[],color=colors[m],lw=3.2);ml.append(ln)
   lines.append(ml);feet.append(ax.scatter([],[],[],s=55,c='#e03030',depthshade=False))
  fig.suptitle(row['caption'],fontsize=20,fontweight='bold',y=.98);fig.text(.5,.94,'METRICS-SELECTED FAILURE REVIEW  |  joints below Y=0 ranked by mean depth/rate  |  20 fps',ha='center',fontsize=11);fig.subplots_adjust(top=.90,wspace=.025,hspace=.03,left=.01,right=.99,bottom=.02)
  def update(frame):
   q=min(frame,n-1)
   for m in range(6):
    p=joints[m][min(q,lens[m]-1)]
    for ln,ch in zip(lines[m],t2m_kinematic_chain):pp=p[ch];ln.set_data(pp[:,0],pp[:,2]);ln.set_3d_properties(pp[:,1])
    pp=p[[7,10,8,11]];feet[m]._offsets3d=(pp[:,0],pp[:,2],pp[:,1])
   return sum(lines,[])+feet
  out=OUT/f'failure_{k:02d}.mp4';FuncAnimation(fig,update,frames=n,interval=50,blit=False).save(out,writer=FFMpegWriter(fps=20,codec='libx264',bitrate=4500,extra_args=['-pix_fmt','yuv420p']));plt.close(fig)
  vals={arm:next(r for r in by[arm]['per_sequence'] if r['index']==i) for arm in ARMS};public.append({'file':out.name,'panel_index':i,'motion_id':row['motion_id'],'caption':row['caption'],'category':row['category'],'scores':{a:{'joint_pen_mean_mm':vals[a]['joint_pen_mean_mm'],'joint_pen_rate':vals[a]['joint_pen_rate']} for a in ARMS}});key.append({'file':out.name,'generated_mapping':{LABELS[j]:NAMES[a] for j,a in enumerate(order)}})
 (OUT/'failure_manifest.json').write_text(json.dumps({'selection_rule':'Union of top penetration-depth/rate records from 256-item physical results; metrics-selected by design, not representative or blinded evidence. Uses saved arrays only.','clips':public},indent=2,ensure_ascii=False)+'\n');(OUT/'ANSWER_KEY.json').write_text(json.dumps(key,indent=2,ensure_ascii=False)+'\n');(OUT/'README.md').write_text('# PhysMARD severe penetration review\n\nThese five synchronized clips were selected by the largest saved joint-center penetration mean/rate across the 256-item development panel. They are deliberately failure-enriched and must not be interpreted as representative performance. Reference motion is identified; generated identities are randomized by clip and disclosed in ANSWER_KEY.json. The red ankle/toe points and Y=0 grid are visual aids only. No motions were altered.\n')
 with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED) as z:
  for f in sorted(OUT.iterdir()):z.write(f,f.name)
 with zipfile.ZipFile(ZIP) as z:assert z.testzip() is None
 print(ZIP,ZIP.stat().st_size,len(ids))
if __name__=='__main__':main()
