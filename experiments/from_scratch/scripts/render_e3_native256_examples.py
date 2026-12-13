#!/usr/bin/env python3
"""Render matched root paths and foot-speed traces from saved 256-panel arrays."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--reference-dir',type=Path,required=True);p.add_argument('--seed',type=int,default=712046);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 import sys;sys.path.insert(0,str(ROOT))
 from utils.motion_process import recover_from_ric
 panel=json.loads((ROOT/'experiments/from_scratch/manifests/dev_panel_256.json').read_text())['items']
 mean=np.load('/disk4/jaehoon/HumanML3D/Mean.npy');std=np.load('/disk4/jaehoon/HumanML3D/Std.npy')
 bycat={}
 for i,r in enumerate(panel):
  c=r.get('category','other')
  if c in {'stationary','walking','dancing','jumping'} and c not in bycat:bycat[c]=i
 tags=[('Recorded','recorded_256.npz',None),('Frozen AE','frozen_AE_reconstruction_256.npz',None),
  ('Original pretrained','original_pretrained_mardm_256.npz','original_pretrained'),
  ('Initializer EMA','shared_initializer_101000_ema_mardm_256.npz','direct_z0'),
  ('Arm A EMA','A_plus10000_ema_mardm_256.npz','direct_z0'),('Arm B EMA','B_plus10000_ema_mardm_256.npz','direct_z0'),('Arm C EMA','C_plus10000_ema_mardm_256.npz','direct_z0')]
 def get_file(fname,mode):
  if mode is None:return a.reference_dir/fname
  return a.run_root/f'{mode}_seed{a.seed}'/'generations'/fname
 colors=['black','#888888','#9467bd','#1f77b4','#444444','#2ca02c','#d62728']
 fig,axs=plt.subplots(4,2,figsize=(15,16))
 for row,(cat,ix) in enumerate(bycat.items()):
  axpath,axspd=axs[row]
  for ((label,fname,mode),color) in zip(tags,colors):
   path=get_file(fname,mode)
   if not path.exists():continue
   z=np.load(path,allow_pickle=False);arr=z['train_normalized_motions'];L=int(z['lengths'][ix]);feat=arr[ix,:L]*std+mean
   with torch.no_grad():j=recover_from_ric(torch.as_tensor(feat[None],dtype=torch.float32),22)[0].cpu().numpy()
   t=np.arange(L)/20.;root=j[:,0][:,[0,2]];root=(root-root[:1])*100
   f=np.linalg.norm(np.diff(j[:,[7,8]][:,:,[0,2]],axis=0),axis=-1).mean(1)*20*100
   axpath.plot(root[:,0],root[:,1],color=color,lw=1.6,label=label)
   if len(f):axspd.plot(t[1:],f,color=color,lw=1.4,label=label)
  item=panel[ix];axpath.scatter([0],[0],c='black',s=16);axpath.set_title(f"{cat}: {item['motion_id']} — root path")
  axpath.set_xlabel('Δroot X (cm)');axpath.set_ylabel('Δroot Z (cm)');axpath.axis('equal');axpath.grid(alpha=.2)
  axspd.set_title(f"{cat}: mean ankle horizontal speed")
  axspd.set_xlabel('Time (s)');axspd.set_ylabel('cm/s');axspd.grid(alpha=.2)
  if row==0:axspd.legend(fontsize=8,ncol=2)
 fig.suptitle(f'E3 matched saved motions, seed {a.seed}; root path and ankle horizontal speed',y=.995)
 fig.subplots_adjust(top=.955,hspace=.34,wspace=.24);a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=180,bbox_inches='tight');plt.close(fig)
 print(json.dumps({'out':str(a.out),'examples':{c:panel[i]['motion_id'] for c,i in bycat.items()},'seed':a.seed}))
if __name__=='__main__':main()
