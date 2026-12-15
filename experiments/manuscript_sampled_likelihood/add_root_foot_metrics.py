#!/usr/bin/env python3
"""Add rotation-aware root/relative/world velocity components to saved generations."""
import argparse,csv
from pathlib import Path
import numpy as np
FPS=20.
def main():
 p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--npz',required=True);a=p.parse_args()
 csvp,npzp=Path(a.csv),Path(a.npz);rows=list(csv.DictReader(csvp.open(newline='')));z=np.load(npzp,allow_pickle=False)
 world=z['support_points'].astype(np.float64);j=z['world_joints'].astype(np.float64);states=z['contact_states'].astype(np.int64);lengths=z['lengths'].astype(int);masks=z['frame_mask'].astype(bool)
 if not (len(rows)==len(world)==len(j)):raise ValueError('CSV and generated arrays are not row-aligned')
 for n,r in enumerate(rows):
  F=lengths[n];s=states[n,:,:F];valid=masks[n,:F];prev,cur=s[:,:-1],s[:,1:]
  dest=np.where(cur>=5,2,1)
  # Indexed support landmarks from the saved canonical support geometry outputs.
  p0=world[n,:,:F-1][np.arange(2)[:,None],np.arange(F-1)[None,:],dest]
  p1=world[n,:,1:F][np.arange(2)[:,None],np.arange(F-1)[None,:],dest]
  w=(p1[...,(0,2)]-p0[...,(0,2)])*FPS
  root=j[n,:F,0][:,[0,2]];u=np.diff(root,axis=0)[None,:,:]*FPS;v=w-u
  stick=(prev==cur)&np.isin(cur,(1,3,5))&(valid[:-1]&valid[1:])[None,:]
  if stick.any():
   uu=np.broadcast_to(u,w.shape)[stick];vv=v[stick];ww=w[stick]
   ue=np.sum(uu*uu,axis=-1);ve=np.sum(vv*vv,axis=-1);we=np.sum(ww*ww,axis=-1);dot=np.sum(uu*vv,axis=-1)
   e_u=float(ue.mean());e_v=float(ve.mean());e_w=float(we.mean());cross=float(2*dot.mean())
   r.update(root_velocity_energy=e_u,relative_foot_velocity_energy=e_v,world_foot_velocity_energy=e_w,
     root_relative_velocity_cross_term=cross,root_relative_velocity_cosine=float(dot.mean()/np.sqrt(e_u*e_v+1e-12)),
     root_foot_cancellation_efficiency=float(1.-e_w/(e_u+e_v+1e-12)),
     root_foot_energy_identity_error=float(e_w-(e_u+e_v+cross)),fixed_sticking_transitions=int(stick.sum()))
  else:
   r.update(root_velocity_energy='',relative_foot_velocity_energy='',world_foot_velocity_energy='',
     root_relative_velocity_cross_term='',root_relative_velocity_cosine='',root_foot_cancellation_efficiency='',
     root_foot_energy_identity_error='',fixed_sticking_transitions=0)
 fields=list(rows[0]) if rows else []
 for k in ('root_velocity_energy','relative_foot_velocity_energy','world_foot_velocity_energy','root_relative_velocity_cross_term','root_relative_velocity_cosine','root_foot_cancellation_efficiency','root_foot_energy_identity_error','fixed_sticking_transitions'):
  if k not in fields:fields.append(k)
 with csvp.open('w',newline='') as f:
  wri=csv.DictWriter(f,fieldnames=fields);wri.writeheader();wri.writerows(rows)
 print(f'Added root/relative/world component metrics to {len(rows)} aligned generated motions.')
if __name__=='__main__':main()
