#!/usr/bin/env python3
"""Synthetic flat/heel/forefoot/toe pivot test of fixed-intent IK projection."""
import csv,json
from pathlib import Path
import numpy as np, torch, sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.foot_contact.source.model import support_point_positions
from models.foot_contact.source.geometry import load_support_geometry
from oracle_support_ik import solve_knee,episodes

def support(j,g):
 a=torch.as_tensor(j[:,[7,8]],dtype=torch.float64).permute(1,0,2);t=torch.as_tensor(j[:,[10,11]],dtype=torch.float64).permute(1,0,2)
 return support_point_positions(a,t,torch.as_tensor(g,dtype=torch.float64).reshape(2,6)).numpy()
def speed(j,st,g,n):
 p=support(j,g);v=[]
 for s in range(2):
  for lo,hi,k in episodes(st[s],n):
   d=np.diff(p[s,lo:hi,k][:,[0,2]],axis=0)*20;v.extend(np.linalg.norm(d,axis=-1))
 return float(np.mean(v)) if v else float('nan')
def correct(j,st,g,n):
 base=j.copy();out=j.copy();rows=[]
 p=support(base,g)
 for side,(h,k,a,t) in enumerate([(1,4,7,10),(2,5,8,11)]):
  for lo,hi,sid in episodes(st[side],n):
   anchor=p[side,lo,sid].copy()
   for f in range(lo+1,hi):
    d=np.array([anchor[0]-p[side,f,sid,0],0.,anchor[2]-p[side,f,sid,2]]);scale=1.;chosen=None
    for _ in range(16):
     da=d*scale;newa=base[f,a]+da;kn=solve_knee(base[f,h],newa,base[f,k],base[f,a])
     if kn is not None: chosen=(da,kn);break
     scale*=.5
    if chosen:
     da,kn=chosen;out[f,a]=base[f,a]+da;out[f,t]=base[f,t]+da;out[f,k]=kn
    rows.append(scale)
 return out,rows
def main():
 src=Path('experiments/comprehensive_physical_failure_audit/results/synthetic_support_pivots/synthetic_motions.npz');z=np.load(src);an=load_support_geometry();g=np.stack([an[s]['mean'] for s in ('left','right')]).astype(float);narr=z['lengths']; rows=[]
 edges=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11)];allj=[]
 for i,name in enumerate(z['case_names']):
  n=int(narr[i]);base=z['joints_world'][i].astype(float);st=z['states'][i];valid=base.copy();valid_fixed,_=correct(valid,st,g,n)
  bad=base.copy(); applied=[]
  # Corrupt only the left-foot support path with a smooth 4 cm local drift per
  # persistent sticking episode. The right side and root remain untouched.
  for lo,hi,sid in episodes(st[0],n):
   for f in range(lo,hi):
    ramp=.04*(f-lo)/max(hi-lo-1,1); ankle=base[f,7]+np.array([ramp,0.,0.]); knee=solve_knee(base[f,1],ankle,base[f,4],base[f,7])
    if knee is not None:
     bad[f,7]=ankle;bad[f,10]=base[f,10]+np.array([ramp,0.,0.]);bad[f,4]=knee
  repaired,scales=correct(bad,st,g,n);vb=speed(base,st,g,n);vc=speed(bad,st,g,n);vr=speed(repaired,st,g,n)
  bone=[]
  for u,v in edges: bone.extend(np.abs(np.linalg.norm(repaired[:n,u]-repaired[:n,v],axis=-1)-np.linalg.norm(bad[:n,u]-bad[:n,v],axis=-1)))
  root=float(np.max(np.abs(repaired[:n,0]-bad[:n,0]))); unaffected=np.ones(22,bool);unaffected[[1,4,7,10]]=False;other=float(np.max(np.abs(repaired[:n,unaffected]-bad[:n,unaffected])))
  rows.append({'case':str(name),'episodes':len(episodes(st[0],n)),'valid_support_speed_mps':vb,'valid_projection_speed_mps':speed(valid_fixed,st,g,n),'corrupted_support_speed_mps':vc,'repaired_support_speed_mps':vr,'corruption_reduction_fraction':1-vr/(vc+1e-12),'valid_motion_max_change_m':float(np.max(np.abs(valid_fixed-base))),'max_bone_length_change_m':float(max(bone) if bone else 0.),'root_change_m':root,'unrelated_joint_change_m':other,'min_ik_scale':float(min(scales) if scales else 1.)});allj.append(repaired.astype('f'))
 out=ROOT/'experiments/comprehensive_physical_failure_audit/results/oracle_support_ik';out.mkdir(parents=True,exist_ok=True)
 with (out/'synthetic_per_case.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary={'source_archive':str(src),'cases':len(rows),'valid_pivot_support_speed_max':max(r['valid_support_speed_mps'] for r in rows),'valid_projection_max_coordinate_change_m':max(r['valid_motion_max_change_m'] for r in rows),'mean_corrupted_support_speed_mps':float(np.mean([r['corrupted_support_speed_mps'] for r in rows])),'mean_repaired_support_speed_mps':float(np.mean([r['repaired_support_speed_mps'] for r in rows])),'max_bone_length_change_m':max(r['max_bone_length_change_m'] for r in rows),'max_root_change_m':max(r['root_change_m'] for r in rows),'max_unrelated_joint_change_m':max(r['unrelated_joint_change_m'] for r in rows),'interpretation':'known-geometry/state synthetic controls; existing fixtures include flat stance, heel lift, forefoot pivot, toe pivot, and toe transition push-off. Artificial local drift is reversible in the fixture. This is a coordinate-space oracle, not a model intervention.'}
 (out/'synthetic_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
