#!/usr/bin/env python3
"""Minimum-change fixed-intent support correction with smooth free-phase carry.

For each foot, solve a small sparse equality-constrained quadratic program for
horizontal translation c[t]. On persistent sticking transitions sharing the
same support landmark, impose Δc = -Δp, making the selected support velocity
zero before reachability scaling. Minimize ||c||² + rho||Δc||² so correction
is continuous through slide/air phases instead of resetting at contact exits.
Then scale the entire field by the largest value feasible under exact 2-link
leg lengths and solve knee positions analytically. No state reassignment,
velocity penalty on slide/air, root movement, training, or model update.
"""
import argparse,csv,json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,diags,bmat,eye
from scipy.sparse.linalg import spsolve
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments/comprehensive_physical_failure_audit'))
from oracle_support_ik import solve_knee,points,episodes

def smooth_field(j,states,g,n,rho=20.):
 p=points(j,g);fields=[];alphas=[];outs=j.copy();
 T=n;D=np.zeros((T-1,T))
 for t in range(T-1):D[t,t]=-1.;D[t,t+1]=1.
 H=eye(T,format='csr')+rho*csr_matrix(D.T@D)
 edges=[]
 for side in range(2):
  stick=np.isin(states[side,:n],[1,3,5]);sup=np.where(states[side,:n]>=5,2,1)
  valid=stick[:-1]&stick[1:]&(sup[:-1]==sup[1:]);ii=np.flatnonzero(valid)
  if len(ii):
   A=np.zeros((len(ii),T))
   A[np.arange(len(ii)),ii]=-1.;A[np.arange(len(ii)),ii+1]=1.
   A=csr_matrix(A);px=p[side,:,sup] if False else None
   # Destination/current support point uses its fixed state-dependent index.
   delta=np.stack([p[side,ii+1,sup[ii+1],:][:,[0,2]]-p[side,ii,sup[ii],:][:,[0,2]]],axis=0)[0]
   K=bmat([[H,A.T],[A,None]],format='csr')
   c=np.zeros((T,2))
   for d in range(2):
    rhs=np.concatenate([np.zeros(T),-delta[:,d]])
    c[:,d]=spsolve(K,rhs)[:T]
  else:c=np.zeros((T,2))
  # Largest globally feasible scale preserves exact leg segment lengths.
  hid,kid,aid,tid=[(1,4,7,10),(2,5,8,11)][side]
  def feasible(alpha):
   for t in range(T):
    na=j[t,aid]+alpha*np.array([c[t,0],0.,c[t,1]])
    v=na-j[t,hid];dist=np.linalg.norm(v);l1=np.linalg.norm(j[t,kid]-j[t,hid]);l2=np.linalg.norm(j[t,kid]-j[t,aid])
    if dist>l1+l2+1e-8 or dist<abs(l1-l2)-1e-8:return False
   return True
  if feasible(1.):alpha=1.
  else:
   lo,hi=0.,1.
   for _ in range(24):
    mid=(lo+hi)/2
    if feasible(mid):lo=mid
    else:hi=mid
   alpha=lo
  for t in range(T):
   delta=np.array([c[t,0],0.,c[t,1]])*alpha;na=j[t,aid]+delta;kn=solve_knee(j[t,hid],na,j[t,kid],j[t,aid])
   if kn is None:raise RuntimeError('Reachability bisection produced infeasible endpoint')
   outs[t,aid]=na;outs[t,tid]=j[t,tid]+delta;outs[t,kid]=kn
  fields.append(c*alpha);alphas.append(alpha)
 return outs,np.stack(fields),alphas

def speed_support(j,st,g,n):
 p=points(j,g);v=[]
 for s in range(2):
  stick=np.isin(st[s,:n],[1,3,5]);sup=np.where(st[s,:n]>=5,2,1);valid=stick[:-1]&stick[1:]&(sup[:-1]==sup[1:]);ii=np.flatnonzero(valid)
  if len(ii):v.extend(np.linalg.norm((p[s,ii+1,sup[ii+1],:][:,[0,2]]-p[s,ii,sup[ii],:][:,[0,2]])*20,axis=-1))
 return float(np.mean(v)) if v else np.nan
def speed_free(j,st,g,n):
 p=points(j,g);v=[]
 for s in range(2):
  stick=np.isin(st[s,:n],[1,3,5]);slide=np.isin(st[s,:n],[2,4,6]);active=~stick[:-1]&~stick[1:]
  ii=np.flatnonzero(active)
  if len(ii):
   sp=np.where(st[s,ii+1]>=5,2,1);v.extend(np.linalg.norm((p[s,ii+1,sp,:][:,[0,2]]-p[s,ii,sp,:][:,[0,2]])*20,axis=-1))
 return float(np.mean(v)) if v else np.nan
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--rho',type=float,default=20.);ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/oracle_support_ik/smooth_projection');a=ap.parse_args()
 src='/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/generated/posterior_conditioned/P0_ema_step5000_generated.npz';z=np.load(src,allow_pickle=True);old=np.load(ROOT/'experiments/comprehensive_physical_failure_audit/results/oracle_support_ik/corrected_world_joints.npz');ids=old['archive_indices'];rows=[];outs=[]
 for ix in ids:
  n=int(z['lengths'][ix]);base=z['world_joints'][ix].astype(float);st=z['contact_states'][ix];g=z['geometry'][ix].reshape(2,6);corr,field,alpha=smooth_field(base,st,g,n,a.rho)
  bone=[];edges=[(1,4),(4,7),(7,10),(2,5),(5,8),(8,11)]
  for u,v in edges:bone.extend(np.abs(np.linalg.norm(corr[:n,u]-corr[:n,v],axis=-1)-np.linalg.norm(base[:n,u]-base[:n,v],axis=-1)))
  d=np.zeros((n,4,3));d[:]=corr[:n,[7,8,10,11]]-base[:n,[7,8,10,11]]
  dv=np.linalg.norm(np.diff(d,axis=0),axis=-1)*20
  free0=speed_free(base,st,g,n);free1=speed_free(corr,st,g,n)
  rows.append({'archive_index':int(ix),'motion_id':str(z['motion_ids'][ix]),'seed':int(z['seed'][ix]),'plan':str(z['plan'][ix]),'category':str(z['categories'][ix]),'length':n,'support_speed_before_mps':speed_support(base,st,g,n),'support_speed_after_mps':speed_support(corr,st,g,n),'support_speed_reduction_fraction':1-speed_support(corr,st,g,n)/(speed_support(base,st,g,n)+1e-12),'free_phase_speed_before_mps':free0,'free_phase_speed_after_mps':free1,'free_speed_abs_change_mps':abs(free1-free0) if np.isfinite(free0) and np.isfinite(free1) else np.nan,'max_correction_velocity_mps':float(np.max(dv)) if dv.size else 0.,'p95_correction_velocity_mps':float(np.quantile(dv,.95)) if dv.size else 0.,'mean_endpoint_correction_m':float(np.linalg.norm(d,axis=-1).mean()),'max_root_displacement_m':float(np.max(np.abs(corr[:n,0]-base[:n,0]))),'max_unrelated_displacement_m':float(np.max(np.abs(corr[:n,[q for q in range(22) if q not in (4,5,7,8,10,11)]]-base[:n,[q for q in range(22) if q not in (4,5,7,8,10,11)]]))),'max_bone_change_m':float(max(bone)),'reachability_alpha_left':float(alpha[0]),'reachability_alpha_right':float(alpha[1])})
  outs.append(corr[:196].astype('f'))
 out=(ROOT/a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 with (out/'per_motion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 np.savez_compressed(out/'corrected_world_joints.npz',world_joints=np.stack(outs),archive_indices=ids,contact_states=z['contact_states'][ids],geometry=z['geometry'][ids],lengths=z['lengths'][ids],plan=z['plan'][ids],motion_ids=z['motion_ids'][ids],seed=z['seed'][ids])
 summary={'rho':a.rho,'n_samples':len(rows),'unique_source_motions':len(set(r['motion_id'] for r in rows)),'mean_support_speed_before':float(np.mean([r['support_speed_before_mps'] for r in rows])),'mean_support_speed_after':float(np.mean([r['support_speed_after_mps'] for r in rows])),'mean_reduction_fraction':float(np.mean([r['support_speed_reduction_fraction'] for r in rows])),'p95_correction_velocity':float(np.quantile([r['p95_correction_velocity_mps'] for r in rows],.95)),'max_correction_velocity':float(max(r['max_correction_velocity_mps'] for r in rows)),'max_bone_change':float(max(r['max_bone_change_m'] for r in rows)),'max_root_change':float(max(r['max_root_displacement_m'] for r in rows)),'max_unrelated_change':float(max(r['max_unrelated_displacement_m'] for r in rows)),'note':'sparse equality constraints hold fixed support velocity on persistent same-landmark sticking transitions; free phases only carry a smooth offset selected by quadratic minimum-change criterion.'}
 (out/'manifest.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
