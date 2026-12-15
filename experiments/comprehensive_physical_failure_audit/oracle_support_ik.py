#!/usr/bin/env python3
"""Fixed-intent support-point projection with exact two-link leg preservation.

This is an offline coordinate-space oracle diagnostic. It applies no model,
likelihood, posterior reassignment, or training update. For each persistent
sticking episode, it holds the initial support location fixed, translates the
rigid ankle-to-toe segment in the horizontal plane, and solves the knee by
two-link inverse kinematics while fixing hip/root and all unrelated joints.
The target support and state are the saved plan-derived g,s values.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
import sys
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from models.foot_contact.source.model import support_point_positions

def solve_knee(hip, ankle_target, knee0, ankle_original):
    # Both segment lengths are measured in the unmodified source pose. The
    # proposed ankle is only the IK endpoint and must not redefine shin length.
    l1=np.linalg.norm(knee0-hip); l2=np.linalg.norm(knee0-ankle_original)
    v=ankle_target-hip; d=np.linalg.norm(v)
    if d<1e-9 or d>l1+l2+1e-8 or d<abs(l1-l2)-1e-8: return None
    u=v/d; x=(l1*l1-l2*l2+d*d)/(2*d); h2=l1*l1-x*x
    if h2 < -1e-7: return None
    center=hip+x*u; radial=knee0-center; radial-=np.dot(radial,u)*u
    rn=np.linalg.norm(radial)
    if rn<1e-8:
        axis=np.array([0.,1.,0.]) if abs(u[1])<.9 else np.array([1.,0.,0.])
        radial=np.cross(u,axis); rn=np.linalg.norm(radial)
    return center+max(h2,0.)**.5*radial/rn

def episodes(states,n):
    # Repository convention: states 1/3 use pad index 1; state 5 uses tip index 2.
    stick=np.isin(states[:n],[1,3,5]); support=np.where(states[:n]>=5,2,1)
    out=[]; i=0
    while i<n:
        if not stick[i]: i+=1; continue
        s=support[i]; j=i+1
        while j<n and stick[j] and support[j]==s: j+=1
        if j-i>=2: out.append((i,j,s))
        i=j
    return out

def points(j,g):
    # Exact repository support-point geometry, on CPU.
    ankle=torch.as_tensor(j[:,[7,8]],dtype=torch.float64).permute(1,0,2)
    toe=torch.as_tensor(j[:,[10,11]],dtype=torch.float64).permute(1,0,2)
    geom=torch.as_tensor(g,dtype=torch.float64).reshape(2,6)
    return support_point_positions(ankle,toe,geom).numpy() # [side,T,3,3]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--archive',default='/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/generated/posterior_conditioned/P0_ema_step5000_generated.npz'); ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/oracle_support_ik'); ap.add_argument('--per-plan',type=int,default=8); a=ap.parse_args()
    z=np.load(a.archive,allow_pickle=True); jall=z['world_joints'].astype(np.float64); nall=z['lengths']; states=z['contact_states']; geom=z['geometry']; plans=z['plan']
    rng=np.random.default_rng(20261216); chosen=[]
    for plan in sorted(set(plans.tolist())):
        ids=np.flatnonzero(plans==plan); chosen.extend(rng.choice(ids,min(a.per_plan,len(ids)),replace=False).tolist())
    out=(ROOT/a.output).resolve(); out.mkdir(parents=True,exist_ok=True); rows=[]; corrected=[]
    edges=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11)]
    for idx in chosen:
        j=jall[idx].copy(); base=j.copy(); n=int(nall[idx]); sid=int(z['seed'][idx]); motion=str(z['motion_ids'][idx]); plan=str(plans[idx]); cat=str(z['categories'][idx]); g=geom[idx].reshape(2,6)
        before=points(j,g); fixed_pairs=0; episode_count=0; reach_fail=0; scales=[]; knee_shift=[]
        for side,(hipid,kid,aid,tid) in enumerate([(1,4,7,10),(2,5,8,11)]):
            for lo,hi,support in episodes(states[idx,side],n):
                episode_count+=1; anchor=before[side,lo,support].copy()
                for t in range(lo+1,hi):
                    desired=np.array([anchor[0]-before[side,t,support,0],0.,anchor[2]-before[side,t,support,2]])
                    applied=1.; candidate=None
                    for _ in range(10):
                        delta=desired*applied; new_ankle=base[t,aid]+delta
                        k=solve_knee(base[t,hipid],new_ankle,base[t,kid],base[t,aid])
                        if k is not None: candidate=(delta,k); break
                        applied*=.5
                    if candidate is None: reach_fail+=1; continue
                    delta,k=candidate; j[t,aid]=base[t,aid]+delta; j[t,tid]=base[t,tid]+delta; j[t,kid]=k
                    scales.append(applied); knee_shift.append(np.linalg.norm(k-base[t,kid])); fixed_pairs+=1
        after=points(j,g)
        speeds_before=[]; speeds_after=[]; anchor_reduction=[]
        for side in range(2):
            for lo,hi,support in episodes(states[idx,side],n):
                vb=np.diff(before[side,lo:hi,support][:,[0,2]],axis=0)*20
                va=np.diff(after[side,lo:hi,support][:,[0,2]],axis=0)*20
                speeds_before.extend(np.linalg.norm(vb,axis=-1)); speeds_after.extend(np.linalg.norm(va,axis=-1))
                anchor_reduction.append(np.linalg.norm(before[side,lo:hi,support][:,[0,2]]-before[side,lo,support,[0,2]],axis=-1).mean()-np.linalg.norm(after[side,lo:hi,support][:,[0,2]]-after[side,lo,support,[0,2]],axis=-1).mean())
        bone_deltas=[]
        for u,v in edges: bone_deltas.extend(np.abs(np.linalg.norm(j[:n,u]-j[:n,v],axis=-1)-np.linalg.norm(base[:n,u]-base[:n,v],axis=-1)))
        outside=np.ones((22,),dtype=bool); outside[[1,2,4,5,7,8,10,11]]=False
        root_change=np.max(np.abs(j[:n,0]-base[:n,0])); unrelated_change=np.max(np.abs(j[:n,outside]-base[:n,outside]))
        row={'archive_index':int(idx),'motion_id':motion,'seed':sid,'plan':plan,'category':cat,'length':n,'episodes':episode_count,'corrected_contact_transitions':fixed_pairs,'ik_unreachable_after_backtracking':reach_fail,
          'fixed_support_speed_before_mps':float(np.mean(speeds_before)) if speeds_before else np.nan,'fixed_support_speed_after_mps':float(np.mean(speeds_after)) if speeds_after else np.nan,
          'support_speed_reduction_fraction':float(1-np.mean(speeds_after)/(np.mean(speeds_before)+1e-12)) if speeds_before and np.mean(speeds_before)>1e-8 else np.nan,
          'mean_horizontal_endpoint_correction_m':float(np.mean([np.linalg.norm(j[t,k]-base[t,k]) for t in range(n) for k in [7,8,10,11]])),
          'mean_knee_shift_m':float(np.mean(knee_shift)) if knee_shift else 0.,'minimum_reachability_scale':float(np.min(scales)) if scales else 1.,
          'max_root_displacement_m':float(root_change),'max_unrelated_joint_displacement_m':float(unrelated_change),'max_leg_bone_length_change_m':float(np.max(bone_deltas)),
          'mean_episode_support_drift_reduction_m':float(np.mean(anchor_reduction)) if anchor_reduction else np.nan}
        rows.append(row); corrected.append(j.astype(np.float32))
    with (out/'per_motion.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(out/'corrected_world_joints.npz',world_joints=np.stack(corrected),archive_indices=np.array(chosen),contact_states=states[chosen],geometry=geom[chosen],lengths=nall[chosen],plan=plans[chosen],motion_ids=z['motion_ids'][chosen],seed=z['seed'][chosen])
    manifest={'source_archive':a.archive,'source_archive_sha256':__import__('hashlib').sha256(open(a.archive,'rb').read()).hexdigest(),'selected':len(chosen),'sampling':'up to per-plan deterministic random subset','seed':20261216,'fps':20,'device':'CPU NumPy/float64 analytical IK','state_support_mapping':'repository: 1/3->pad(1), 5->toe tip(2); only persistent sticking pairs corrected','constraints':'root/hip fixed; non-leg and contralateral joints fixed; ankle-to-toe segment translated rigidly; knee solved preserving original hip-knee and knee-ankle lengths; unreachable cases backtracked up to 10 halvings','limitation':'oracle uses saved plan-derived g,s. No posterior reassignment, decoder, AE, denoiser or sampler involved.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps({'selected':len(chosen),'motions_with_sticking_episodes':sum(r['episodes']>0 for r in rows),'mean_before':float(np.nanmean([r['fixed_support_speed_before_mps'] for r in rows])),'mean_after':float(np.nanmean([r['fixed_support_speed_after_mps'] for r in rows])),'max_bone_change':float(max(r['max_leg_bone_length_change_m'] for r in rows)),'max_root_change':float(max(r['max_root_displacement_m'] for r in rows)),'max_unrelated':float(max(r['max_unrelated_joint_displacement_m'] for r in rows))},indent=2))
if __name__=='__main__': main()
