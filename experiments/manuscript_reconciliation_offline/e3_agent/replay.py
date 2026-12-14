#!/usr/bin/env python3
"""Re-score saved P3 contact substitutions on identical interval/landmarks."""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric

SRC=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3')
OUT=Path(__file__).resolve().parent/'results'
OUT.mkdir(parents=True,exist_ok=True)

def main():
    z=np.load(SRC/'contact_interventions.npz',allow_pickle=False)
    desc=json.loads((SRC/'contact_interventions.json').read_text())
    arr=z['generated_physical']; names=z['model_names'].tolist(); kinds=z['condition_names'].tolist()
    ids=z['motion_ids'].tolist(); lens=z['target_lengths']; seeds=z['generation_seeds']; geom=z['p3_geometry']
    # Confirm array metadata and descriptions align exactly.
    assert arr.shape[:3]==(len(names),len(ids),len(kinds))
    dm={(int(r['panel_index']),r['condition']):r for r in desc}
    rows=[]; world_joints=np.zeros((len(names),len(ids),len(kinds),196,22,3),np.float32)
    support=np.zeros((len(names),len(ids),len(kinds),196,2,3,3),np.float32)
    for ei,(pid,mid,n,seed) in enumerate(zip(z['panel_indices'],ids,lens,seeds)):
      n=int(n); g=geom[ei].reshape(2,6)
      states={k:np.asarray(dm[(int(pid),k)]['path_states_left'][:n],np.int64) for k in kinds}
      segments={k:dm[(int(pid),k)]['intervention_segment_start_end_frames'] for k in kinds}
      ss=segments['flat_stick']; sl=segments['flat_slide']
      if ss is None or sl is None: raise ValueError('stick/slide interval missing')
      start=max(ss[0],sl[0]); end=min(ss[1],sl[1])
      # Remove the first and last frame of the intervention to avoid transition edges.
      t0,t1=start+1,end-1
      if t1-t0<3: raise ValueError(f'empty common interval for {mid}')
      trans=np.zeros(n-1,np.float64); trans[t0:t1-1]=1.0
      frame=np.zeros(n,np.float64); frame[t0:t1]=1.0
      for mi,mname in enumerate(names):
       for ci,cname in enumerate(kinds):
        feature=arr[mi,ei,ci,:n]
        j=recover_from_ric(__import__('torch').as_tensor(feature,dtype=__import__('torch').float32)[None],22)[0].detach().cpu().numpy()
        world_joints[mi,ei,ci,:n]=j
        pts=support_point_positions(__import__('torch').as_tensor(j[:,[7,8]],dtype=__import__('torch').float32).transpose(0,1),
                                    __import__('torch').as_tensor(j[:,[10,11]],dtype=__import__('torch').float32).transpose(0,1),
                                    __import__('torch').as_tensor(g,dtype=__import__('torch').float32)).detach().cpu().numpy()
        support[mi,ei,ci,:n]=pts.transpose(1,0,2,3) # [frame,side,point,xyz]
       # primary same left pad landmark, same transition mask, regardless path labels
       def vmetrics(cond, side=0, point=1):
        p=support[mi,ei,kinds.index(cond),:n,side,point]
        d=np.diff(p[:,[0,2]],axis=0); w=trans
        speed=float((np.linalg.norm(d,axis=-1)*20*w).sum()/w.sum())
        height=float((p[:-1,1]+p[1:,1])[trans.astype(bool)].mean()/2)
        disp=float(np.sqrt(np.mean(np.sum((p[t0:t1]-support[mi,ei,kinds.index('natural'),t0:t1,side,point])**2,axis=-1))))
        return speed,height,disp
       for cond in kinds:
        # Cross-score this output with every fixed P3 path; path membership is never re-inferred.
        for score_plan in kinds:
         st=states[score_plan]
         valid=np.flatnonzero(np.isin(st[:-1],(1,3,5)) & (st[:-1]==st[1:]))
         si=np.flatnonzero(np.isin(st,(1,3,5)))
         p=support[mi,ei,kinds.index(cond),:n,0,1]
         if len(valid):
          dd=np.diff(p[:,[0,2]],axis=0)[valid]; fixed_speed=float(np.linalg.norm(dd,axis=-1).mean()*20)
          fixed_disp=float(np.linalg.norm(p[valid+1]-p[valid],axis=-1).mean())
         else: fixed_speed=fixed_disp=float('nan')
         fixed_height=float(p[si,1].mean()) if len(si) else float('nan')
         jcur=world_joints[mi,ei,kinds.index(cond),t0:t1]
         jnat=world_joints[mi,ei,kinds.index('natural'),t0:t1]
         root_speed=float(np.linalg.norm(np.diff(jcur[:,0][:,[0,2]],axis=0),axis=-1).mean()*20) if len(jcur)>1 else float('nan')
         root_path=float(np.linalg.norm(np.diff(jcur[:,0][:,[0,2]],axis=0),axis=-1).sum()) if len(jcur)>1 else float('nan')
         nonfeet=np.asarray([i for i in range(22) if i not in (7,8,10,11)])
         noncontact_rms=float(np.sqrt(np.mean(np.sum((jcur[:,nonfeet]-jnat[:,nonfeet])**2,axis=-1))))
         untouched_rms=float(np.sqrt(np.mean(np.sum((jcur[:,1]-jnat[:,1])**2,axis=-1))))
         rows.append(dict(panel_index=int(pid),motion_id=mid,seed=int(seed),model=mname,
                          output_condition=cond,scoring_plan=score_plan,common_start=t0,common_end=t1,
                          left_pad_speed_fixed_interval_mps=vmetrics(cond,0,1)[0],
                          left_pad_height_fixed_interval_m=vmetrics(cond,0,1)[1],
                          left_pad_displacement_vs_natural_m=vmetrics(cond,0,1)[2],
                          right_pad_speed_fixed_interval_mps=vmetrics(cond,1,1)[0],
                          fixed_plan_stick_left_pad_speed_mps=fixed_speed,
                          fixed_plan_stick_left_pad_step_m=fixed_disp,
                          fixed_plan_left_pad_height_m=fixed_height,
                          root_speed_common_interval_mps=root_speed,root_path_common_interval_m=root_path,
                          nonfoot_joint_rms_vs_natural_m=noncontact_rms,
                          spine_joint_rms_vs_natural_m=untouched_rms,
                          n_fixed_stick_transitions=int(len(valid))))
    outcsv=OUT/'E3_per_case.csv'
    with outcsv.open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(OUT/'E3_substitution_world.npz',world_joints=world_joints,
       support_points=support, panel_indices=z['panel_indices'],motion_ids=z['motion_ids'],
       lengths=lens,seeds=seeds,geometry=geom,paths=z['contact_states'],
       condition_names=z['condition_names'],model_names=z['model_names'])
    (OUT/'E3_replay_manifest.json').write_text(json.dumps({
      'source':str(SRC),'source_npz_sha256':__import__('hashlib').sha256((SRC/'contact_interventions.npz').read_bytes()).hexdigest(),
      'source_conditions_sha256':__import__('hashlib').sha256((SRC/'p3_conditions.npz').read_bytes()).hexdigest(),
      'raw feature units':'denormalized HumanML3D; inverse normalized once in saved generator',
      'world coordinates':'canonical RIC recovery; meters; FPS=20; joint indices HumanML3D 22-joint convention',
      'matched interval':'intersection of saved flat_stick/flat_slide intervals, excluding one frame at each edge',
      'landmark':'left/right support pad (point index 1) for direct geometry contrasts; same frames and weights across output conditions',
      'cross scoring':'each output re-scored under each saved fixed P3 contact path; no re-inference',
      'rows':len(rows),'status':'complete'},indent=2)+'\n')
    print(f'wrote {len(rows)} cross-scored rows to {outcsv}')

if __name__=='__main__': main()
