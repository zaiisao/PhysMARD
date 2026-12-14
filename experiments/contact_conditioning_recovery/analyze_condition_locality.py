#!/usr/bin/env python3
"""Paired locality response to same-window stick versus slide instructions."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
import physmard_attention_generation_probe as probe
import physmard_dropout_probe as assets

def rmsnorm(x):return float(np.sqrt(np.mean(np.sum(np.square(x.astype(np.float64)),axis=-1))))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--npz',required=True);ap.add_argument('--arm',required=True);ap.add_argument('--variant',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 z=np.load(a.npz,allow_pickle=False);idx=z['panel_index'];seeds=z['seed'];plans=z['plan'];lengths=z['lengths'];j=z['world_joints']
 records=[]; groups={}
 for i,(mi,sd,pl) in enumerate(zip(idx,seeds,plans)):groups[(int(mi),int(sd),str(pl))]=i
 motion_ids=z['motion_ids'];
 for mi in sorted(set(idx.tolist())):
  natural_idx=next(k for (m,s,p),k in groups.items() if m==mi and p=='natural')
  natural=z['contact_states'][natural_idx,:,:int(lengths[natural_idx])]
  _,(start,end),_=probe.make_plans(natural)
  for sd in sorted(set(int(s) for m,s,p in groups if m==mi)):
   ks=groups.get((int(mi),sd,'stick'));kl=groups.get((int(mi),sd,'slide'))
   if ks is None or kl is None:continue
   n=int(lengths[ks]);s=j[ks,:n];l=j[kl,:n];d=l-s;root0=s[:,0];rootd=d[:,0]
   rels=s[:,[7,10,8,11]]-root0[:,None];rell=l[:,[7,10,8,11]]-l[:,0,None]
   dr=rell-rels; inside=np.zeros(n,bool);inside[start:end]=True;outside=~inside
   in_vel=np.diff(inside.astype(np.int8)) if False else None
   # Left foot indices 7/10, right foot 8/11. Upper-body diagnostic includes spine, neck, arms and head.
   upper=np.array([3,6,9,12,13,14,15,16,17,18,19,20,21],dtype=int)
   row={'arm':a.arm,'variant':a.variant,'motion_id':str(motion_ids[ks]),'panel_index':int(mi),'seed':sd,
        'interval_start':int(start),'interval_end':int(end),'length':n}
   for name,arr in [('root_world',rootd),('left_foot_world',d[:,[7,10]]),('right_foot_world',d[:,[8,11]]),
       ('left_foot_root_relative',dr[:,:2]),('right_foot_root_relative',dr[:,2:]),('upper_body_world',d[:,upper])]:
    for region,mask in [('inside',inside),('outside',outside)]:
     row[f'{name}_{region}_rms_m']=rmsnorm(arr[mask])
   # Temporal response, again split by difference support on the two neighboring frames.
   vd=np.diff(d,axis=0)*20.;vrd=np.diff(dr,axis=0)*20.
   vi=inside[:-1]&inside[1:];vo=outside[:-1]&outside[1:]
   for name,arr in [('root_velocity',vd[:,0]),('left_foot_world_velocity',vd[:,[7,10]]),
       ('right_foot_world_velocity',vd[:,[8,11]]),('left_foot_relative_velocity',vrd[:,:2]),('upper_body_velocity',vd[:,upper])]:
    for region,mask in [('inside',vi),('outside',vo)]:row[f'{name}_{region}_rms_mps']=rmsnorm(arr[mask])
   records.append(row)
 num=[k for k in records[0] if k.endswith('_rms_m') or k.endswith('_rms_mps')]
 summary={'arm':a.arm,'variant':a.variant,'paired_condition':'slide minus stick; same motion, seed, geometry, interval, sampler draw; plan edit only on left foot',
          'n_records':len(records),'n_source_motion_clusters':len(set(r['motion_id'].lstrip('M') for r in records)),
          'response_metrics':{k:assets.cluster_ci([float(np.mean([r[k] for r in records if r['motion_id'].lstrip('M')==mid])) for mid in sorted(set(r['motion_id'].lstrip('M') for r in records))]) for k in num}}
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 with (out/f'{a.arm}_{a.variant}_per_motion_locality.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 (out/f'{a.arm}_{a.variant}_locality_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
