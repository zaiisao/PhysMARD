#!/usr/bin/env python3
"""Recompute Phase-7 frozen-B6 per-motion metrics from saved 256-panel arrays."""
import argparse, importlib.util, json, re, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]

def main():
 p=argparse.ArgumentParser();p.add_argument('--generation-dir',type=Path,action='append',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
 sys.path.insert(0,str(ROOT))
 spec=importlib.util.spec_from_file_location('e3_phase7_saved_physics',ROOT/'experiments/from_scratch/scripts/eval_phase7_256.py')
 ev=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ev;spec.loader.exec_module(ev);ev.ROOT=ROOT
 from original_raw_B6_source.inference import load_model as load_b6_model
 ui_spec=importlib.util.spec_from_file_location('e3_ui_saved_physics',Path('/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'))
 ui=importlib.util.module_from_spec(ui_spec);sys.modules[ui_spec.name]=ui;ui_spec.loader.exec_module(ui)
 panel=json.loads((ROOT/'experiments/from_scratch/manifests/dev_panel_256.json').read_text())['items']
 subset={int(r['panel_index']) for r in json.loads((ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json').read_text())}
 mean=np.load('/disk4/jaehoon/HumanML3D/Mean.npy');std=np.load('/disk4/jaehoon/HumanML3D/Std.npy')
 b6=load_b6_model(a.device,checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval();b6.requires_grad_(False)
 cfg=ui.Config(name='b6_eval7',arm='unrestricted');output={}
 paths=[]
 for gd in a.generation_dir: paths.extend(sorted(gd.glob('*.npz')))
 for path in paths:
  z=np.load(path,allow_pickle=False)
  if 'train_normalized_motions' not in z:continue
  features=z['train_normalized_motions']*std+mean;lengths=z['lengths'].astype(int);mids=z['motion_ids'].tolist()
  assert len(mids)==len(panel) and mids==[r['motion_id'] for r in panel],f'panel order mismatch: {path}'
  sm=re.search(r'seed(\d+)',str(path));seed=int(sm.group(1)) if sm else -1;tag=path.stem.replace('_256','');rows=[];episodes=[]
  for i,item in enumerate(panel):
   L=int(lengths[i]);joints=ev.recover_from_ric(features[i,:L]);pot=ui.foot_potentials(b6,joints,samples=8,seed=734101+int(item['panel_index']));res=ui.infer(pot,cfg)
   st=np.zeros((2,196,7),np.float32);st[:,:L]=res['state'].astype(np.float32)
   pts=np.full((196,2,3,3),np.nan,np.float32);pts[:L]=pot['mean_points'].transpose(1,0,2,3).astype(np.float32)
   mm=ev.compute_motion_metrics(st,pts,L);eps=mm['episodes'];episodes.extend(eps)
   rs=float(np.linalg.norm(np.diff(joints[:,0,[0,2]],axis=0),axis=-1).mean()*20*100)
   cprob=res['state'][:,:L,1:7].sum(-1);sw=[]
   for side,ai in [(0,7),(1,8)]:
    swing=cprob[side,:-1]<0.5
    if swing.any():sw.append(float(np.linalg.norm(np.diff(joints[:,ai,[0,2]],axis=0),axis=-1)[swing].mean()*20*100))
   sole=np.maximum(-pts[:L,:,:,1],0)*1000;jpen=np.maximum(-joints[:,:,1],0)*1000;fpen=np.maximum(-joints[:,[7,8,10,11],1],0)*1000
   flat=(item.get('category','other')!='other')
   rows.append({'seed':seed,'panel_index':int(item['panel_index']),'motion_id':item['motion_id'],'category':item.get('category','other'),'length_frames':L,'duration_seconds':L/20,
    'coverage_fraction':mm['coverage_fraction'],'contact_motion_speed_cm_s':mm['contact_motion_speed_cm_s'],
    'flat_floating_mm':mm['fixed_floor_positive_separation_mm'] if flat else None,
    'sole_pen_gt1mm':float((sole>1).mean()),'sole_pen_gt5mm':float((sole>5).mean()),'sole_pen_mean_mm':float(sole.mean()),
    'joint_all_pen_gt1mm':float((jpen>1).mean()),'joint_foot_pen_gt1mm':float((fpen>1).mean()),'joint_foot_pen_mean_mm':float(fpen.mean()),
    'root_speed_cm_s':rs,'swing_speed_cm_s':float(np.mean(sw)) if sw else None,'ep_duration_s':float(np.mean([e['duration_s'] for e in eps])) if eps else None,
    'ep_net_disp_cm':float(np.mean([e['net_disp_cm'] for e in eps])) if eps else None,'ep_slow_speed_cm_s':float(np.mean([e['slow_speed_cm_s'] for e in eps])) if eps else None,
    'ep_fast_jitter_rms_cm':float(np.mean([e['fast_jitter_rms_cm'] for e in eps])) if eps else None,
    'ep_accel_cm_s2':float(np.mean([e['accel_cm_s2'] for e in eps if e['accel_cm_s2'] is not None])) if any(e['accel_cm_s2'] is not None for e in eps) else None,
    'contact_episode_count':len(eps),'contact_episodes':eps})
  output.setdefault(tag,[]).extend(rows);print('scored',seed,tag,flush=True)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'panel_size':len(panel),'device':a.device,'B6_checkpoint':'/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt','protocol':'Recomputed on saved generations only; same Phase-7 B6 inference, geometry sample count and deterministic panel-index seeds. No motion sampling.','per_motion':output},indent=2,allow_nan=False)+'\n');print('saved',a.out)
if __name__=='__main__':main()
