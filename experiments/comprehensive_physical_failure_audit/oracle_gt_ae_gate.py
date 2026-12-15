#!/usr/bin/env python3
"""GT/AE coordinate feasibility gate with one fixed P3 g,s draw per source."""
import argparse,csv,json,random,sys
from pathlib import Path
import numpy as np,torch,clip
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments/comprehensive_physical_failure_audit'))
from models.AE import AE_models
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric
from oracle_support_ik import solve_knee,episodes,points
DATA=Path('/disk4/jaehoon/HumanML3D');MEAN=np.load(DATA/'Mean.npy').astype('f');STD=np.load(DATA/'Std.npy').astype('f')
def project(j,states,g,n):
 base=j.copy();out=j.copy();p=points(base,g)
 for side,(h,k,a,t) in enumerate([(1,4,7,10),(2,5,8,11)]):
  for lo,hi,sup in episodes(states[side],n):
   anchor=p[side,lo,sup].copy()
   for f in range(lo+1,hi):
    desired=np.array([anchor[0]-p[side,f,sup,0],0.,anchor[2]-p[side,f,sup,2]]);scale=1.;found=None
    for _ in range(12):
     delta=desired*scale;newa=base[f,a]+delta;kn=solve_knee(base[f,h],newa,base[f,k],base[f,a])
     if kn is not None:found=(delta,kn);break
     scale*=.5
    if found:
     delta,kn=found;out[f,a]=base[f,a]+delta;out[f,t]=base[f,t]+delta;out[f,k]=kn
 return out
def speed(j,states,g,n):
 p=points(j,g);vals=[]
 for s in range(2):
  for lo,hi,k in episodes(states[s],n):vals.extend(np.linalg.norm(np.diff(p[s,lo:hi,k][:,[0,2]],axis=0)*20,axis=-1))
 return float(np.mean(vals)) if vals else float('nan')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--motions',type=int,default=32);ap.add_argument('--output',default='experiments/comprehensive_physical_failure_audit/results/oracle_support_ik/gt_ae');a=ap.parse_args();dev=torch.device(a.device)
 if dev.type=='cuda' and not torch.cuda.is_available():raise RuntimeError(f'CUDA unavailable {dev}')
 if dev.type=='cuda':torch.cuda.set_device(dev)
 torch.set_num_threads(2);random.seed(20261218);np.random.seed(20261218);torch.manual_seed(20261218);torch.cuda.manual_seed_all(20261218)
 ds=Text2MotionDataset(MEAN,STD,str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False);by={}
 for i,key in enumerate(ds.name_list):base=key[2:] if len(key)>2 and key[1]=='_' else key;by.setdefault(base,i)
 chosen=random.Random(20261218).sample(list(by.items()),min(a.motions,len(by)))
 clip_model,_=clip.load('ViT-B/32',device='cpu',jit=False);clip_model.to(dev).eval().requires_grad_(False)
 ae_s=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(ae_s['ae'],strict=True);ae.eval().requires_grad_(False)
 p3=P3PosteriorConditioner('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt',ROOT/'configs/physmard_p3_scheme2_adaptation.json',dev)
 mean=torch.tensor(MEAN,device=dev);std=torch.tensor(STD,device=dev);rows=[];manifest=[];array_rows=[]
 for mi,(source,di) in enumerate(chosen):
  caption,motion,length=ds[di];n=int(length)//4*4
  if n<40:continue
  x=torch.tensor(motion[None],device=dev,dtype=torch.float32);x[:,n:]=0;tokens=clip.tokenize([caption],truncate=True).to(dev)
  with torch.no_grad():
   text=clip_model.encode_text(tokens).float();g_s,states=p3.sample(x,torch.tensor([n],device=dev),text,mean,std);g=g_s.reshape(2,6)[None];st=states[0].cpu().numpy();z=ae.encode(x);rec=ae.decode(z).float()
   if rec.shape[-1]!=67 and rec.shape[1]==67:rec=rec.transpose(1,2)
   rec[:,n:]=0;phys_gt=x*std[None,None]+mean[None,None];phys_ae=rec*std[None,None]+mean[None,None]
   jgt=recover_from_ric(phys_gt,22)[0,:n].cpu().numpy();jae=recover_from_ric(phys_ae,22)[0,:n].cpu().numpy()
  geom=g[0].cpu().numpy();fixed=[]
  for name,j in [('recorded_gt',jgt),('frozen_ae_roundtrip',jae)]:
   corr=project(j,st,geom,n);fixed.append((name,j,corr));
   edges=[(1,4),(4,7),(7,10),(2,5),(5,8),(8,11)];bd=max(float(np.max(np.abs(np.linalg.norm(corr[:n,u]-corr[:n,v],axis=-1)-np.linalg.norm(j[:n,u]-j[:n,v],axis=-1)))) for u,v in edges)
   rows.append({'source_id':source,'dataset_key':ds.name_list[di],'caption':caption,'length':n,'route':name,'support_speed_before_mps':speed(j,st,geom,n),'support_speed_after_mps':speed(corr,st,geom,n),'relative_reduction':1-speed(corr,st,geom,n)/(speed(j,st,geom,n)+1e-12),'root_max_displacement_m':float(np.max(np.abs(corr[:,0]-j[:,0]))),'unrelated_max_displacement_m':float(np.max(np.abs(corr[:,[q for q in range(22) if q not in (4,5,7,8,10,11)]]-j[:,[q for q in range(22) if q not in (4,5,7,8,10,11)]]))),'max_leg_bone_delta_m':bd,'posterior_mean_stick':float(np.isin(st[:n],[1,3,5]).mean())});array_rows.append((source,name,n,j,corr,st,geom))
  # Add a matched 3 cm local drift corruption to GT sticking feet, preserving
  # the original leg lengths with the same analytic two-link IK.
  bad=jgt.copy();forbidden=[(1,4,7,10),(2,5,8,11)]
  for side,(h,k,aidx,tidx) in enumerate(forbidden):
   for lo,hi,sup in episodes(st[side],n):
    for f in range(lo,hi):
     delta=np.array([.03*(f-lo)/max(hi-lo-1,1),0.,0.]);newa=jgt[f,aidx]+delta;kn=solve_knee(jgt[f,h],newa,jgt[f,k],jgt[f,aidx])
     if kn is not None:bad[f,aidx]=newa;bad[f,tidx]=jgt[f,tidx]+delta;bad[f,k]=kn
  repaired=project(bad,st,geom,n);be=[(1,4),(4,7),(7,10),(2,5),(5,8),(8,11)];bd=max(float(np.max(np.abs(np.linalg.norm(repaired[:n,u]-repaired[:n,v],axis=-1)-np.linalg.norm(bad[:n,u]-bad[:n,v],axis=-1)))) for u,v in be);rows.append({'source_id':source,'dataset_key':ds.name_list[di],'caption':caption,'length':n,'route':'GT_plus_local_3cm_slip','support_speed_before_mps':speed(bad,st,geom,n),'support_speed_after_mps':speed(repaired,st,geom,n),'relative_reduction':1-speed(repaired,st,geom,n)/(speed(bad,st,geom,n)+1e-12),'root_max_displacement_m':float(np.max(np.abs(repaired[:,0]-bad[:,0]))),'unrelated_max_displacement_m':float(np.max(np.abs(repaired[:,[q for q in range(22) if q not in (4,5,7,8,10,11)]]-bad[:,[q for q in range(22) if q not in (4,5,7,8,10,11)]]))),'max_leg_bone_delta_m':bd,'posterior_mean_stick':float(np.isin(st[:n],[1,3,5]).mean())});array_rows.append((source,'GT_plus_local_3cm_slip',n,bad,repaired,st,geom))
  manifest.append({'source_id':source,'dataset_key':ds.name_list[di],'caption':caption,'length':n,'contact_states':st.tolist(),'geometry':geom.tolist()})
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
 with (out/'per_motion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'panel_and_fixed_gs.json').write_text(json.dumps(manifest))
 def pad(x,n):return np.pad(x.astype('f'),((0,196-n),(0,0),(0,0)),mode='edge')
 np.savez_compressed(out/'oracle_motions.npz',before=np.stack([pad(r[3],r[2]) for r in array_rows]),after=np.stack([pad(r[4],r[2]) for r in array_rows]),source_ids=np.array([r[0] for r in array_rows]),routes=np.array([r[1] for r in array_rows]),lengths=np.array([r[2] for r in array_rows]),contact_states=np.stack([r[5] for r in array_rows]),geometry=np.stack([r[6] for r in array_rows]))
 (out/'manifest.json').write_text(json.dumps({'panel_count':len(manifest),'seed':20261218,'source':'HumanML3D validation; one fixed P3 draw inferred from recorded GT and reused for GT, AE, and local-slip versions','ae':'frozen latest AE','p3':'frozen saved P3 with known ancestry caveat','scope':'direct support-point IK oracle only; no learned model or optimizer'},indent=2))
 print(json.dumps({'sources':len(manifest),'mean_gt_before':float(np.mean([r['support_speed_before_mps'] for r in rows if r['route']=='recorded_gt'])),'mean_gt_after':float(np.mean([r['support_speed_after_mps'] for r in rows if r['route']=='recorded_gt'])),'mean_ae_before':float(np.mean([r['support_speed_before_mps'] for r in rows if r['route']=='frozen_ae_roundtrip'])),'mean_ae_after':float(np.mean([r['support_speed_after_mps'] for r in rows if r['route']=='frozen_ae_roundtrip'])),'mean_corrupt_after':float(np.mean([r['support_speed_after_mps'] for r in rows if r['route']=='GT_plus_local_3cm_slip']))},indent=2))
if __name__=='__main__':main()
