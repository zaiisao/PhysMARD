#!/usr/bin/env python3
"""Offline test of leave-one-context-out averaging for correction teachers.

Uses the fixed-motion, fixed-P3 contexts and four saved stochastic prediction
contexts per source. It compares each draw's own correction target against the
mean latent correction from other draws, applied only to tokens selected in the
evaluation draw. This is a teacher-target diagnostic, not an inference method.
"""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery'),str(ROOT/'experiments/comprehensive_physical_failure_audit')]
from campaign import AE_PATH,DATA,sha
from models.AE import AE_models
from utils.motion_process import recover_from_ric
sys.path.insert(0,str(ROOT/'experiments/comprehensive_physical_failure_audit'))
from latent_trust_region import speed

def write_csv(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--input',default='/disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216/target_context_consistency');ap.add_argument('--output',required=True);a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.cuda.set_device(dev);torch.set_num_threads(4);inp=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 q=np.load(inp/'target_corrections.npz')
 delta=q['correction_deltas'];base=q['coherent_clean_latents'];masks=q['selected_masks'];lengths=q['lengths'];states=q['contact_states'];geometry=q['geometry'];ids=q['motion_ids'];splits=q['splits'];N,R,L,D=delta.shape
 mean=torch.tensor(np.load(DATA/'Mean.npy').astype('float32'),device=dev);std=torch.tensor(np.load(DATA/'Std.npy').astype('float32'),device=dev)
 saved=torch.load(AE_PATH,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(saved['ae'],strict=True);ae.eval().requires_grad_(False)
 non=np.array([j for j in range(22) if j not in (4,5,7,8,10,11)])
 def world(lat,n):
  x=torch.tensor(lat[:n],device=dev,dtype=torch.float32)[None].permute(0,2,1)
  with torch.no_grad():
   dec=ae.decode(x).float()
   if dec.shape[-1]!=67 and dec.shape[1]==67:dec=dec.transpose(1,2)
   phys=dec*std[None,None]+mean[None,None]
   return recover_from_ric(phys,22)[0,:n].cpu().numpy()
 rows=[]
 for si in range(N):
  ntok=int(lengths[si]);n=ntok*4;geom=geometry[si].reshape(2,6);st=states[si]
  for di in range(R):
   m=masks[si,di,:ntok];own=delta[si,di,:ntok].copy()
   other_ids=[j for j in range(R) if j!=di]
   om=masks[si,other_ids,:ntok]
   denom=om.sum(axis=0)
   avg=(delta[si,other_ids,:ntok]*om[:,:,None]).sum(axis=0)/np.maximum(denom[:,None],1)
   covered=m&(denom>0);fraction=float(covered.sum()/max(int(m.sum()),1))
   bm=base[si,di,:ntok].copy()
   own_lat=bm.copy();own_lat[m]+=own[m]
   loo_lat=bm.copy();loo_lat[m]+=avg[m]
   w0=world(bm,n);wi=world(own_lat,n);wl=world(loo_lat,n)
   sp0=speed(w0,st,geom,n);spi=speed(wi,st,geom,n);spl=speed(wl,st,geom,n)
   cos=np.nan
   if covered.sum() and np.linalg.norm(own[covered])*np.linalg.norm(avg[covered])>1e-12:
    cos=float(np.sum(own[covered]*avg[covered])/(np.linalg.norm(own[covered])*np.linalg.norm(avg[covered])))
   rows.append(dict(split=str(splits[si]),motion_id=str(ids[si]),draw=di,length_frames=n,selected_tokens=int(m.sum()),loo_covered_tokens=int(covered.sum()),loo_coverage_fraction=fraction,loo_vs_own_delta_cosine=cos,own_delta_l2=float(np.linalg.norm(own[m])),loo_delta_l2=float(np.linalg.norm(avg[m])),baseline_support_speed_mps=sp0,own_target_support_speed_mps=spi,loo_mean_target_support_speed_mps=spl,own_speed_reduction_mps=sp0-spi,loo_speed_reduction_mps=sp0-spl,root_response_own_m=float(np.sqrt(np.mean((wi[:,0]-w0[:,0])**2))),root_response_loo_m=float(np.sqrt(np.mean((wl[:,0]-w0[:,0])**2))),noncontact_response_own_m=float(np.sqrt(np.mean((wi[:,non]-w0[:,non])**2))),noncontact_response_loo_m=float(np.sqrt(np.mean((wl[:,non]-w0[:,non])**2)))))
 write_csv(out/'per_draw_loo_transfer.csv',rows)
 # Equal-weight source-level summaries, keeping source motions as the bootstrap unit.
 summaries=[]
 for split in ('train','validation'):
  for mid in sorted(set(r['motion_id'] for r in rows if r['split']==split)):
   rr=[r for r in rows if r['split']==split and r['motion_id']==mid]
   summaries.append(dict(split=split,motion_id=mid,draws=len(rr),mean_cosine=np.nanmean([r['loo_vs_own_delta_cosine'] for r in rr]),mean_coverage=np.mean([r['loo_coverage_fraction'] for r in rr]),mean_own_speed_reduction_mps=np.mean([r['own_speed_reduction_mps'] for r in rr]),mean_loo_speed_reduction_mps=np.mean([r['loo_speed_reduction_mps'] for r in rr]),mean_own_root_response_m=np.mean([r['root_response_own_m'] for r in rr]),mean_loo_root_response_m=np.mean([r['root_response_loo_m'] for r in rr]),mean_own_noncontact_response_m=np.mean([r['noncontact_response_own_m'] for r in rr]),mean_loo_noncontact_response_m=np.mean([r['noncontact_response_loo_m'] for r in rr])))
 write_csv(out/'per_motion_summary.csv',summaries)
 manifest=dict(status='complete',device=str(dev),gpu=torch.cuda.get_device_name(dev),torch=torch.__version__,input_archive=str(inp/'target_corrections.npz'),input_sha256=sha(inp/'target_corrections.npz'),ae=str(AE_PATH),ae_sha256=sha(AE_PATH),method='mean latent correction from other stochastic contexts for the same source, fixed caption/crop/P3 geometry/states; applied only to current draw selected valid tokens; decode with same frozen AE; score fixed support path',interpretation='offline target-aggregation feasibility diagnostic only; no checkpoint changes or training; not an inference-time method',test_partition_accessed=False)
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps({'status':'complete','output':str(out),'records':len(rows),'motions':len(summaries),'device':str(dev)},indent=2))
if __name__=='__main__':main()
