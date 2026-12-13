#!/usr/bin/env python3
"""Frozen probabilistic contact auxiliary scoring for saved screening XYZ."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));sys.path.insert(1,str(ROOT/'research/acmdm_foundation_evaluation/vendor'))
from utils.motion_process import recover_from_ric
from b6.inference import load_model,predict_contacts
from b6.source.model import support_point_positions,step_model_codes,StepModel,FootState,STICKING_SLIDING_GROUPS
OUT=ROOT/'research/acmdm_foundation_evaluation';PANEL=json.loads((OUT/'manifests/screening_panel_128.json').read_text())['items'];E3=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/final256')
FEET={'left':(7,10),'right':(8,11)};STICK_STATES=[FootState.FLAT_STICKING,FootState.FOREFOOT_STICKING,FootState.TOE_TIP_STICKING]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def robust(x):
 a=np.asarray(x,float);return {'mean':float(a.mean()),'median':float(np.median(a)),'p90':float(np.percentile(a,90))}
def main():
 if not torch.cuda.is_available():raise RuntimeError('B6 scoring requires visible CUDA in this execution.')
 device=torch.device('cuda');checkpoint=OUT/'artifacts/checkpoints/B6/humanml3d_best.pt';model=load_model(device,checkpoint=checkpoint).eval()
 arrays={}
 for f in sorted((OUT/'artifacts/generated/acmdm_s').glob('ACMDM_S_cfg*_seed*.npz')):
  d=np.load(f,allow_pickle=False);arrays[f.stem]=(d['joints'],d['lengths'])
 em=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy');es=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
 for seed in [712046,712047]:
  f=E3/f'original_pretrained_seed{seed}'/'generations'/f'original_pretrained_mardm_256.npz';d=np.load(f,allow_pickle=False)
  feat=d['normalized_motions'][:128]*es+em;xyz=np.zeros((128,196,22,3),np.float32)
  for i,r in enumerate(PANEL):xyz[i,:r['frames']]=recover_from_ric(torch.from_numpy(feat[i:i+1,:r['frames']]).float(),22)[0].numpy()
  arrays[f'MARDM_original_seed{seed}']=(xyz,np.asarray([r['frames'] for r in PANEL]))
  for arm in ['B','C']:
   f=E3/f'direct_z0_seed{seed}'/'generations'/f'{arm}_plus10000_ema_mardm_256.npz';d=np.load(f,allow_pickle=False);feat=d['normalized_motions'][:128]*es+em;xyz=np.zeros((128,196,22,3),np.float32)
   for i,r in enumerate(PANEL):xyz[i,:r['frames']]=recover_from_ric(torch.from_numpy(feat[i:i+1,:r['frames']]).float(),22)[0].numpy()
   arrays[f'E3_{arm}_ema_seed{seed}']=(xyz,np.asarray([r['frames'] for r in PANEL]))
 codes=step_model_codes();support_idx={FootState.AIRBORNE:1,FootState.FLAT_STICKING:1,FootState.FLAT_SLIDING:1,FootState.FOREFOOT_STICKING:1,FootState.FOREFOOT_SLIDING:1,FootState.TOE_TIP_STICKING:2,FootState.TOE_TIP_SLIDING:2}
 per={}
 for tag,(motions,lens) in arrays.items():
  rows=[]
  for i,item in enumerate(PANEL):
   L=int(lens[i]);xyz=motions[i,:L].astype(np.float32);pred=predict_contacts(xyz,model,geometry_samples=32,seed=95095)
   probs=pred['state_probability'];per_side={}
   for si,side in enumerate(['left','right']):
    ankle_idx,toe_idx=FEET[side];ankle=torch.as_tensor(xyz[None,:,ankle_idx],device=device);toe=torch.as_tensor(xyz[None,:,toe_idx],device=device)
    geom=model.geometry_mean[si:si+1];points=support_point_positions(ankle,toe,geom)[0].detach().cpu().numpy()
    velocity=np.diff(points,axis=0)*20;speed=np.linalg.norm(velocity[:,:,[0,2]],axis=-1)
    # Pair probability is the factorized approximation from adjacent marginal posteriors.
    pair=np.einsum('ts,tu->tsu',probs[si,:-1],probs[si,1:]);stick_pair=np.zeros((L-1,),np.float64);weighted_speed=np.zeros_like(stick_pair)
    for s0 in range(len(FootState)):
     for s1 in range(len(FootState)):
      if codes[s0][s1]==StepModel.STICK:
       q=pair[:,s0,s1];pt=support_idx[FootState(s1)];stick_pair+=q;weighted_speed+=q*speed[:,pt]
    den=max(float(stick_pair.sum()),1e-10);hard=probs[si].argmax(-1)
    per_side[side]={'posterior_sticking_coverage':float(np.mean(probs[si][:,STICK_STATES].sum(-1))),'factorized_sticking_transition_probability_mean':float(stick_pair.mean()),'B6_posterior_weighted_support_speed_m_s':float(weighted_speed.sum()/den),'hard_state_change_count':int(np.count_nonzero(np.diff(hard))),'mean_foot_joint_clearance_cm':float(np.mean(xyz[:,[ankle_idx,toe_idx],1])*100),'posterior_weighted_support_penetration_mm':float(np.mean(np.maximum(-points[...,1],0)*1000))}
   rows.append({'panel_index':i,'motion_id':item['motion_id'],'motion_key':item['motion_key'],'category':item['category'],'caption':item['caption'],'frames':L,'left':per_side['left'],'right':per_side['right']})
   if (i+1)%32==0:print(json.dumps({'condition':tag,'processed':i+1,'total':len(PANEL)}),flush=True)
  per[tag]=rows
 summary={}
 for tag,rows in per.items():
  summary[tag]={}
  for k in ['posterior_sticking_coverage','factorized_sticking_transition_probability_mean','B6_posterior_weighted_support_speed_m_s','hard_state_change_count','posterior_weighted_support_penetration_mm']:
   vals=[0.5*(r['left'][k]+r['right'][k]) for r in rows];summary[tag][k]=robust(vals)
 out={'model':'frozen structured seven-state foot-contact VAE, auxiliary evaluator only','checkpoint_sha256':sha(checkpoint),'source_commit_as_recorded':json.loads((OUT/'artifacts/checkpoints/B6/humanml3d_best.json').read_text())['source_commit'],'source_snapshot_hashes':{str(p.relative_to(OUT)):sha(p) for p in (OUT/'vendor/b6').rglob('*') if p.is_file()},'geometry':'checkpoint posterior mean per foot for support point coordinates; three-point heel/pad/toe-tip geometry','states':['airborne','flat_sticking','flat_sliding','forefoot_sticking','forefoot_sliding','toe_tip_sticking','toe_tip_sliding'],'transition_note':'Exact pairwise chain posteriors are not exposed by the public inference wrapper. Sticking-transition probability is the factorized approximation from adjacent frame marginals and is labelled accordingly.','sampling':'32 posterior geometry samples, seed 95095 per motion','summary':summary,'per_motion':per,'limitations':['Auxiliary learned predictions, not observed contact or ground-truth contact.','Pair transition probability factorizes marginal frame posteriors; use cautiously.','Checkpoint training provenance is external; no evaluator weights were updated.']}
 p=OUT/'results/b6_auxiliary_metrics.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'output':str(p),'conditions':len(per)},indent=2))
if __name__=='__main__':main()
