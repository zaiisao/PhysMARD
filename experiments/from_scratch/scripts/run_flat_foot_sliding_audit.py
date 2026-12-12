#!/usr/bin/env python3
"""Audit B6 FLAT states versus simultaneous geometric three-point support.

Frozen B6/AE only. Uses saved A/B/C/P/Q generations plus recorded/AE references;
then repeats reference-only mask calibration on the exact 1,024-source Phase 9 train fit subset.
"""
import gzip, importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace');sys.path.insert(0,str(ROOT))
sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
from original_raw_B6_source.inference import load_model as load_b6_model
from models.AE import AE_models
from experiments.from_scratch.scripts.run_representation_diagnostic import recover_from_ric
from experiments.from_scratch.scripts.run_phase8d_trajectory_analysis import infer_coherent_paths_and_points, coherent_episodes_for_states
from utils.datasets import Text2MotionDataset
PANEL=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json'; OUT=ROOT/'experiments/from_scratch/diagnostics/flat_foot_sliding'; OUT.mkdir(parents=True,exist_ok=True)
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'); DATA=Path('/disk4/jaehoon/HumanML3D')
UI_PATH='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
B6_PATH='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt'
GEN7=ROOT/'experiments/from_scratch/diagnostics/phase7_pilot/generations'; GEN9=ROOT/'experiments/from_scratch/diagnostics/phase9_pilot/generations'
THRESHOLDS=(.005,.010,.020,.040); FPS=20.0; SAMPLES=8
STICK={1,3,5}; FLAT={1,2}; FLAT_SLIDE={2}; CONTACT=set(range(1,7)); PAD_STATES={1,2,3,4}; TIP_STATES={5,6}

def load_ui():
 sp=importlib.util.spec_from_file_location('ui_flat_audit',UI_PATH);ui=importlib.util.module_from_spec(sp);sys.modules[sp.name]=ui;sp.loader.exec_module(ui);return ui

def geometry_draws(model,ui,joints,seed,S=8):
 dev=next(model.parameters()).device;b=ui.make_batch(joints,dev);params=model.encode(b['ankle'],b['toe'],b['lengths']);noise=torch.randn((S,2,6),generator=torch.Generator(device=dev).manual_seed(int(seed)),device=dev,dtype=b['ankle'].dtype)
 geom,_=model.geometry_posterior.sample_and_kl(params,model.geometry_mean[b['sides']],model.geometry_cov[b['sides']],noise)
 a=b['ankle'].unsqueeze(0).expand(S,*b['ankle'].shape).reshape(S*2,*b['ankle'].shape[1:]);t=b['toe'].unsqueeze(0).expand(S,*b['toe'].shape).reshape(S*2,*b['toe'].shape[1:])
 pts=ui.support_point_positions(a,t,geom.reshape(S*2,-1)).reshape(S,2,len(joints),3,3)
 return pts.detach().cpu().numpy().astype(np.float32)

def runs(mask):
 d=np.diff(np.r_[False,np.asarray(mask,bool),False].astype(np.int8));return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))

def source_stats(joints,model,ui,cfg,seed,category):
 with torch.no_grad():
  pot=ui.foot_potentials(model,joints,samples=SAMPLES,seed=seed); post=ui.infer(pot,cfg)
  draws=geometry_draws(model,ui,joints,seed+7919,SAMPLES)
  state_path,lv_idx,_,_=infer_coherent_paths_and_points(model,ui,joints,cfg,seed=seed)
 probs=np.asarray(post['state'],np.float64) # [2,T,7]
 state=probs.argmax(-1); T=len(joints); levels=np.asarray(post['levels'],float)
 floor=levels[lv_idx]
 # geom event prob under posterior geometry draws, evaluated against selected support plane and canonical y=0
 y=draws[...,1]; residual=y-floor[None,:,:,None]
 geom_prob={str(int(th*1000)):np.mean(np.all(np.abs(residual)<=th,axis=-1),axis=0) for th in THRESHOLDS} # [2,T]
 canonical_prob={str(int(th*1000)):np.mean(np.all(np.abs(y)<=th,axis=-1),axis=0) for th in THRESHOLDS}
 # per-foot state and geometry metrics, masks and transitions
 feet=[]
 for s in range(2):
  p=probs[s];st=state[s];st_path=state_path[s];fl=p[:,1]+p[:,2];sl=p[:,2]
  yy=y[:,s] # [S,T,3]
  pos=draws[:,s,:,:,:][..., [0,2]] # [S,T,3,2]
  dp=np.diff(pos,axis=1) # [S,T-1,3,2]
  speed=np.linalg.norm(dp,axis=-1)*FPS # [S,T-1,3]
  fs={'map_state_fraction':(np.bincount(st,minlength=7).astype(float)/max(T,1)).tolist(),'posterior_state_fraction':p.mean(0).tolist(),
      'flat_map_fraction':float(np.isin(st,list(FLAT)).mean()),'flat_sliding_probability_given_flat':float((sl.sum()/max(fl.sum(),1e-12))),
      'flat_sliding_map_given_flat_map':float(((st==2).sum()/max(np.isin(st,list(FLAT)).sum(),1))),
      'canonical_three_point_ground_probability':{},'support_level_three_point_ground_probability':{},'flat_ground_agreement':{},
      'tolerance_metrics':{},'mask_counts':{},'episodes_by_tolerance':{}}
  for th in THRESHOLDS:
   k=str(int(th*1000));gp=geom_prob[k][s];cp=canonical_prob[k][s];gmap=gp>=.5;flatmap=np.isin(st,list(FLAT));flatprob=fl
   # posterior agreement summaries; geometric probability is marginal over 8 geometry samples
   fs['canonical_three_point_ground_probability'][k]=float(cp.mean());fs['support_level_three_point_ground_probability'][k]=float(gp.mean())
   fs['flat_ground_agreement'][k]={'p_geom_given_flat_posterior':float(np.sum(flatprob*gp)/max(flatprob.sum(),1e-12)),
      'p_flat_given_geometric':float(np.sum(flatprob*gp)/max(gp.sum(),1e-12)),
      'brier_probability_flat_vs_geometry':float(np.mean((flatprob-gp)**2))}
   # Transition masks use endpoint validity and same inferred level. S0 is sticking; S1 adds geometric full-foot; S1-state adds FLAT_SLIDE; S2 all contact.
   same=lv_idx[s,1:]==lv_idx[s,:-1];both_geom=(gp[1:]>=.5)&(gp[:-1]>=.5)&same;stick=np.isin(st_path,list(STICK));flat_slide=(st_path==2);contact=np.isin(st_path,list(CONTACT))
   s0=stick[1:]&stick[:-1]&same
   s1=s0|both_geom
   s1state=s0|(flat_slide[1:]&flat_slide[:-1]&same)
   s2=contact[1:]&contact[:-1]&same
   # active support point per endpoint based on MAP state: PAD for flat/fore, tip for tip; S1 uses PAD convention
   point_idx=np.where(np.isin(st,tuple(PAD_STATES)),1,2)
   pad_speed=speed[:,:,1]
   act_speed=np.take_along_axis(speed,point_idx[:-1][None,:,None],axis=2).squeeze(-1)
   s1_speed=np.where(s0[None,:],act_speed,pad_speed)
   s1state_speed=np.where(s0[None,:],act_speed,pad_speed)
   # Expected horizontal transition displacement averaged over geometry draws
   disp=np.linalg.norm(dp,axis=-1).mean(0).T # [3,T-1], metres
   def mask_stats(mask, speed, disp_choice):
    ids=np.flatnonzero(mask);vv=np.asarray(speed)[:,ids] if np.asarray(speed).ndim==2 else np.asarray(speed)[ids]
    sp=np.mean(vv,axis=0) if vv.ndim==2 else vv
    ds=np.asarray(disp_choice)[ids]
    return {'transition_count':int(len(ids)),'duration_s':float(len(ids)/FPS),'fraction_transition_exposure':float(len(ids)/max(T-1,1)),
      'mean_speed_mps':float(np.mean(sp)) if len(ids) else 0.0,'speed_gt_0.15_mps_fraction':float(np.mean(sp>.15)) if len(ids) else 0.0,
      'speed_gt_0.25_mps_fraction':float(np.mean(sp>.25)) if len(ids) else 0.0,'speed_gt_0.40_mps_fraction':float(np.mean(sp>.40)) if len(ids) else 0.0,
      'net_displacement_path_m':float(np.sum(ds)) if len(ids) else 0.0,'squared_displacement_m2':float(np.sum(ds**2)) if len(ids) else 0.0}
   fmask_stats={'S0_sticking':mask_stats(s0,act_speed,disp[1]),
    'S1_sticking_union_fullfoot':mask_stats(s1,s1_speed,disp[1]),
    'S1_state_flat_slide':mask_stats(s1state,s1state_speed,disp[1]),
    'S2_all_contact':mask_stats(s2,act_speed,disp[1])}
   # Additional transitions = S1 not in S0, counted at PAD horizontal displacement.
   added=both_geom&~s0; unc=~s0
   fmask_stats['S1_added_only']=mask_stats(added,pad_speed,disp[1]);fmask_stats['S0_unconstrained']=mask_stats(unc,pad_speed,disp[1])
   fmask_stats['S1_fraction_unconstrained_pad_displacement']=float(fmask_stats['S1_added_only']['net_displacement_path_m']/max(fmask_stats['S0_unconstrained']['net_displacement_path_m'],1e-12))
   # Multi-point horizontal velocity & episode duration / net displacement on simultaneous grounding
   point_vel=[]
   for rid,nm in enumerate(('HEEL','PAD','TOE_TIP')):
    point_vel.append({'region':nm,'mean_horizontal_speed_mps':float(speed[:,:,rid].mean()),'grounded_speed_mps_by_transition':float(np.mean(speed[:,:,rid][:,both_geom])) if np.any(both_geom) else None})
   ep=[]
   active_frames=gp>=.5; consistent=np.r_[False,same]&np.r_[same,False] if T>1 else np.zeros(T,bool)
   # episode runs split on support-level changes
   starts=np.flatnonzero(active_frames & np.r_[True,~active_frames[:-1] | (lv_idx[s,1:]!=lv_idx[s,:-1])]) if T else []
   for a in starts:
    b=a+1
    while b<T and active_frames[b] and lv_idx[s,b]==lv_idx[s,b-1]:b+=1
    if b-a>=2:
     row={'start':int(a),'end':int(b),'duration_s':float((b-a)/FPS),'per_region':{}}
     for rid,nm in enumerate(('HEEL','PAD','TOE_TIP')):
      ph=draws[:,s,a:b,rid,:][:,:,[0,2]].mean(0);row['per_region'][nm]={'net_displacement_cm':float(np.linalg.norm(ph[-1]-ph[0])*100),'path_displacement_cm':float(np.linalg.norm(np.diff(ph,axis=0),axis=-1).sum()*100)}
     ep.append(row)
   fs['tolerance_metrics'][k]={'S0':fmask_stats['S0_sticking'],'S1':fmask_stats['S1_sticking_union_fullfoot'],'S1_state':fmask_stats['S1_state_flat_slide'],'S2':fmask_stats['S2_all_contact'],
      'newly_supervised_transitions':fmask_stats['S1_added_only'],'fraction_unconstrained_pad_displacement':fmask_stats['S1_fraction_unconstrained_pad_displacement'],
      'region_velocity':point_vel,'fully_grounded_episodes':ep,'episode_duration_s':[e['duration_s'] for e in ep]}
  fs['mask_counts']={k:v['transition_count'] for k,v in fmask_stats.items() if isinstance(v,dict) and 'transition_count' in v}
  feet.append(fs)
 return {'category':category,'length':T,'feet':feet,'support_levels_m':levels.tolist(),'noncanonical_level_mass_fraction':float(np.mean(np.abs(levels[lv_idx])>=.05))}

def to_physical(eval_norm,rows,eval_mean,eval_std):
 return [eval_norm[i,:int(r['frames'])].astype(np.float32)*eval_std+eval_mean for i,r in enumerate(rows)]

def panel_sources(rows,ui,b6,cfg):
 emean,estd=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'),np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy');r=np.load(REF,allow_pickle=False);ref=r['normalized_motions'].astype(np.float32); rec=to_physical(ref,rows,emean,estd)
 mean,std=np.load(DATA/'Mean.npy'),np.load(DATA/'Std.npy'); ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval()
 ae_m=[]
 for i,m in enumerate(rec):
  x=(m-mean)/std;pad=(-len(m))%4
  if pad:x=np.pad(x,((0,pad),(0,0)),mode='edge')
  with torch.no_grad():d=ae.decode(ae.encode(torch.from_numpy(x[None]).float())).squeeze(0).numpy()[:len(m)]
  ae_m.append(d*std+mean)
 src={'Recorded':rec,'AE_reconstruction':ae_m}
 for arm,di,tag in [('A',GEN7,'101000'),('B',GEN7,'101000'),('C',GEN7,'101000'),('P',GEN9,'103000'),('Q',GEN9,'103000')]:
  for kind,suffix in [('raw','mardm'),('EMA','ema_mardm')]:
   path=di/f'{arm}_{tag}_{suffix}_256.npz'
   if path.exists():
    z=np.load(path,allow_pickle=False);src[f'{arm}_{kind}']=to_physical(z['normalized_motions'],rows,emean,estd)
 allrows={}
 cache=OUT/'panel_per_motion_v3.jsonl'; done={}
 if cache.exists():
  for ln in cache.read_text().splitlines():
   try:
    x=json.loads(ln);done.setdefault(x['source'],{})[x['panel_index']]=x['result']
   except Exception:pass
 with cache.open('a') as f:
  for source,motions in src.items():
   allrows[source]=[]
   for i,(row,motion) in enumerate(zip(rows,motions)):
    if i in done.get(source,{}):res=done[source][i]
    else:
     joints=recover_from_ric(motion.astype(np.float32));res=source_stats(joints,b6,ui,cfg,seed=734101+int(row['panel_index']),category=row.get('category','other'))
     f.write(json.dumps({'source':source,'panel_index':i,'result':res},separators=(',',':'))+'\n');f.flush()
    allrows[source].append({'panel_index':int(row['panel_index']),'motion_id':row['motion_id'],'caption':row['caption'],'category':row.get('category','other'),**res})
    if (i+1)%32==0:print(f'{source} {i+1}/{len(rows)}',flush=True)
 return allrows

def train_calibration(ui,b6,cfg):
 # Reproduce Phase 9 preflight's exact 1,024-source training calibration subset, preserving its sampling order.
 from experiments.from_scratch.scripts.run_phase9_preflight import true_source_id
 mean,std=np.load(DATA/'Mean.npy'),np.load(DATA/'Std.npy');mean_t=torch.from_numpy(mean).float();std_t=torch.from_numpy(std).float()
 random.seed(3407);np.random.seed(3407);torch.manual_seed(3407)
 ds=Text2MotionDataset(mean,std,str(DATA/'train.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
 ids=sorted({true_source_id(n) for n in ds.name_list});perm=np.random.default_rng(3407).permutation(len(ids));fit_src={ids[i] for i in perm[:1024]};fit_idx=[i for i,n in enumerate(ds.name_list) if true_source_id(n) in fit_src][:1024]
 out=[];path=OUT/'train_calibration_per_motion.jsonl';done={}
 if path.exists():
  for ln in path.read_text().splitlines():
   try:x=json.loads(ln);done[x['index']]=x['result']
   except Exception:pass
 with path.open('a') as f:
  for k,idx in enumerate(fit_idx):
   if k in done:res=done[k]
   else:
    _,x,L=ds[idx];motion=x[:int(L)].astype(np.float32)*std+mean;joints=recover_from_ric(motion);res=source_stats(joints,b6,ui,cfg,seed=10000+k,category='train_calibration')
    st,lv,geom,pts=infer_coherent_paths_and_points(b6,ui,joints,cfg,seed=10000+k)
    levels=np.asarray(ui.candidate_levels(ui.foot_potentials(b6,joints,samples=1,seed=10000+k)['mean_points'],cfg)[0])
    exact=[]
    for side in range(2):
     T=len(joints);same=lv[side,1:]==lv[side,:-1];stick=np.isin(st[side],list(STICK));contact=np.isin(st[side],list(CONTACT));flat_slide=st[side]==2
     s0=np.zeros(T-1,bool)
     for lm,a,e in coherent_episodes_for_states(st[side],lv[side],{1,3},{5}):
      if e-a>1:s0[a:e-1]=True
     floor=levels[lv[side]]
     full=np.all(np.abs(pts[:,side,:,1]-floor[:,None])<=.020,axis=-1)
     both=full[1:]&full[:-1]&same
     s1=s0|both;s1state=s0|(flat_slide[1:]&flat_slide[:-1]&same);s2=contact[1:]&contact[:-1]&same
     disp=np.linalg.norm(np.diff(pts[:,side,1][:,[0,2]],axis=0),axis=-1)
     def count(mask):return {'transitions':int(mask.sum()),'duration_s':float(mask.sum()/FPS),'pad_displacement_m':float(disp[mask].sum()) if mask.any() else 0.0}
     exact.append({'S0':count(s0),'S1':count(s1),'S1_state':count(s1state),'S2':count(s2),'S1_added':count(both&~s0),'S0_unconstrained':count(~s0),
       'new_transition_fraction':float((both&~s0).sum()/max((~s0).sum(),1)),'new_pad_displacement_fraction':float(disp[both&~s0].sum()/max(disp[~s0].sum(),1e-12))})
    res['exact_sampled_path_masks']=exact
    f.write(json.dumps({'index':k,'source_id':true_source_id(ds.name_list[idx]),'result':res},separators=(',',':'))+'\n');f.flush()
   out.append({'index':k,'source_id':true_source_id(ds.name_list[idx]),'name':ds.name_list[idx],**res})
   if (k+1)%64==0:print(f'train calibration {k+1}/1024',flush=True)
 return out

def cluster_ci(rows,key,category=None,nboot=3000,seed=20261212):
 vals=[]
 for r in rows:
  if category and r['category']!=category:continue
  v=key(r)
  if v is None or not np.isfinite(v):continue
  cid=r['source_id'] if 'source_id' in r else r['motion_id'].split('_')[-1].lstrip('M');vals.append((cid,float(v)))
 if not vals:return {'n':0}
 cs=sorted({c for c,_ in vals});by={c:[v for cc,v in vals if cc==c] for c in cs}
 # First collapse mirrored/caption segments within source motion, then bootstrap clusters.
 cluster_mean=np.asarray([np.mean(by[c]) for c in cs],dtype=np.float64)
 rng=np.random.default_rng(seed);draws=rng.choice(cluster_mean,size=(nboot,len(cs)),replace=True).mean(axis=1)
 return {'n_items':len(vals),'n_source_clusters':len(cs),'mean':float(cluster_mean.mean()),'ci95':np.percentile(draws,[2.5,97.5]).tolist()}

def summarize(rows):
 out={}
 cats=['overall']+sorted({r['category'] for r in rows})
 for cat in cats:
  rr=rows if cat=='overall' else [r for r in rows if r['category']==cat]
  feet=[f for r in rr for f in r['feet']]
  out[cat]={'n_motions':len(rr),'mean_state_posterior_fraction':np.mean([f['posterior_state_fraction'] for f in feet],axis=0).tolist(),'mean_map_state_fraction':np.mean([f['map_state_fraction'] for f in feet],axis=0).tolist(),
   'flat_slide_given_flat_posterior':cluster_ci(rr,lambda r:np.mean([f['flat_sliding_probability_given_flat'] for f in r['feet']])),
   'canonical_three_point_grounding':{k:cluster_ci(rr,lambda r,k=k:np.mean([f['canonical_three_point_ground_probability'][k] for f in r['feet']])) for k in ('5','10','20','40')},
   'support_level_three_point_grounding':{k:cluster_ci(rr,lambda r,k=k:np.mean([f['support_level_three_point_ground_probability'][k] for f in r['feet']])) for k in ('5','10','20','40')},
   'flat_ground_agreement_20mm':{key:cluster_ci(rr,lambda r,key=key:np.mean([f['flat_ground_agreement']['20'][key] for f in r['feet']])) for key in ('p_geom_given_flat_posterior','p_flat_given_geometric','brier_probability_flat_vs_geometry')},
   'S0_S1_added_transition_rates':{name:cluster_ci(rr,lambda r,name=name:np.mean([f['tolerance_metrics']['20'][name]['transition_count']/max(r['length']-1,1) for f in r['feet']])) for name in ('S0','S1','S1_state','S2')},
   'S1_newly_supervised_share_unconstrained_displacement':cluster_ci(rr,lambda r:np.mean([f['tolerance_metrics']['20']['fraction_unconstrained_pad_displacement'] for f in r['feet']]))}
  if rr and 'exact_sampled_path_masks' in rr[0]:
   out[cat]['exact_sampled_path_masks_20mm']={name:cluster_ci(rr,lambda r,name=name:np.mean([side[name]['transitions'] for side in r['exact_sampled_path_masks']])) for name in ('S0','S1','S1_state','S2','S1_added')}
   out[cat]['exact_new_transition_fraction']=cluster_ci(rr,lambda r:np.mean([side['new_transition_fraction'] for side in r['exact_sampled_path_masks']]))
   out[cat]['exact_new_pad_displacement_fraction']=cluster_ci(rr,lambda r:np.mean([side['new_pad_displacement_fraction'] for side in r['exact_sampled_path_masks']]))
 return out

def main():
 torch.set_num_threads(4);torch.cuda.set_device(2);torch.manual_seed(3407);np.random.seed(3407)
 ui=load_ui();b6=load_b6_model('cuda:2',checkpoint=B6_PATH).eval();b6.requires_grad_(False);cfg=ui.Config(name='flat_foot_sliding_audit',arm='unrestricted')
 rows=sorted(json.loads(PANEL.read_text())['items'],key=lambda x:int(x['panel_index']))
 allrows=panel_sources(rows,ui,b6,cfg);train=train_calibration(ui,b6,cfg)
 result={'protocol':{'b6_frozen':True,'ae_frozen':True,'geometry_samples':SAMPLES,'gpu':torch.cuda.get_device_name(2),'thresholds_mm':[5,10,20,40],'training_subset':'exact 1024 unique-source Phase9 preflight training fit subset, selected seed3407; per-motion crop/text sampled under same seed and order','support_plane':'per-foot MAP B6 support level for multilevel analysis; canonical y=0 analyzed independently; geometry event does not use horizontal speed','mask_definitions':{'S0':'same-level consecutive MAP states in {FLAT_STICK,FORE_STICK,TIP_STICK}; PAD for FLAT/FORE, TOE_TIP for TIP','S1':'S0 union transitions where all three points simultaneously within tolerance at both endpoints and same support level; PAD displacement residual','S1_state':'S0 union same-level consecutive FLAT_SLIDE transitions','S2':'same-level consecutive any B6 contact states; active PAD/TIP point convention'}},'panel_n':len(rows),'sources':{k:summarize(v) for k,v in allrows.items()},'train_calibration_1024':summarize(train),'limitations':['B6 is a frozen learned contact proxy, not force/load ground truth.','Per-foot MAP support level comes from B6 support inference; canonical y=0 results are reported separately to expose level/floor sensitivity.','Geometric event probabilities integrate eight posterior geometry draws; state probabilities integrate those draws and support-level hypotheses.','The 1024 training subset reproduces Phase 9 source selection; Text2MotionDataset sample/crop stochasticity is re-seeded and logged.']}
 (OUT/'panel_per_motion_v3.json').write_text(json.dumps(allrows,separators=(',',':')))
 (OUT/'train_calibration_per_motion.json').write_text(json.dumps(train,separators=(',',':')))
 (OUT/'flat_foot_sliding_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('audit saved',flush=True)
if __name__=='__main__':main()
