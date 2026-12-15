#!/usr/bin/env python3
"""Paired native MAR generation screen with explicit correction code disabled."""
import argparse,csv,json,os,random,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery')]
from campaign import P0,INIT,AE_PATH,P3,DATA,model_state,sha
from models.AE import AE_models
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from utils.datasets import Text2MotionDataset
from utils.evaluators import build_evaluators
from utils.glove import POS_enumerator
from utils.motion_process import recover_from_ric
from experiments.comprehensive_physical_failure_audit.latent_trust_region import speed
from experiments.comprehensive_physical_failure_audit.smooth_support_projection import speed_free
from utils.eval_utils import (calculate_R_precision,euclidean_distance_matrix,
 calculate_activation_statistics,calculate_frechet_distance,calculate_diversity)
from torch.utils.data._utils.collate import default_collate

EVAL_CKPTS=Path('/disk1/jaehoon/MARDM/checkpoints')
EDGES=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),(9,12),(12,13),(12,14),(12,15),(13,16),(14,17),(15,18),(16,19),(17,20),(18,21)]
def bone_variation(j,n):
 b=[]
 for u,v in EDGES:b.append(np.linalg.norm(j[:n,u]-j[:n,v],axis=-1))
 return float(np.mean([np.std(x) for x in b]))
def geom_metrics(j,n,states=None,g=None):
 feet=(7,8,10,11); height=np.stack([j[:n,k,1] for k in feet],axis=1)
 vel=np.diff(j[:n,list(feet),:][:,:,[0,2]],axis=0)*20
 speed_all=np.linalg.norm(vel,axis=-1)
 low=height[1:]<.05
 near=float(np.mean(speed_all[low])) if np.any(low) else float('nan')
 rootvel=np.diff(j[:n,0][:,[0,2]],axis=0)*20
 travel=float(np.linalg.norm(rootvel,axis=-1).sum()/20)
 pose=float(np.sqrt(np.mean((j[:n,1:]-j[:n,0:1])**2)))
 penetration=float(np.mean(height<-.02));depth=float(np.maximum(-height,0).max())
 sm=float('nan');free=float('nan');coverage=float('nan')
 if states is not None and g is not None:
  sm=speed(j[:n],states,g,n);free=speed_free(j[:n],states,g,n)
  coverage=float(np.mean(np.isin(states[:,:n],[1,3,5])))
 return dict(fixed_plan_sticking_speed_mps=sm,fixed_plan_nonsticking_speed_mps=free,
  independent_near_ground_speed_mps=near,root_travel_m=travel,root_speed_rms_mps=float(np.sqrt(np.mean(rootvel**2))),
  swing_foot_speed_mps=float(np.mean(speed_all)),pose_amplitude_m=pose,ground_penetration_fraction=penetration,
  maximum_penetration_m=depth,bone_length_temporal_sd_m=bone_variation(j,n),contact_state_sticking_coverage=coverage)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['A','B','C'],required=True);ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);ap.add_argument('--device',required=True);ap.add_argument('--count',type=int,default=32);ap.add_argument('--seed',type=int,default=2026121610);ap.add_argument('--seeds',type=int,nargs='+',default=[2026121611,2026121612]);a=ap.parse_args()
 dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);root=Path(a.root)
 mean=np.load(DATA/'Mean.npy').astype('f');std=np.load(DATA/'Std.npy').astype('f');mn=torch.tensor(mean,device=dev);sd=torch.tensor(std,device=dev)
 evalmean=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy').astype('f');evalstd=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy').astype('f')
 # Validation-only HumanML3D panel with evaluator word/POS features.
 # The isolated worktree does not duplicate the repository's shared GloVe asset.
 # Keep all outputs/checkpoints absolute, and use the existing canonical asset cwd.
 if not (Path.cwd()/'glove'/'our_vab_data.npy').exists():
  canonical=Path('/home/sogang/jaehoon/MARDM')
  if (canonical/'glove'/'our_vab_data.npy').exists():os.chdir(canonical)
 ds=Text2MotionDataset(evalmean,evalstd,str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=True)
 valid=np.arange(len(ds));selected=np.random.default_rng(a.seed+71).choice(valid,size=min(a.count,len(valid)),replace=False).tolist()
 items=[(i,ds[i]) for i in selected];items.sort(key=lambda x:x[1][3],reverse=True)
 selected=[i for i,_ in items];batch=default_collate([item for _,item in items]);word,pos,caps,caplens,evalmotion,lens,toks=batch
 ids=[str(ds.name_list[ds.pointer+i]) for i in selected];n=len(ids);lens=torch.as_tensor(lens,dtype=torch.long)
 eval_motion=torch.as_tensor(evalmotion,dtype=torch.float32,device=dev);caplens=torch.as_tensor(caplens,dtype=torch.long,device=dev)
 physical=eval_motion*torch.tensor(evalstd,device=dev)[None,None]+torch.tensor(evalmean,device=dev)[None,None]
 trainnorm=(physical-mn[None,None])/sd[None,None]
 p0=torch.load(P0,map_location='cpu',weights_only=False);init=torch.load(INIT,map_location='cpu',weights_only=False)
 model=model_state(p0,init).to(dev).eval();del init
 ckpath=root/f'arm_{a.arm}'/'checkpoint_001000.pt'
 ck=torch.load(ckpath,map_location='cpu',weights_only=False);base_state=model.state_dict()
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True);ae.eval().requires_grad_(False)
 p3=P3PosteriorConditioner(P3,ROOT/'configs/physmard_p3_scheme2_adaptation.json',dev)
 with torch.no_grad():text_cond=model.encode_text(list(caps));geometry,states=p3.sample(trainnorm,torch.as_tensor(lens,device=dev),text_cond,mn,sd)
 # Load official HumanML3D evaluator checkpoints from the existing MARDM installation.
 text_enc,motion_enc,movement_enc,clip_model=build_evaluators(67,'t2m',512,512,300,len(POS_enumerator),512,512,1024,str(EVAL_CKPTS),dev)
 for q in (text_enc,motion_enc,movement_enc,clip_model):q.to(dev).eval()
 physical_outputs=[];world_outputs=[];rows=[];semantic=[];real_emb=None
 for variant in ('raw','ema'):
  weights=ck[variant]
  for name,val in weights.items():base_state[name]=val.to(device=dev,dtype=base_state[name].dtype)
  model.load_state_dict(base_state,strict=True);model.eval()
  for mode in ('posterior_conditioned','text_only'):
   for gen_seed in a.seeds:
    torch.manual_seed(gen_seed);torch.cuda.manual_seed_all(gen_seed);np.random.seed(gen_seed)
    with torch.no_grad():
     z=model.generate(list(caps),torch.as_tensor(lens//4,device=dev),timesteps=18,cond_scale=4.5,temperature=1.,
        geometry=geometry if mode=='posterior_conditioned' else None,
        contact_states=states if mode=='posterior_conditioned' else None)
     decoded=ae.decode(z).float()
     if decoded.shape[-1]!=67 and decoded.shape[1]==67:decoded=decoded.transpose(1,2)
     phys=decoded*sd[None,None]+mn[None,None]
     world=recover_from_ric(phys,22)
    phys_np=phys.cpu().numpy().astype('f');world_np=world.cpu().numpy().astype('f')
    # Standard HumanML3D evaluator coordinates are re-normalized using its own statistics.
    evalgen=(phys-torch.tensor(evalmean,device=dev)[None,None])/torch.tensor(evalstd,device=dev)[None,None]
    with torch.no_grad():
     (et,em),(clip_t,clip_m)=build_eval_embeddings(text_enc,motion_enc,movement_enc,clip_model,
         torch.as_tensor(word,device=dev),torch.as_tensor(pos,device=dev),caplens,list(caps),evalgen,torch.as_tensor(lens,device=dev))
    if real_emb is None:
     with torch.no_grad():
      (_,real_emb),_=build_eval_embeddings(text_enc,motion_enc,movement_enc,clip_model,
         torch.as_tensor(word,device=dev),torch.as_tensor(pos,device=dev),caplens,list(caps),eval_motion,torch.as_tensor(lens,device=dev))
    # Paired text/motion measures, small-panel distribution measures are screening only.
    etn=et.detach().cpu().numpy();emn=em.detach().cpu().numpy();dist=euclidean_distance_matrix(etn,emn)
    rp_sorted=calculate_R_precision(etn,emn,top_k=3,sum_all=False)
    clip_cos=(torch.nn.functional.normalize(clip_t,dim=-1)*torch.nn.functional.normalize(clip_m,dim=-1)).sum(-1).cpu().numpy()
    matching_sorted=np.diag(dist)
    motion_order=np.argsort(lens.numpy())[::-1].copy()
    rp=np.empty_like(rp_sorted);rp[motion_order]=rp_sorted
    matching=np.empty_like(matching_sorted);matching[motion_order]=matching_sorted
    em_np=em.detach().cpu().numpy();re_np=real_emb.detach().cpu().numpy()
    fid=float('nan')
    try:
     mu1,cov1=calculate_activation_statistics(re_np);mu2,cov2=calculate_activation_statistics(em_np);fid=float(calculate_frechet_distance(mu1,cov1,mu2,cov2))
    except Exception:pass
    div=float(calculate_diversity(em_np,min(20,n-1))) if n>1 else float('nan')
    for i in range(n):
     nn=int(lens[i]);ss=states[i].detach().cpu().numpy();gg=geometry[i].detach().cpu().numpy().reshape(2,6)
     metr=geom_metrics(world_np[i],nn,ss if mode=='posterior_conditioned' else None,gg if mode=='posterior_conditioned' else None)
     rows.append(dict(arm=a.arm,weight_variant=variant,condition_mode=mode,seed=gen_seed,motion_id=ids[i],caption=caps[i],length_frames=nn,
       r_precision_top1=int(rp[i,0]),r_precision_top2=int(rp[i,1]),r_precision_top3=int(rp[i,2]),matching_distance=float(matching[i]),clip_cosine=float(clip_cos[i]),small_panel_fid=fid,diversity_embedding=div,**metr))
    semantic.append(dict(arm=a.arm,weight_variant=variant,condition_mode=mode,seed=gen_seed,n=n,r_precision_top1=float(rp[:,0].mean()),r_precision_top2=float(rp[:,1].mean()),r_precision_top3=float(rp[:,2].mean()),matching_distance=float(matching.mean()),clip_cosine=float(clip_cos.mean()),small_panel_fid=fid,diversity_embedding=div))
    physical_outputs.append(phys_np);world_outputs.append(world_np)
    print(json.dumps(semantic[-1]),flush=True)
 with (out/'per_motion.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'summary.json').write_text(json.dumps(dict(arm=a.arm,device=torch.cuda.get_device_name(dev),checkpoint=str(ckpath),checkpoint_sha256=sha(ckpath),p0_sha256=sha(P0),initializer_sha256=sha(INIT),ae_sha256=sha(AE_PATH),p3_sha256=sha(P3),evaluator_text_motion_sha256=sha(EVAL_CKPTS/'t2m/text_mot_match/model/finest.tar'),evaluator_clip_sha256=sha(EVAL_CKPTS/'t2m/text_mot_match_clip/model/finest.tar'),panel_ids=ids,seeds=a.seeds,settings=dict(mar=18,cfg=4.5,temperature=1.,correction_enabled=False),semantic=semantic,limitations='32 validation prompts, two seeds, small-panel FID is exploratory; text-only has no physical plan, posterior-conditioned uses frozen P3 conditions from the same validation references.'),indent=2)+'\n')
 sample_configs=np.array([f'{v}|{m}|{s}' for v in ('raw','ema') for m in ('posterior_conditioned','text_only') for s in a.seeds])
 np.savez_compressed(out/'generated_motions.npz',generated_physical=np.stack(physical_outputs),world_joints=np.stack(world_outputs),sample_configs=sample_configs,motion_ids=np.array(ids),captions=np.array(caps),lengths=lens.numpy(),geometry=geometry.detach().cpu().numpy(),contact_states=states.detach().cpu().numpy(),seeds=np.array(a.seeds),generated_axes=np.array(['sample_config','motion','frame','feature_or_joint','xyz']),motion_axes=np.array(['motion','frame','feature_or_joint','xyz']))

def build_eval_embeddings(text_enc,motion_enc,movement_enc,clip_model,word,pos,caplens,caps,motions,lens):
 with torch.no_grad():
  word=word.float();pos=pos.float();motions=motions.float()
  clip_et=clip_model.encode_text(caps);clip_em=clip_model.encode_motion(motions.clone(),lens);clip_em=clip_em/clip_em.norm(dim=1,keepdim=True);clip_et=clip_et/clip_et.norm(dim=1,keepdim=True)
  order=np.argsort(lens.detach().cpu().numpy())[::-1].copy();order_t=torch.as_tensor(order,device=motions.device)
  mot=motions[order_t];lens2=lens[order_t];movements=movement_enc(mot).detach();motion_embedding=motion_enc(movements,lens2//4)
  text_embedding=text_enc(word,pos,caplens)[order_t]
 return (text_embedding,motion_embedding),(clip_et,clip_em)
if __name__=='__main__':main()
