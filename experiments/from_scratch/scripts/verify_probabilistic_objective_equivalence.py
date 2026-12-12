#!/usr/bin/env python3
"""Integration check: probabilistic modes A/B preserve existing VLB and physics losses."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[3];EXP=ROOT/'experiments'/'from_scratch';OUT=EXP/'diagnostics'/'probabilistic_trajectory_likelihood'
CK=Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar');AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')

def main():
 dev=torch.device('cuda:0');torch.cuda.set_device(dev);torch.set_num_threads(4);sys.path.insert(0,str(ROOT));sys.path.extend(['/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f','/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'])
 from models.MARDM import MARDM_models
 from models.AE import AE_models
 from models.endpoint_reconstruction import EndpointPhysicalObjective,infer_coherent_b6_supervision,recover_from_ric_torch
 from models.probabilistic_endpoint_objective import ProbabilisticEndpointObjective
 from original_raw_B6_source.inference import load_model as load_b6_model
 b=importlib.util.spec_from_file_location('stage5eqbase',EXP/'scripts/run_stage5_denoiser_validation.py');base=importlib.util.module_from_spec(b);sys.modules[b.name]=base;b.loader.exec_module(base)
 motion,lengths,norm,items,cal,ev,tm,ts=base.prepare(dev);inds=list(range(8));M=8
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=True).to(dev);ck=torch.load(CK,map_location='cpu',weights_only=False);model.load_state_dict(ck['ema_mardm'],strict=False);model.eval()
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval();ae.requires_grad_(False)
 x=torch.as_tensor(norm[inds],device=dev);lat=ae.encode(x);captions=[items[i]['caption'] for i in inds];lens=torch.as_tensor(lengths[inds]//4,device=dev,dtype=torch.long)
 b6=load_b6_model('cpu',checkpoint='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt').eval();ui=base.load_ui();cfg=ui.Config(name='objective_equivalence',arm='unrestricted');sup=[]
 for ii,i in enumerate(inds):
  j=recover_from_ric_torch(torch.as_tensor(motion[i][None]))[0].numpy();sup.append(infer_coherent_b6_supervision(b6,ui,j[:lengths[i]],cfg,seed=77000+i))
 mean=torch.as_tensor(np.load(DATA/'Mean.npy'),device=dev) if False else torch.tensor(np.load('/disk4/jaehoon/HumanML3D/Mean.npy'),device=dev)
 std=torch.tensor(np.load('/disk4/jaehoon/HumanML3D/Std.npy'),device=dev)
 oldB=EndpointPhysicalObjective(model,ae,mean,std,mode='B',sigma_vel_sq=8.793241e-7,endpoint_subset_size=8,norm_scale=10240.)
 oldC=EndpointPhysicalObjective(model,ae,mean,std,mode='C',sigma_vel_sq=8.793241e-7,endpoint_subset_size=8,norm_scale=10240.,vel_duration_mode='pooled')
 newA=ProbabilisticEndpointObjective(model,ae,mean,std,mode='A',endpoint_subset_size=8,norm_scale=10240.)
 newB=ProbabilisticEndpointObjective(model,ae,mean,std,mode='B',endpoint_subset_size=8,norm_scale=10240.)
 t=torch.zeros(M,dtype=torch.long,device=dev);probs=torch.ones(50,device=dev);noise=torch.randn((M,lat.shape[2],lat.shape[1]),device=dev);motion_t=torch.as_tensor(norm[inds],device=dev)
 params=[p for p in model.parameters() if p.requires_grad];results={}
 def run(obj,mode,sups):
  torch.manual_seed(42217);torch.cuda.manual_seed_all(42217)
  loss,info=obj(lat,captions,lens,supervision=sups,t_seq=t,noise_seq=noise,timestep_probs=probs,**({'recorded_motion':motion_t} if isinstance(obj,ProbabilisticEndpointObjective) else {}))
  gs=torch.autograd.grad(loss,params,allow_unused=True)
  return loss.detach(),info,{n:None if g is None else g.detach().clone() for n,g in zip([n for n,p in model.named_parameters() if p.requires_grad],gs)}
 pairs=[('legacy_vlb_only',oldB,newA,None),('legacy_vlb_physics',oldC,newB,sup)]
 for name,old,new,ss in pairs:
  ol,oi,og=run(old,'',ss);nl,ni,ng=run(new,'',ss)
  sq=torch.zeros((),device=dev,dtype=torch.float64);base_sq=torch.zeros_like(sq);dot=torch.zeros_like(sq);maxabs=0.
  for k in og:
   if og[k] is None or ng[k] is None:continue
   a=og[k].double();bb=ng[k].double();sq+=(a-bb).square().sum();base_sq+=a.square().sum();dot+=(a*bb).sum();maxabs=max(maxabs,float((a-bb).abs().max()))
  results[name]={'legacy_loss':float(ol),'new_loss':float(nl),'absolute_loss_difference':float((ol-nl).abs()),'gradient_relative_l2_difference':float((sq.sqrt()/base_sq.sqrt()).item()),'gradient_cosine':float((dot/(base_sq*sum((ng[k].double().square().sum() for k in ng if ng[k] is not None),torch.zeros((),device=dev,dtype=torch.float64))).sqrt()).item()),'gradient_max_abs_difference':maxabs,'legacy_info':{k:float(v) for k,v in oi.items() if torch.is_tensor(v) and v.numel()==1},'new_info':{k:float(v) for k,v in ni.items() if torch.is_tensor(v) and v.numel()==1}}
 for mode in ['C','D','E']:
  obj=ProbabilisticEndpointObjective(model,ae,mean,std,mode=mode,alpha=129.76040575127476,beta=92720.4348400563,sigma_vel_sq=8.793241e-7,endpoint_subset_size=8,norm_scale=10240.)
  torch.manual_seed(42217);torch.cuda.manual_seed_all(42217)
  loss,info=obj(lat,captions,lens,recorded_motion=motion_t,supervision=sup,t_seq=t,noise_seq=noise,timestep_probs=probs)
  gg=torch.autograd.grad(loss,params,allow_unused=True)
  gn=torch.sqrt(sum((g.detach().float().square().sum() for g in gg if g is not None),torch.zeros((),device=dev)))
  results[f'new_mode_{mode}']={'loss':float(loss.detach()),'finite_loss':bool(torch.isfinite(loss)),'finite_gradient_norm':bool(torch.isfinite(gn)),'gradient_norm':float(gn),'components':{k:float(v.detach()) for k,v in info.items() if k in ('vlb_nats','trajectory_nll','physics_nll')}}
 out={'checkpoint':str(CK),'step':ck['total_it'],'batch_size':M,'timestep':'all t=0; weight 1 for this focused equivalence fixture','sigma_vel_sq':8.793241e-7,'device':torch.cuda.get_device_name(dev),'results':results,'pass':all(results[k]['absolute_loss_difference']<1e-5 and results[k]['gradient_relative_l2_difference']<1e-5 and results[k]['gradient_cosine']>0.99999 for k in ('legacy_vlb_only','legacy_vlb_physics')) and all(results[f'new_mode_{m}']['finite_loss'] and results[f'new_mode_{m}']['finite_gradient_norm'] for m in 'CDE')}
 (OUT/'legacy_loss_equivalence.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
