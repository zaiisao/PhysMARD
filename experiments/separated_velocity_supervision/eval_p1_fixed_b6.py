#!/usr/bin/env python3
"""Fixed-reference B6 scoring for selected P1 decoder corrections (t=0,24)."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact.inference import load_model as load_b6_model, sample_support_height_posterior
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch, sticking_velocity_nll
from experiments.separated_velocity_supervision.run_p1_decoder_corrections import (
 BASE_CKPT,AE_CKPT,DATA_ROOT,PANEL,NOISE_BASE,BUDGETS,MASKS,source_cluster,split_clusters,
 deterministic_query,objective_vectors,sha256)
from experiments.separated_velocity_supervision.velocity_components import FEET

OBJ=('B_world_foot','E_root_plus_relative_foot','F_hybrid_foot','B_gaussian','E_gaussian','F_gaussian')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');ap.add_argument('--batch-size',type=int,default=8)
 ap.add_argument('--limit',type=int,default=0,help='small smoke-test panel prefix; zero uses all 64 motions')
 ap.add_argument('--output',type=Path,default=ROOT/'experiments/separated_velocity_supervision/results/p1_b6')
 ap.add_argument('--seed',type=int,default=8137);ap.add_argument('--b6',type=Path,default=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt'))
 a=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required; refusing CPU fallback')
 device=torch.device(a.device);torch.cuda.set_device(device);torch.set_num_threads(2)
 panel=np.load(PANEL,allow_pickle=False);norm=panel['normalized_motions'].astype(np.float32);lengths=panel['lengths'].astype(np.int32);captions=panel['captions'].astype(str);keys=panel['loader_keys'].astype(str);splits=split_clusters(keys)
 if a.limit:norm,lengths,captions,keys=norm[:a.limit],lengths[:a.limit],captions[:a.limit],keys[:a.limit];splits=split_clusters(keys)
 mean=torch.as_tensor(np.load(DATA_ROOT/'Mean.npy').astype(np.float32),device=device);std=torch.as_tensor(np.load(DATA_ROOT/'Std.npy').astype(np.float32),device=device)
 aeck=torch.load(AE_CKPT,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(aeck['ae'],strict=True);ae.to(device).eval().requires_grad_(False);del aeck
 cp=torch.load(BASE_CKPT,map_location='cpu',weights_only=False);model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',use_kl=False,contact_conditioning=False).to(device).eval().requires_grad_(False);model.load_state_dict(cp['ema_mardm'],strict=False);del cp
 b6=load_b6_model(device,checkpoint=a.b6).eval().requires_grad_(False)
 x=torch.as_tensor(norm,device=device);lens=torch.as_tensor(lengths,device=device,dtype=torch.long)
 with torch.no_grad():
  zref=ae.encode(x).permute(0,2,1).contiguous().float();valid=torch.arange(zref.shape[1],device=device)[None]<(lens//4)[:,None];zref=torch.where(valid[...,None],zref,torch.zeros_like(zref));txt=model.encode_text(list(captions))
  physical=x*std+mean;frame=torch.arange(196,device=device)[None,:,None]<lens[:,None,None];physical=torch.where(frame,physical,torch.zeros_like(physical));jref=recover_from_ric_torch(physical)
 supervision=[]
 for i,n in enumerate(lengths):
  jr=jref[i,:int(n)].detach().cpu().numpy()
  with torch.random.fork_rng(devices=[device.index]):
   torch.manual_seed(a.seed+i*7919);supervision.append(sample_support_height_posterior(jr,b6))
 out=[]
 for mode in MASKS:
  query=deterministic_query(lengths//4,zref.shape[1],mode,device)
  for timestep in (0,24):
   for rep in (0,1):
    for start in range(0,len(lengths),a.batch_size):
     end=min(start+a.batch_size,len(lengths));qb=query[start:end];zb=zref[start:end];inp=zb.clone();inp[qb]=model.mask_latent.reshape(1,512)
     with torch.no_grad():cond=model.forward(inp,txt[start:end],~valid[start:end],force_mask=False)
     sid,pos=torch.nonzero(qb,as_tuple=True);target=zb[sid,pos];eps=[]
     for bi,gi in enumerate(range(start,end)):
      g=torch.Generator(device=device).manual_seed(NOISE_BASE+rep*1000003+gi*1009)
      eps.append(torch.randn(zref.shape[1:],device=device,generator=g)[pos[sid==bi]])
     eps=torch.cat(eps,0);t=torch.full((len(pos),),timestep,device=device,dtype=torch.long);xt=model.DiffMLPs.train_diffusion.q_sample(target,t,noise=eps);pred=model.DiffMLPs.net(xt,t,cond[sid,pos]);x0=model.DiffMLPs.train_diffusion._predict_xstart_from_eps(xt,t,pred)
     zhat=zb.clone().reshape(-1,512);flatidx=sid*zref.shape[1]+pos;zhat.index_copy_(0,flatidx,x0);zhat=zhat.view_as(zb)
     with torch.no_grad():
      basefeat=ae.decode(zhat.permute(0,2,1))*std+mean;basej=recover_from_ric_torch(basefeat)
     losses,met=objective_vectors(basej,jref[start:end],lens[start:end])
     # Same calibration is loaded from the P1 fit; no held-out fitting.
     calibration=json.loads((ROOT/'experiments/separated_velocity_supervision/results/p1/calibration.json').read_text())
     from experiments.separated_velocity_supervision.run_p1_decoder_corrections import gaussian_objective
     nll=gaussian_objective(met,calibration,None,device,basej.dtype);losses.update(nll)
     zvar=zhat.detach().requires_grad_(True);decoded=ae.decode(zvar.permute(0,2,1))*std+mean;joints=recover_from_ric_torch(decoded)
     lv,mm=objective_vectors(joints,jref[start:end],lens[start:end]);ln=gaussian_objective(mm,calibration,None,device,joints.dtype);lv.update(ln)
     grads={name:torch.autograd.grad(lv[name].sum(),zvar,retain_graph=i<len(OBJ)-1)[0].detach()*qb.unsqueeze(-1) for i,name in enumerate(OBJ)}
     err=((zvar.detach()-zb)*qb.unsqueeze(-1)).reshape(len(zb),-1);en=err.norm(dim=1)
     candidates=[];meta=[]
     for name in OBJ:
      g=grads[name];gn=g.reshape(len(zb),-1).norm(dim=1).clamp_min(1e-30);unit=g/gn[:,None,None]
      for frac in BUDGETS:
       candidates.append(zhat.detach()-unit*(en*frac)[:,None,None]*qb.unsqueeze(-1));meta.append((name,frac))
     stack=torch.stack(candidates,1).reshape(-1,zref.shape[1],512)
     with torch.no_grad():
      featc=ae.decode(stack.permute(0,2,1))*std+mean;jc=recover_from_ric_torch(featc).reshape(len(zb),len(meta),196,22,3)
     for bi,gi in enumerate(range(start,end)):
      n=int(lengths[gi]);
      for tag,joints_i,budget,obj in [('A_uncorrected',basej[bi],0.,'A_uncorrected')]:
       b6nll,cov=sticking_velocity_nll(joints_i,supervision[gi],n)
       out.append({'motion_index':gi,'loader_key':str(keys[gi]),'source_cluster':source_cluster(keys[gi]),'split':splits[gi],'mask_mode':mode,'timestep':timestep,'replication':rep,'objective':obj,'budget_fraction':budget,'b6_fixed_reference_sticking_nll_nats':float(b6nll),'episodes':cov['episodes'],'transitions':cov['transitions']})
      for oi,(name,frac) in enumerate(meta):
       b6nll,cov=sticking_velocity_nll(jc[bi,oi],supervision[gi],n)
       out.append({'motion_index':gi,'loader_key':str(keys[gi]),'source_cluster':source_cluster(keys[gi]),'split':splits[gi],'mask_mode':mode,'timestep':timestep,'replication':rep,'objective':name,'budget_fraction':frac,'b6_fixed_reference_sticking_nll_nats':float(b6nll),'episodes':cov['episodes'],'transitions':cov['transitions']})
    print(json.dumps({'mode':mode,'timestep':timestep,'rep':rep,'rows':len(out)}),flush=True)
 a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'fixed_reference_b6.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
 manifest={'method':'Frozen B6 normalized sticking-velocity NLL scored on coherent support paths sampled once from each ground-truth reference motion and then held fixed for every correction','device':torch.cuda.get_device_name(device),'checkpoint_sha256':sha256(BASE_CKPT),'ae_sha256':sha256(AE_CKPT),'b6_sha256':sha256(a.b6),'panel_sha256':sha256(PANEL),'support_sample_seed':a.seed,'noise_seed_rule':'271214 + rep*1000003 + motion_index*1009','panel_count':len(lengths),'panel_limit':a.limit or 64,'timesteps':[0,24],'masks':list(MASKS),'replications':[0,1],'objectives':list(OBJ),'rows':len(out),'limitations':'B6 scored only at t=0 and t=24; no contact re-inference on predictions. Independent geometry and temporal metrics remain in P1 results.'}
 (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps({'complete':True,'rows':len(out),'output':str(a.output)},indent=2),flush=True)
if __name__=='__main__':main()
