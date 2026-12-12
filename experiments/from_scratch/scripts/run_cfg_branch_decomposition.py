#!/usr/bin/env python3
"""Fixed-noisy-input conditional/unconditional branch and nonlinear decoder audit."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace');sys.path.insert(0,str(ROOT));OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_origin';OUT.mkdir(exist_ok=True)
from models.MARDM import MARDM_models,cosine_schedule
from models.AE import AE_models
SUBSET=ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json';REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz');AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
MODELS={'Original_pretrained':(Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar'),False),'C_VLB_physics':(Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'),True)}
REP_POS=(0,3,35,61);PASSES=(0,3,7,17);INNER=(0,24,49);SCALES=(0.,1.,2.,3.,4.5);FPS=20.

def seed_all(s):np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def prediction_to_x0(diff,x,t,pred,param):return pred if param=='direct_x0' else diff._predict_xstart_from_eps(x,t,pred)
def decode_mix(ae,base,mask,coords,u,c,w,mean,std):
 full=base.clone();full[coords[:,0],coords[:,1]]=u+w*(c-u)
 dec=ae.decode(full.permute(0,2,1)).float().cpu().numpy();phys=dec*std+mean
 return phys

def run_recorded(model,ae,rows,phys_ref,train_mean,train_std,device,param):
 # Encode clean reference motions and define a deterministic native-shaped MAR masking trajectory.
 x=np.zeros((len(rows),max(r['frames'] for r in rows),67),np.float32);lengths=np.asarray([int(r['frames']) for r in rows]);
 for i,L in enumerate(lengths):x[i,:L]=(phys_ref[i,:L]-train_mean)/train_std
 pad=(-x.shape[1])%4
 if pad:x=np.pad(x,((0,0),(0,pad),(0,0)),mode='edge')
 xt=torch.as_tensor(x,device=device);z0=ae.encode(xt).permute(0,2,1).detach();B,L,D=z0.shape;mlens=torch.as_tensor(lengths//4,device=device);valid=torch.arange(L,device=device)[None]<mlens[:,None];padding=~valid
 cond=model.encode_text([r['caption'] for r in rows]);seed_all(712046);schedule=torch.where(padding,1e5,torch.rand_like(padding,dtype=torch.float));results=[]
 with torch.no_grad():
  branches=[]
  for p in PASSES:
   tt=torch.linspace(0,1,18,device=device)[p];nmask=torch.round(cosine_schedule(tt)*mlens).clamp(min=1);order=schedule.argsort(1);ranks=order.argsort(1);mask=(ranks<nmask[:,None])&valid
   base=torch.where(mask[:,:,None],model.mask_latent.repeat(B,L,1),z0)
   cc=model.forward(base,cond,padding);uu=model.forward(base,cond,padding,force_mask=True)
   coords=torch.nonzero(mask,as_tuple=False);token=z0[coords[:,0],coords[:,1]]
   for ri in INNER:
    ti=49-ri;t=torch.full((len(coords),),ti,dtype=torch.long,device=device);g=torch.Generator(device=device).manual_seed(700000+1000*p+ti)
    noise=torch.randn(token.shape,generator=g,device=device,dtype=token.dtype);xtok=model.DiffMLPs.gen_diffusion.q_sample(token,t,noise=noise)
    cctx=cc[coords[:,0],coords[:,1]];uctx=uu[coords[:,0],coords[:,1]]
    pc=model.DiffMLPs.net(xtok,t,cctx);pu=model.DiffMLPs.net(xtok,t,uctx)
    xc=prediction_to_x0(model.DiffMLPs.gen_diffusion,xtok,t,pc,param);xu=prediction_to_x0(model.DiffMLPs.gen_diffusion,xtok,t,pu,param)
    branches.append({'context':'recorded','outer_pass':p+1,'inner_reverse_index':ri,'timestep':ti,'base_latents':base.detach().cpu().half().numpy(),'mask':mask.detach().cpu().numpy().astype(np.uint8),'coords':coords.detach().cpu().numpy().astype(np.int16),'x0_u':xu.detach().cpu().half().numpy(),'x0_c':xc.detach().cpu().half().numpy()})
    for w in SCALES:
     ph=decode_mix(ae,base,mask,coords,xu,xc,w,train_mean,train_std)
     results.append({'context':'recorded','outer_pass':p+1,'inner_reverse_index':ri,'timestep':ti,'w':w,'physical_motions':ph,'base_clean_physical':phys_ref.copy(),'motion_indices':list(range(B))})
 return results,branches

def run_generated(model,ae,rows,train_mean,train_std,device,param,model_name):
 # Native cfg=4.5 generation; capture actual outer-context tensors and conditional/unconditional denoiser branch outputs.
 B=len(rows);lengths=np.asarray([int(r['frames']) for r in rows]);mlens=torch.as_tensor(lengths//4,device=device);caps=[r['caption'] for r in rows];selected={};outer_saved={};branch_saved={};holder={'outer':-1,'inner':0,'base':None,'mask':None};orig_fw=model.forward_with_CFG;orig_f=model.DiffMLPs.net.forward
 def fw(latents,cond_vector,padding_mask,cfg=3,mask=None,force_mask=False,hard_pseudo_reorder=False):
  holder['outer']+=1;holder['inner']=0;holder['base']=latents.detach().clone();holder['mask']=mask.detach().clone();return orig_fw(latents,cond_vector,padding_mask,cfg,mask,force_mask,hard_pseudo_reorder)
 def fwd(x,t,c):
  out=orig_f(x,t,c);outer=holder['outer'];ri=holder['inner'];holder['inner']+=1
  if outer in PASSES and ri in INNER and x.shape[0]%2==0:
   n=x.shape[0]//2;coords=torch.nonzero(holder['mask'],as_tuple=False);pred_c=out[:n];pred_u=out[n:];xt=x[:n];tt=t[:n]
   xc=prediction_to_x0(model.DiffMLPs.gen_diffusion,xt,tt,pred_c,param);xu=prediction_to_x0(model.DiffMLPs.gen_diffusion,xt,tt,pred_u,param)
   base=holder['base'];mask=holder['mask']
   branch_saved[(outer+1,ri)]={'context':'generated_native_CFG4.5','outer_pass':outer+1,'inner_reverse_index':ri,'timestep':int(tt[0].item()),'base_latents':base.detach().cpu().half().numpy(),'mask':mask.detach().cpu().numpy().astype(np.uint8),'coords':coords.detach().cpu().numpy().astype(np.int16),'x0_u':xu.detach().cpu().half().numpy(),'x0_c':xc.detach().cpu().half().numpy()}
   for w in SCALES:
    ph=decode_mix(ae,base,mask,coords,xu,xc,w,train_mean,train_std)
    key=(outer+1,ri,w);selected[key]=ph
  return out
 def cb(state):
  p=int(state['iteration'])+1
  if p in (1,4,8,12,18):
   norm=ae.decode(state['latents'].permute(0,2,1)).float().cpu().numpy();outer_saved[p]=norm*train_std+train_mean
 model.forward_with_CFG=fw;model.DiffMLPs.net.forward=fwd
 seed_all(712046)
 with torch.inference_mode():lat=model.generate(caps,mlens,timesteps=18,cond_scale=4.5,temperature=1.,hard_pseudo_reorder=False,iteration_callback=cb)
 model.forward_with_CFG=orig_fw;model.DiffMLPs.net.forward=orig_f
 assert holder['outer']==17 and len(selected)==len(PASSES)*len(INNER)*len(SCALES),(holder['outer'],len(selected))
 return ([{'context':'generated_native_CFG4.5','outer_pass':p,'inner_reverse_index':ri,'timestep':49-ri,'w':w,'physical_motions':selected[(p,ri,w)],'motion_indices':list(range(B))} for p in (1,4,8,18) for ri in INNER for w in SCALES],outer_saved,list(branch_saved.values()))

def main():
 torch.set_num_threads(4);device=torch.device('cuda:0');torch.cuda.set_device(device);rows0=json.loads(SUBSET.read_text());rows=[rows0[i] for i in REP_POS];tr_mean,tr_std=np.load('/disk4/jaehoon/HumanML3D/Mean.npy'),np.load('/disk4/jaehoon/HumanML3D/Std.npy');evm,evs=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'),np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy');refz=np.load(REF,allow_pickle=False);idx=np.asarray([r['panel_index'] for r in rows]);ref_eval=refz['normalized_motions'][idx].astype(np.float32);phys_ref=np.zeros_like(ref_eval)
 for i,r in enumerate(rows):phys_ref[i,:int(r['frames'])]=ref_eval[i,:int(r['frames'])]*evs+evm
 ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval().to(device);allout=[];allbranches=[];manifest={'representative_rows':rows,'outer_passes':[1,4,8,18],'reverse_indices':[0,24,49],'guidance_scales':list(SCALES),'seed':712046,'inner_steps':50,'context_definitions':'recorded: clean reference unmasked MAR context; generated: native CFG4.5 MARDM intermediate context captured before each actual outer inner-DDPM call','fixed_noise':'same q_sample epsilon across each conditional/unconditional branch at matched recorded context; generated branch values captured from same native noisy state and MAR context'}
 for name,(path,z0) in MODELS.items():
  ck=torch.load(path,map_location='cpu',weights_only=False);param='direct_x0' if z0 else 'epsilon';model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=z0).to(device).eval();model.load_state_dict(ck['ema_mardm'],strict=False)
  a,ar=run_recorded(model,ae,rows,phys_ref,tr_mean,tr_std,device,param);b,outer,br=run_generated(model,ae,rows,tr_mean,tr_std,device,param,name);allout.extend([{'model':name,**x} for x in a+b]);allbranches.extend([{'model':name,**x} for x in ar+br]);
  for p,phys in outer.items():allout.append({'model':name,'context':'generated_outer_progression','outer_pass':p,'physical_motions':phys,'motion_indices':list(range(len(rows)))})
  print(name,'branch contexts complete',len(a),len(b),'outer',list(outer),flush=True)
  del model,ck;torch.cuda.empty_cache()
 # Store compact float16 arrays plus metadata; output units are unstandardized HumanML3D physical coordinates.
 keys=[];arr=[]
 for row in allout:keys.append({k:v for k,v in row.items() if k not in ('physical_motions','base_clean_physical')});arr.append(row['physical_motions'].astype(np.float16))
 np.savez_compressed(OUT/'branch_decomposition_representatives.npz',metadata_json=np.asarray(json.dumps(keys)),physical_motions=np.stack(arr),recorded_reference_physical=phys_ref.astype(np.float32),motion_ids=np.asarray([r['motion_id'] for r in rows]),captions=np.asarray([r['caption'] for r in rows]))
 bm=[];bb=[];counts=[]
 for r in allbranches:
  counts.append(len(r['coords']));bm.append({k:v for k,v in r.items() if k not in ('base_latents','mask','coords','x0_u','x0_c')});bb.append(r)
 offsets=np.r_[0,np.cumsum(counts)].astype(np.int64);joined_coords=np.concatenate([r['coords'] for r in bb],axis=0);joined_u=np.concatenate([r['x0_u'] for r in bb],axis=0);joined_c=np.concatenate([r['x0_c'] for r in bb],axis=0)
 np.savez_compressed(OUT/'branch_latent_components.npz',metadata_json=np.asarray(json.dumps(bm)),base_latents=np.stack([r['base_latents'] for r in bb]),masks=np.stack([r['mask'] for r in bb]),offsets=offsets,coords=joined_coords,x0_unconditional=joined_u,x0_conditional=joined_c)
 (OUT/'branch_decomposition_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('saved branch array',len(keys),flush=True)
if __name__=='__main__':main()
