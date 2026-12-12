#!/usr/bin/env python3
"""Matched 64-panel CFG origin generation with exact Gaussian-noise replay."""
import hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace');sys.path.insert(0,str(ROOT))
from models.MARDM import MARDM_models
from models.AE import AE_models
OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_origin'; GEN=OUT/'generations'; GEN.mkdir(parents=True,exist_ok=True)
SUBSET=ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
MODELS={
 'Original_pretrained':(Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar'),False,'ema_mardm'),
 'A_native_MSE':(Path('/disk2/janine/endpoint_recon_preflight/arm_A_96500/latest.tar'),True,'ema_mardm'),
 'B_VLB':(Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar'),True,'ema_mardm'),
 'C_VLB_physics':(Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'),True,'ema_mardm'),
}
SCALES=(0.0,1.0,2.0,3.0,4.5);SEEDS=(712046,712047);DEVICE=torch.device('cuda:0')
class NoiseBank:
 def __init__(self,mode='capture',bank=None): self.mode=mode;self.bank={} if bank is None else bank;self.outer=-1;self.index=0;self.original_randn=torch.randn;self.original_like=torch.randn_like;self.logical_n=None
 def next_key(self,kind):
  k=(self.outer,self.index,kind);self.index+=1;return k
 def begin_outer(self,i):self.outer=i;self.index=0
 def begin_sample(self,n):self.logical_n=n
 def __enter__(self):
  def randn(*size,**kw):
   key=self.next_key('randn')
   if self.mode=='capture':
    x=self.original_randn(*size,**kw);self.bank[key]=x.detach().cpu();return x
   x=self.bank[key].to(device=kw.get('device',None) or DEVICE,dtype=kw.get('dtype',None) or torch.float32)
   assert tuple(x.shape)==tuple(size),(key,tuple(x.shape),tuple(size));return x
  def randn_like(x,*args,**kw):
   key=self.next_key('randn_like')
   if self.mode=='capture':
    y=self.original_like(x,*args,**kw);self.bank[key]=y.detach().cpu();return y
   y=self.bank[key].to(device=x.device,dtype=x.dtype)
   if y.shape[0]!=x.shape[0]:
    assert x.shape[0]==2*y.shape[0] and x.shape[1:]==y.shape[1:],(key,tuple(y.shape),tuple(x.shape))
    y=torch.cat([y,y],dim=0)
   assert tuple(y.shape)==tuple(x.shape),(key,tuple(y.shape),tuple(x.shape));return y
  torch.randn=randn;torch.randn_like=randn_like
  return self
 def __exit__(self,*exc):torch.randn=self.original_randn;torch.randn_like=self.original_like

def hash_file(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def bank_hash(bank):
 h=hashlib.sha256()
 for key,x in sorted(bank.items()):h.update(repr(key).encode());h.update(x.contiguous().numpy().tobytes())
 return h.hexdigest()
def install_replay(model,replay,holder):
 orig_cfg=model.forward_with_CFG;orig_sample=model.DiffMLPs.sample
 def fw(*args,**kwargs):
  holder['outer']+=1;replay.begin_outer(holder['outer']);return orig_cfg(*args,**kwargs)
 def sample(z,temperature=1.0,cfg=1.0):
  replay.begin_sample(z.shape[0]//(2 if cfg!=1.0 else 1));return orig_sample(z,temperature,cfg)
 model.forward_with_CFG=fw;model.DiffMLPs.sample=sample
 return orig_cfg,orig_sample
def main():
 torch.set_num_threads(4);torch.cuda.set_device(DEVICE)
 rows=sorted(json.loads(SUBSET.read_text()),key=lambda r:int(r['panel_index']));caps=[r['caption'] for r in rows];lengths=np.asarray([int(r['frames']) for r in rows],np.int32);mlens=torch.as_tensor(lengths//4,device=DEVICE)
 ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval().to(DEVICE)
 provenance={};models={}
 for name,(path,z0,key) in MODELS.items():
  ck=torch.load(path,map_location='cpu',weights_only=False);m=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=z0).to(DEVICE).eval();missing,unexpected=m.load_state_dict(ck[key],strict=False)
  assert all(k.startswith('clip_model.') for k in missing) and not unexpected,(name,missing,unexpected)
  for p in m.parameters():p.requires_grad_(False)
  models[name]=m;provenance[name]={'path':str(path),'sha256':hash_file(path),'bytes':path.stat().st_size,'total_it':int(ck.get('total_it',-1)),'epoch':int(ck.get('ep',-1)),'weights':key,'parameterization':'direct_x0' if z0 else 'epsilon','state_dict_missing':missing,'state_dict_unexpected':unexpected,'clip_source':'OpenAI CLIP ViT-B/32 frozen pretrained weights loaded by existing MARDM constructor','inner_steps':int(m.DiffMLPs.gen_diffusion.num_timesteps),'beta_schedule':'cosine, 50 steps'}
  del ck
 print('models loaded',[(k,v['total_it'],v['parameterization']) for k,v in provenance.items()],flush=True)
 manifest={'panel_path':str(SUBSET),'panel_n':len(rows),'motion_ids':[r['motion_id'] for r in rows],'panel_indices':[int(r['panel_index']) for r in rows],'captions':caps,'lengths_frames':lengths.tolist(),'outer_MAR_iterations':18,'inner_DDPM_steps':50,'CFG_scales':list(SCALES),'seeds':list(SEEDS),'temperature':1.0,'hard_pseudo_reorder':False,'noise_replay':'record native CFG=1 Gaussian tensors from official model; replay identical initial and reverse-process standard-normal tensors for all models/scales. For doubled CFG batches, the recorded N reverse noises are duplicated to 2N; the second half is discarded by forward_with_cfg on every denoiser call, so the effective sampled branch retains the native iid N noise law.','device':torch.cuda.get_device_name(DEVICE),'checkpoints':provenance,'runs':[]}
 for seed in SEEDS:
  bank=None
  for model_name in MODELS:
   model=models[model_name]
   scales=(1.0,0.0,2.0,3.0,4.5) if bank is None else SCALES
   for scale in scales:
    if bank is not None and scale==1.0 and model_name!='Original_pretrained':
     # still generate each model at every scale; cfg=1 is included in SCALES
     pass
    outpath=GEN/f'{model_name}_cfg{scale:g}_seed{seed}.npz'
    if outpath.exists() and bank is not None:
     manifest['runs'].append({'model':model_name,'scale':scale,'seed':seed,'path':str(outpath),'reused_existing_generation':True})
     continue
    seed_all(seed); holder={'outer':-1};replay=NoiseBank('capture' if bank is None else 'replay',bank)
    orig_cfg,orig_sample=install_replay(model,replay,holder)
    t0=time.time();order_holder={}
    def observe(state):
     if int(state['iteration'])==0:order_holder['order']=state['token_order'].detach().cpu().contiguous().numpy()
    with replay,torch.inference_mode():
     lat=model.generate(caps,mlens,timesteps=18,cond_scale=scale,temperature=1.0,hard_pseudo_reorder=False,iteration_callback=observe)
     decoded=ae.decode(lat).float().cpu().numpy()
    model.forward_with_CFG=orig_cfg;model.DiffMLPs.sample=orig_sample
    assert holder['outer']==17,(model_name,scale,holder['outer'])
    train_mean,train_std=np.load('/disk4/jaehoon/HumanML3D/Mean.npy'),np.load('/disk4/jaehoon/HumanML3D/Std.npy');phys=decoded*train_std+train_mean
    eval_mean,eval_std=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'),np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy');eval_norm=np.zeros((len(rows),int(lengths.max()),67),np.float32)
    for i,L in enumerate(lengths):eval_norm[i,:L]=(phys[i,:L]-eval_mean)/eval_std
    np.savez_compressed(outpath,latents=lat.detach().cpu().half().numpy(),train_normalized_motions=decoded.astype(np.float32),physical_motions=phys.astype(np.float32),eval_normalized_motions=eval_norm,lengths=lengths,motion_ids=np.asarray([r['motion_id'] for r in rows]),panel_indices=np.asarray([r['panel_index'] for r in rows]),captions=np.asarray(caps))
    run={'model':model_name,'scale':scale,'seed':seed,'path':str(outpath),'generation_s':time.time()-t0,'latent_sha256':hashlib.sha256(lat.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),'token_order_sha256':hashlib.sha256(order_holder['order'].tobytes()).hexdigest(),'noise_bank_sha256':bank_hash(replay.bank),'noise_draws':len(replay.bank),'noise_shapes':[{'key':[int(k[0]),int(k[1]),k[2]],'shape':list(v.shape)} for k,v in replay.bank.items()] if bank is None else None}
    manifest['runs'].append(run);print(f"{model_name} CFG {scale} seed {seed} done ({run['generation_s']:.1f}s), {run['noise_draws']} noise draws",flush=True)
    if bank is None:
     bank=replay.bank
     # Verify an independent deterministic replay of the native conditional path on this exact seed.
     seed_all(seed);holder={'outer':-1};verify=NoiseBank('replay',bank);install_replay(model,verify,holder)
     with verify,torch.inference_mode():lat2=model.generate(caps,mlens,timesteps=18,cond_scale=1.,temperature=1.,hard_pseudo_reorder=False)
     model.forward_with_CFG=orig_cfg;model.DiffMLPs.sample=orig_sample
     assert torch.equal(lat,lat2),f'CFG=1 replay did not exactly reproduce native conditional output for seed {seed}'
     manifest.setdefault('replay_parity',[]).append({'seed':seed,'native_vs_replay_cfg1_latents_bitwise_equal':True,'max_abs_difference':float((lat-lat2).abs().max())})
  (OUT/'generation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
  # Keep replay tensors only in memory; recreate them from the recorded native conditional path on rerun.
  del bank
 (OUT/'generation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('generation panel complete',flush=True)
if __name__=='__main__':main()
