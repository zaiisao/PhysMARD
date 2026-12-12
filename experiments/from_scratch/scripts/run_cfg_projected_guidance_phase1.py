#!/usr/bin/env python3
"""Matched 256-item CFG screen with replayed noise; inference only."""
from __future__ import annotations
import hashlib, json, random, time, sys
from pathlib import Path
import argparse
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_projected_guidance/phase1_256'
GEN=OUT/'generations';GEN.mkdir(parents=True,exist_ok=True)
PANEL=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json'
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
MODELS={
 'Original_pretrained':(Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar'),False,'ema_mardm'),
 'B_VLB':(Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar'),True,'ema_mardm'),
 'C_VLB_physics':(Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar'),True,'ema_mardm'),
}
SCALES=(1.,1.25,1.5,2.,3.,4.5);SEEDS=(712046,712047);CHUNK=64;DEVICE=torch.device('cuda:0')

class NoiseBank:
 def __init__(self,mode='capture',bank=None):
  self.mode=mode;self.bank={} if bank is None else bank;self.outer=-1;self.index=0;self.rn=torch.randn;self.rnl=torch.randn_like
 def begin_outer(self,i):self.outer=i;self.index=0
 def key(self,kind):k=(self.outer,self.index,kind);self.index+=1;return k
 def __enter__(self):
  def randn(*size,**kw):
   k=self.key('randn')
   if self.mode=='capture':x=self.rn(*size,**kw);self.bank[k]=x.detach().cpu();return x
   x=self.bank[k].to(device=kw.get('device',None) or DEVICE,dtype=kw.get('dtype',None) or torch.float32)
   assert tuple(x.shape)==tuple(size),(k,tuple(x.shape),tuple(size));return x
  def randn_like(x,*args,**kw):
   k=self.key('randn_like')
   if self.mode=='capture':y=self.rnl(x,*args,**kw);self.bank[k]=y.detach().cpu();return y
   y=self.bank[k].to(device=x.device,dtype=x.dtype)
   if y.shape[0]!=x.shape[0]:
    assert x.shape[0]==2*y.shape[0] and x.shape[1:]==y.shape[1:],(k,tuple(y.shape),tuple(x.shape));y=torch.cat([y,y],0)
   assert tuple(y.shape)==tuple(x.shape),(k,tuple(y.shape),tuple(x.shape));return y
  torch.randn=randn;torch.randn_like=randn_like;return self
 def __exit__(self,*exc):torch.randn=self.rn;torch.randn_like=self.rnl

def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def hash_bank(bank):
 h=hashlib.sha256()
 for k,x in sorted(bank.items()):h.update(repr(k).encode());h.update(x.contiguous().numpy().tobytes())
 return h.hexdigest()
def hash_file(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 global OUT,GEN
 parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=0,help='optional leading-panel smoke subset; default is all 256');parser.add_argument('--output',default='',help='optional output directory');parser.add_argument('--chunks',default='',help='comma-separated panel chunk IDs; default is all chunks');args=parser.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in project Python environment')
 if args.output:OUT=Path(args.output);GEN=OUT/'generations';GEN.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4);torch.cuda.set_device(DEVICE)
 sys.path.insert(0,str(ROOT));from models.MARDM import MARDM_models;from models.AE import AE_models
 panel=json.loads(PANEL.read_text())['items'];panel=sorted(panel,key=lambda r:int(r['panel_index']))
 if args.limit:panel=panel[:args.limit]
 rows=[]
 for name,(path,z0,key) in MODELS.items():
  ck=torch.load(path,map_location='cpu',weights_only=False)
  m=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',diffmlps_predict_xstart=z0).to(DEVICE).eval()
  missing,unexpected=m.load_state_dict(ck[key],strict=False)
  assert all(x.startswith('clip_model.') for x in missing) and not unexpected
  for p in m.parameters():p.requires_grad_(False)
  rows.append((name,m))
  print('loaded',name,'total_it',ck.get('total_it'),'parameterization','direct_x0' if z0 else 'epsilon',flush=True)
  del ck
 ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae']);ae.eval().to(DEVICE)
 manifest={'panel_path':str(PANEL),'panel_n':len(panel),'motion_ids':[r['motion_id'] for r in panel],'panel_indices':[r['panel_index'] for r in panel],'captions':[r['caption'] for r in panel],'lengths_frames':[r['frames'] for r in panel],'categories':[r['category'] for r in panel],'models':{},'models_in_primary_screen':['B_VLB','C_VLB_physics'],'model_cfg_scales':{'Original_pretrained':[1.0],'B_VLB':list(SCALES),'C_VLB_physics':list(SCALES)},'cfg_scales':list(SCALES),'seeds':list(SEEDS),'mar_outer_iterations':18,'ddpm_inner_steps':50,'temperature':1.,'hard_pseudo_reorder':False,'batch_chunk_size':CHUNK,'noise_replay':'For each seed and chunk, capture the official model CFG=1 initial/reverse Gaussian tensors and replay identical tensors for every model and CFG scale. Token order is matched by resetting the same chunk seed before each generation. CFG branch doubling duplicates the captured N noise bank in the existing sampler wrapper.','device':torch.cuda.get_device_name(DEVICE),'runs':[],'chunk_runs':[],'replay_checks':[]}
 for name,(path,z0,key) in MODELS.items():
  ck_info=torch.load(path,map_location='cpu',weights_only=False)
  manifest['models'][name]={'path':str(path),'sha256':hash_file(path),'total_it':int(ck_info.get('total_it',-1)),'epoch':int(ck_info.get('ep',-1)),'weights':key,'parameterization':'direct_x0' if z0 else 'epsilon'}
  del ck_info
 modelmap=dict(rows)
 # Each chunk has an independent captured bank; inference is itemwise across the
 # batch, and the same chunking is used for every cell.
 chunk_ids=[int(x) for x in args.chunks.split(',') if x.strip()] if args.chunks else list(range((len(panel)+CHUNK-1)//CHUNK))
 manifest['worker_chunks']=chunk_ids
 for seed in SEEDS:
  for ci in chunk_ids:
   start=ci*CHUNK
   if start>=len(panel):raise ValueError(f'chunk {ci} is outside the selected panel')
   chunk=panel[start:start+CHUNK];ci=start//CHUNK;chunk_seed=int(seed+ci*100003)
   captions=[r['caption'] for r in chunk];lengths=np.asarray([int(r['frames']) for r in chunk],np.int32);m_lens=torch.as_tensor(lengths//4,device=DEVICE)
   bank=None;order_hash=None
   order_path=GEN/f'order_seed{seed}_chunk{ci}.npy'
   for model_name in MODELS:
    model=modelmap[model_name]
    scales=(1.,) if model_name=='Original_pretrained' else SCALES
    for scale in scales:
     path=GEN/f'{model_name}_cfg{scale:g}_seed{seed}_chunk{ci}.npz'
     capture=(bank is None)
     if path.exists() and not capture:
      print('reuse',path.name,flush=True);continue
     if capture and not (model_name=='Original_pretrained' and scale==1.):
      raise RuntimeError('Each chunk noise bank must be captured from native model CFG=1 first')
     seed_all(chunk_seed);holder={'outer':-1};noise=NoiseBank('capture' if capture else 'replay',bank)
     orig_cfg,orig_sample=model.forward_with_CFG,model.DiffMLPs.sample
     def fw(*args,**kwargs):holder['outer']+=1;noise.begin_outer(holder['outer']);return orig_cfg(*args,**kwargs)
     def sample(z,temperature=1.,cfg=1.):return orig_sample(z,temperature,cfg)
     model.forward_with_CFG=fw;model.DiffMLPs.sample=sample
     captured={}
     def observe(state):
      if int(state['iteration'])==0:captured['order']=state['token_order'].detach().cpu().numpy()
     t0=time.time()
     with noise,torch.inference_mode():
      lat=model.generate(captions,m_lens,timesteps=18,cond_scale=scale,temperature=1.,hard_pseudo_reorder=False,iteration_callback=observe)
      decoded=ae.decode(lat).float().cpu().numpy()
     model.forward_with_CFG=orig_cfg;model.DiffMLPs.sample=orig_sample
     assert holder['outer']==17,(model_name,scale,holder['outer'])
     if capture:
      bank=noise.bank
      order_hash=hashlib.sha256(captured['order'].tobytes()).hexdigest()
      np.save(order_path,captured['order'])
      seed_all(chunk_seed);check_holder={'outer':-1};check_noise=NoiseBank('replay',bank)
      def check_fw(*args,**kwargs):check_holder['outer']+=1;check_noise.begin_outer(check_holder['outer']);return orig_cfg(*args,**kwargs)
      model.forward_with_CFG=check_fw
      with check_noise,torch.inference_mode():
       lat_check=model.generate(captions,m_lens,timesteps=18,cond_scale=1.,temperature=1.,hard_pseudo_reorder=False)
      model.forward_with_CFG=orig_cfg;model.DiffMLPs.sample=orig_sample
      parity=bool(torch.equal(lat,lat_check))
      if not parity:raise AssertionError(f'CFG=1 replay mismatch seed={seed} chunk={ci}')
      manifest['replay_checks'].append({'seed':seed,'chunk':ci,'bitwise_equal':parity,'max_abs_difference':float((lat-lat_check).abs().max())})
     elif hashlib.sha256(captured['order'].tobytes()).hexdigest()!=order_hash:
      raise AssertionError(f'token ordering differs for {model_name} CFG {scale} seed {seed} chunk {ci}')
     train_mean,train_std=np.load('/disk4/jaehoon/HumanML3D/Mean.npy'),np.load('/disk4/jaehoon/HumanML3D/Std.npy')
     physical=decoded*train_std+train_mean
     eval_mean,eval_std=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'),np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
     eval_norm=np.zeros((len(chunk),int(lengths.max()),67),np.float32)
     for i,L in enumerate(lengths):eval_norm[i,:L]=(physical[i,:L]-eval_mean)/eval_std
     ids=[r['motion_id'] for r in chunk];indices=[int(r['panel_index']) for r in chunk]
     np.savez_compressed(path,latents=lat.detach().cpu().half().numpy(),train_normalized_motions=decoded.astype(np.float32),physical_motions=physical.astype(np.float32),eval_normalized_motions=eval_norm,lengths=lengths,motion_ids=np.asarray(ids),panel_indices=np.asarray(indices),captions=np.asarray(captions))
     rec={'model':model_name,'cfg':scale,'seed':seed,'chunk':ci,'panel_start':start,'n':len(chunk),'file':path.name,'generation_s':time.time()-t0,'noise_bank_sha256':hash_bank(bank),'token_order_sha256':order_hash,'noise_draws':len(bank)}
     manifest['chunk_runs'].append(rec);(OUT/'generation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
     print('generated',rec,flush=True)
   # Exact CFG=1 replay parity is checked by the bank capture and will be
   # confirmed by deterministic reproduction in the evaluator/manifest stage.
 (OUT/'generation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('complete',len(manifest['chunk_runs']),'chunks/cells on',manifest['device'],flush=True)

if __name__=='__main__':main()
