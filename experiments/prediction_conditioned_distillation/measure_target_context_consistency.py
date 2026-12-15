#!/usr/bin/env python3
"""Measure oracle-target direction stability across stochastic contexts per motion.

Each source keeps its recorded crop, caption, P3 geometry, and contact path fixed.
Only MAR selection, diffusion timestep/noise, and model stochasticity vary by draw.
No optimizer step is taken.
"""
import argparse,csv,hashlib,json,random,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery'),str(ROOT/'experiments/comprehensive_physical_failure_audit')]
from campaign import P0,INIT,AE_PATH,DATA,model_state,make_details,unpack_prediction,sha
from models.AE import AE_models
from train_contact_arms import is_trainable_contact,is_conditioning_head
from physmard_prediction_conditioned_transfer import project

def write_csv(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--root',default='/disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216');ap.add_argument('--draws',type=int,default=4);ap.add_argument('--output',required=True);a=ap.parse_args()
 dev=torch.device(a.device)
 if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.cuda.set_device(dev);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
 root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 contexts=torch.load(root/'fixed_contexts.pt',map_location='cpu',weights_only=False)
 p0=torch.load(P0,map_location='cpu',weights_only=False);init=torch.load(INIT,map_location='cpu',weights_only=False)
 model=model_state(p0,init).to(dev);del init
 model.train();model.clip_model.eval()
 for p in model.parameters():p.requires_grad_(False)
 from models.AE import AE_models
 ae=AE_models['AE_Model'](input_width=67).to(dev);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True);ae.eval().requires_grad_(False)
 mean_np=np.load(DATA/'Mean.npy').astype('float32');std_np=np.load(DATA/'Std.npy').astype('float32')
 mean=torch.tensor(mean_np,device=dev);std=torch.tensor(std_np,device=dev)
 def canon(k):
  k=str(k);return k[2:] if len(k)>2 and k[1]=='_' and k[0].isalpha() and k[0].isupper() else k
 sources=[]
 for split in ('train','validation'):
  seen=set()
  for rec in contexts[split]:
   for i,k in enumerate(rec['ids']):
    ck=canon(k)
    if ck in seen:continue
    seen.add(ck)
    sources.append(dict(split=split,id=str(k),canonical_id=ck,caption=rec['captions'][i],x=rec['items'][i:i+1].clone(),length=rec['lengths'][i:i+1].clone(),geometry=rec['geometry'][i:i+1].clone(),states=rec['states'][i:i+1].clone()))
 # exactly one record per source, with original crop, caption and fixed P3 draw
 if len([x for x in sources if x['split']=='train'])!=8 or len([x for x in sources if x['split']=='validation'])!=8:raise RuntimeError(f'unexpected source coverage {len(sources)}')
 draws=[];summary=[];pairs=[];max_l=max(int(x['length'].item())//4 for x in sources)
 corr=np.zeros((len(sources),a.draws,max_l,512),np.float32);bases=np.zeros_like(corr);coherent_all=np.zeros_like(corr);clean_all=np.zeros_like(corr)
 masks=np.zeros((len(sources),a.draws,max_l),bool);lengths=[];geometries=[];states_all=[]
 for si,rec in enumerate(sources):
  x=rec['x'].to(dev);lens=rec['length'].to(dev).long();g=rec['geometry'].to(dev);s=rec['states'].to(dev);z=ae.encode(x);z_bld=z.permute(0,2,1);tok=lens//4;length=int(tok.item());lengths.append(length)
  geometries.append(rec['geometry'][0].numpy());states_all.append(rec['states'][0].numpy())
  deltas=[];masks_i=[];infos=[];base_norm=[]
  for di in range(a.draws):
   seed=2026121800+si*101+di
   random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
   d=make_details(model,z,[rec['caption']],tok,g,s)
   mask=d['sequence_mask'].detach()[0]
   base=unpack_prediction(d,z_bld).detach()[0]
   coherent=torch.where(mask[:,None],base,z_bld[0])
   target,info=project(ae,coherent[None],mask,s[0].detach().cpu().numpy(),g[0].detach().cpu().numpy(),int(lens.item()),mean,std)
   delta=(target[0].detach()-base).float()
   deltas.append(delta.cpu().numpy());masks_i.append(mask.cpu().numpy());infos.append(info)
   corr[si,di,:length]=delta.cpu().numpy()[:length];bases[si,di,:length]=base.cpu().numpy()[:length]
   coherent_all[si,di,:length]=coherent.cpu().numpy()[:length];clean_all[si,di,:length]=z_bld[0].cpu().numpy()[:length]
   masks[si,di,:length]=mask.cpu().numpy()[:length]
   draws.append(dict(source_index=si,split=rec['split'],motion_id=rec['id'],draw=di,seed=seed,length_frames=int(lens.item()),valid_tokens=length,selected_tokens=int(mask.sum()),target_delta_l2=float(delta[mask].norm().cpu()),target_delta_rms=float(delta[mask].square().mean().sqrt().cpu()),oracle_alpha=float(info.get('alpha',0.0)),oracle_speed_gain_mps=float(info.get('speed_gain',0.0))))
  pair_cos=[]
  for i in range(a.draws):
   for j in range(i+1,a.draws):
    common=masks_i[i]&masks_i[j]
    di=deltas[i][common];dj=deltas[j][common]
    n_i=float(np.linalg.norm(di));n_j=float(np.linalg.norm(dj));cos=float(np.sum(di*dj)/(n_i*n_j)) if n_i>1e-12 and n_j>1e-12 else float('nan')
    pair_cos.append(cos)
    pairs.append(dict(split=rec['split'],motion_id=rec['id'],draw_i=i,draw_j=j,common_selected_tokens=int(common.sum()),cosine=cos,norm_i=n_i,norm_j=n_j))
  finite=[v for v in pair_cos if np.isfinite(v)]
  summary.append(dict(split=rec['split'],motion_id=rec['id'],canonical_id=rec['canonical_id'],draws=a.draws,valid_tokens=length,mean_selected_tokens=float(np.mean([m.sum() for m in masks_i])),mean_delta_rms=float(np.mean([np.mean(d[m]**2)**.5 if m.any() else 0 for d,m in zip(deltas,masks_i)])),pairwise_cosine_mean=float(np.mean(finite)) if finite else float('nan'),pairwise_cosine_median=float(np.median(finite)) if finite else float('nan'),pairwise_positive_fraction=float(np.mean(np.array(finite)>0)) if finite else float('nan'),mean_pairwise_overlap_tokens=float(np.mean([p['common_selected_tokens'] for p in pairs if p['motion_id']==rec['id']])) if finite else 0,mean_oracle_speed_gain_mps=float(np.mean([i.get('speed_gain',0) for i in infos]))))
  print(json.dumps({'motion':rec['id'],'split':rec['split'],'pair_cos_mean':summary[-1]['pairwise_cosine_mean'],'overlap':summary[-1]['mean_pairwise_overlap_tokens']}),flush=True)
 write_csv(out/'per_draw.csv',draws);write_csv(out/'pairwise_context_cosines.csv',pairs);write_csv(out/'per_motion_consistency.csv',summary)
 np.savez_compressed(out/'target_corrections.npz',motion_ids=np.array([x['id'] for x in sources]),captions=np.array([x['caption'] for x in sources]),splits=np.array([x['split'] for x in sources]),lengths=np.array(lengths,np.int32),correction_deltas=corr,predicted_clean_latents=bases,coherent_clean_latents=coherent_all,recorded_clean_latents=clean_all,selected_masks=masks,geometry=np.stack(geometries),contact_states=np.stack(states_all))
 manifest=dict(status='complete',device=str(dev),gpu=torch.cuda.get_device_name(dev),torch=torch.__version__,seed_rule='2026121800 + source_index*101 + draw_index',draws_per_source=a.draws,train_sources=sum(x['split']=='train' for x in sources),validation_sources=sum(x['split']=='validation' for x in sources),contexts=str(root/'fixed_contexts.pt'),contexts_sha256=sha(root/'fixed_contexts.pt'),p0=str(P0),p0_sha256=sha(P0),ae=str(AE_PATH),ae_sha256=sha(AE_PATH),model='frozen P0 EMA; no parameter gradients or optimizer steps',held_fixed=['normalized motion crop','caption','P3 geometry draw','P3 contact-state path'],varied=['MARDM selected-token mask','diffusion timestep/noise','model stochastic draws'],target='existing smooth fixed-intent support-point projection applied to coherent one-step clean estimate and encoded with frozen AE',cosine='pairwise cosine on the intersection of selected valid latent tokens; no intersection or zero-norm pairs recorded as NaN',test_partition_accessed=False)
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps({'status':'complete','output':str(out),'motions':len(sources),'draws':len(draws),'manifest':manifest},indent=2))
if __name__=='__main__':main()
