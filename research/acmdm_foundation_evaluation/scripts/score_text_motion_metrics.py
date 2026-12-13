#!/usr/bin/env python3
"""HumanML3D evaluator-screen metrics for matched prompts and saved generations."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from utils.evaluators import Evaluators
from utils.glove import GloVe
from utils.eval_utils import calculate_R_precision,calculate_matching_score,calculate_activation_statistics,calculate_frechet_distance,calculate_diversity
OUT=ROOT/'research/acmdm_foundation_evaluation';PANEL=json.loads((OUT/'manifests/screening_panel_128.json').read_text())['items']
E3=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/final256');GLOVE=Path('/home/sogang/jaehoon/MARDM/glove')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 if device.type!='cuda':raise RuntimeError('This evaluator was intended to use the verified GPU environment; CUDA not visible.')
 torch.manual_seed(1234);np.random.seed(1234)
 evaluator=Evaluators('t2m',device)
 vec=GloVe(str(GLOVE),'our_vab');rows=PANEL;B=len(rows)
 maxw=max(len(r['tokens'])+2 for r in rows);words=np.zeros((B,maxw,300),np.float32);pos=np.zeros((B,maxw,15),np.float32);cap_lens=[]
 for i,r in enumerate(rows):
  tokens=['sos/OTHER']+r['tokens']+['eos/OTHER'];cap_lens.append(len(tokens))
  for j,t in enumerate(tokens):words[i,j],pos[i,j]=vec[t]
 captions=[r['caption'] for r in rows]
 order=np.argsort(np.asarray(cap_lens))[::-1].copy()
 words=words[order];pos=pos[order];cap_lens=np.asarray(cap_lens)[order].tolist();captions=[captions[i] for i in order]
 def embed(features,lengths):
  # Inputs are HumanML3D train-normalized 67D features, exactly as the pretrained evaluator expects.
  x=torch.from_numpy(features[order].astype(np.float32));lens=torch.as_tensor(np.asarray(lengths)[order],dtype=torch.long)
  return evaluator.get_co_embeddings(torch.from_numpy(words),torch.from_numpy(pos),torch.as_tensor(cap_lens),captions,x,lens)
 def load_gt():
  d=np.load(E3/'reference_conditions/seed0/recorded_256.npz',allow_pickle=False);x=d['train_normalized_motions'][:B].copy();lens=np.asarray([r['frames']-1 for r in rows],np.int64)
  x=x[:,:max(lens)];return x,lens
 gt,gl=load_gt();(get,gem),(gct,gcm)=embed(gt,gl);gt_embed=gem.cpu().numpy()
 out={}
 # Gather conditions and pair seed-specific motion embeddings for multimodality.
 candidates={}
 # ACMDM features created with the upstream back_process implementation.
 for f in sorted((OUT/'artifacts/generated/acmdm_eval_features').glob('*_features.npz')):
  d=np.load(f,allow_pickle=False);candidates[f.stem.replace('_features','')]=(d['train_normalized_motions'],d['effective_feature_lengths'],str(f))
 mr=np.load(E3/'reference_conditions/seed0/frozen_AE_reconstruction_256.npz',allow_pickle=False)
 candidates['MARDM_AE']=(mr['train_normalized_motions'][:B],np.asarray([r['frames']-1 for r in rows]),str(E3/'reference_conditions/seed0/frozen_AE_reconstruction_256.npz'))
 for seed in [712046,712047]:
  for label,path in [('MARDM_original',E3/f'original_pretrained_seed{seed}'/'generations'/f'original_pretrained_mardm_256.npz')]:
   d=np.load(path,allow_pickle=False);candidates[f'{label}_seed{seed}']=(d['train_normalized_motions'][:B],np.asarray([r['frames']-1 for r in rows]),str(path))
  for arm in ['B','C']:
   path=E3/f'direct_z0_seed{seed}'/'generations'/f'{arm}_plus10000_ema_mardm_256.npz';d=np.load(path,allow_pickle=False)
   candidates[f'E3_{arm}_seed{seed}']=(d['train_normalized_motions'][:B],np.asarray([r['frames']-1 for r in rows]),str(path))
 # GT is reported as reference; both deterministic AEs as reconstruction references need ACMDM XYZ feature conversion separately.
 candidates['Recorded_GT']=(gt,gl,'recorded_256.npz')
 # score each single-seed/config output; combine two seeds to report the primary repeated-sample screen.
 grouped={}
 for name,(features,lens,path) in candidates.items():
  features=features[:,:int(max(lens))];L=np.asarray(lens,np.int64)
  # ACMDM native conversion has its true feature length T-1. MARDM is cropped to the same count.
  (et,em),(ct,cm)=embed(features,L);tag=name
  motion_ids_by_embedding=order[np.argsort(L[order])[::-1]]
  out[tag]={'source':path,'count':len(L),'motion_embedding':em.cpu().numpy(),'text_embedding':et.cpu().numpy(),'clip_motion':cm.cpu().numpy(),'clip_text':ct.cpu().numpy(),'motion_panel_indices':motion_ids_by_embedding.tolist(),'clip_panel_indices':order.tolist(),'metric':None}
  grouped.setdefault(tag.rsplit('_seed',1)[0] if '_seed' in tag else tag,[]).append(tag)
 # Per single-sample outputs and aggregate two-seed conditions.
 compact={}
 sample_scores={}
 for base,tags in grouped.items():
  em=np.concatenate([out[t]['motion_embedding'] for t in tags]);et=np.concatenate([out[t]['text_embedding'] for t in tags]);cm=np.concatenate([out[t]['clip_motion'] for t in tags]);ct=np.concatenate([out[t]['clip_text'] for t in tags])
  rp=calculate_R_precision(et,em,3,False).mean(0);md=calculate_matching_score(et,em).mean();cs=np.sum(ct*cm,axis=1).mean()
  mu,c=calculate_activation_statistics(em);mu0,c0=calculate_activation_statistics(gt_embed);fid=float(calculate_frechet_distance(mu0,c0,mu,c))
  rng=np.random.RandomState(8181);a=rng.choice(len(em),min(100,len(em)),replace=False);b=rng.choice(len(em),min(100,len(em)),replace=False);div=float(np.linalg.norm(em[a]-em[b],axis=1).mean())
  multimodal=None
  if len(tags)==2 and all('seed' in t for t in tags):multimodal=float(np.linalg.norm(out[tags[0]]['motion_embedding']-out[tags[1]]['motion_embedding'],axis=1).mean())
  compact[base]={'count':len(em),'fid_vs_panel_GT':'%.6f'%fid,'r_precision':[float(x) for x in rp],'matching_distance':float(md),'clip_text_motion_cosine':float(cs),'diversity_100_pairs':div,'multimodality_two_seeds':multimodal,'inputs':tags}
  for tag in tags:
   q=out[tag];ei=q['text_embedding'];mi=q['motion_embedding'];dist=np.linalg.norm(ei[:,None]-mi[None,:],axis=-1);rank=np.argsort(dist,axis=1);match=np.linalg.norm(ei-mi,axis=1)
   r1=np.asarray([np.where(rank[i]==i)[0][0]<1 for i in range(len(ei))],float);r3=np.asarray([np.where(rank[i]==i)[0][0]<3 for i in range(len(ei))],float)
   cscore=np.sum(q['clip_text']*q['clip_motion'],axis=1);per={}
   for j,panel_idx in enumerate(q['motion_panel_indices']):per[int(panel_idx)]={'matching_distance':float(match[j]),'r_precision_1':float(r1[j]),'r_precision_3':float(r3[j])}
   for j,panel_idx in enumerate(q['clip_panel_indices']):per.setdefault(int(panel_idx),{})['clip_text_motion_cosine']=float(cscore[j])
   sample_scores[tag]=per
 paired={};contrast_sets=[]
 for cfg in ['2','3','4.5']:
  contrast_sets.append((f'ACMDM_CFG{cfg}_minus_CFG1',[f'ACMDM_S_cfg{cfg}_seed712046',f'ACMDM_S_cfg{cfg}_seed712047'],['ACMDM_S_cfg1_seed712046','ACMDM_S_cfg1_seed712047']))
 for name,left,right in [('ACMDM_CFG3_minus_MARDM_original',['ACMDM_S_cfg3_seed712046','ACMDM_S_cfg3_seed712047'],['MARDM_original_seed712046','MARDM_original_seed712047']),('ACMDM_CFG3_minus_E3_B',['ACMDM_S_cfg3_seed712046','ACMDM_S_cfg3_seed712047'],['E3_B_seed712046','E3_B_seed712047']),('ACMDM_CFG3_minus_E3_C',['ACMDM_S_cfg3_seed712046','ACMDM_S_cfg3_seed712047'],['E3_C_seed712046','E3_C_seed712047'])]:contrast_sets.append((name,left,right))
 rng=np.random.RandomState(20261213)
 for name,left,right in contrast_sets:
  keys=['matching_distance','r_precision_1','r_precision_3','clip_text_motion_cosine'];paired[name]={}
  for key in keys:
   dif=[]
   for i,r in enumerate(rows):
    av=np.mean([sample_scores[t][i][key] for t in left]);bv=np.mean([sample_scores[t][i][key] for t in right]);dif.append((r['motion_id'],av-bv))
   vals=np.asarray([v for _,v in dif]);clusters=sorted({c for c,_ in dif});cv=np.asarray([np.mean([v for c,v in dif if c==cluster]) for cluster in clusters]);boots=np.asarray([rng.choice(cv,len(cv),replace=True).mean() for _ in range(4000)])
   paired[name][key]={'left_minus_right_mean':float(vals.mean()),'source_motion_cluster_bootstrap_95ci':[float(x) for x in np.percentile(boots,[2.5,97.5])],'n_pairs':len(vals),'n_clusters':len(cv)}
 p=OUT/'results/text_motion_metrics_screen.json';p.parent.mkdir(parents=True,exist_ok=True)
 meta={'evaluator':'existing HumanML3D evaluator checkpoints; text_mot_match/finest.tar and text_mot_match_clip/finest.tar','checkpoint_sha256':{str(p):sha(p) for p in [ROOT/'checkpoints/t2m/text_mot_match/model/finest.tar',ROOT/'checkpoints/t2m/text_mot_match_clip/model/finest.tar']},'glove_path':str(GLOVE),'glove_data_sha256':sha(GLOVE/'our_vab_data.npy'),'device':torch.cuda.get_device_name(device),'panel_count':B,'normalization':'HumanML3D training Mean.npy/Std.npy, motion evaluator uses 67D train-normalized features; generated XYZ converted using official ACMDM back_process then normalized with /disk4/HumanML3D Mean/Std','caveats':['FID uses only 128 real panel embeddings and 256 repeated-seed outputs; screening only, not standard benchmark.','R-Precision and matching distance compare each output with the paired caption in a small repeated panel.','Diversity and two-seed multimodality have only two draws per prompt.','CLIP score uses the trained HumanML3D MotionCLIP evaluator, not generic image-text CLIP.']}
 p.write_text(json.dumps({'metadata':meta,'metrics':compact,'paired_per_motion_contrasts':paired},indent=2)+'\n');print(json.dumps({'out':str(p),'metrics':compact,'paired_per_motion_contrasts':paired},indent=2))
if __name__=='__main__':main()
