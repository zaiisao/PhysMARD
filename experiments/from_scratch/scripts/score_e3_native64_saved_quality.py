#!/usr/bin/env python3
"""Score per-motion text metrics from already saved E3 native motion arrays."""
import argparse,json,re,sys,random
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from utils import evaluators
from utils.glove import GloVe
from utils.eval_utils import (calculate_R_precision,calculate_matching_score,
 calculate_activation_statistics,calculate_diversity)
from experiments.from_scratch.scripts.eval_phase6_64 import text_tensors,stable_psd_frechet

def main():
 p=argparse.ArgumentParser();p.add_argument('--generation-dir',type=Path,action='append',default=[])
 p.add_argument('--generation-file',type=Path,action='append',default=[])
 p.add_argument('--out',type=Path,required=True);p.add_argument('--device',type=int,default=3);a=p.parse_args()
 device=torch.device(f'cuda:{a.device}');torch.cuda.set_device(a.device)
 subset=json.loads((ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json').read_text())
 refz=np.load('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz',allow_pickle=False)
 panel_indices=np.asarray([int(r['panel_index']) for r in subset],dtype=np.int64)
 ref_eval_64=refz['normalized_motions'][panel_indices]
 orig=evaluators.build_evaluators
 def patched(*args,**kwargs):
  args=list(args);args[-2]='/disk1/jaehoon/MARDM/checkpoints'
  return orig(*args,**kwargs)
 evaluators.build_evaluators=patched
 try: ev=evaluators.Evaluators('t2m',device)
 finally: evaluators.build_evaluators=orig
 glove=GloVe('/home/sogang/jaehoon/MARDM/glove','our_vab')
 if not a.generation_dir and not a.generation_file:p.error('provide --generation-dir or --generation-file')
 outputs={};quality_summary={};source_dirs=[str(x) for x in a.generation_dir];paths=list(a.generation_file)
 for generation_dir in a.generation_dir:paths.extend(sorted(generation_dir.glob('*.npz')))
 for path in paths:
  sm=re.search(r'seed(\d+)',str(path));seed=int(sm.group(1)) if sm else -1
  z=np.load(path,allow_pickle=False)
  array_key='normalized_motions' if 'normalized_motions' in z else 'eval_normalized_motions' if 'eval_normalized_motions' in z else None
  if array_key is None:continue
  motions=z[array_key];lengths=z['lengths'].astype(int);tag=path.stem
  if 'motion_ids' in z:
   expected=[r['motion_id'] for r in subset]
   assert z['motion_ids'].tolist()==expected,(path,'motion ordering differs from E3 panel')
  assert len(motions)==len(subset) and np.array_equal(lengths,[int(r['frames']) for r in subset]),(path,'length alignment differs from E3 panel')
  rows=[None]*len(subset);ref_embs=[];gen_embs=[];rprec_all=[];match_all=[];clip_all=[]
  for start in range(0,len(subset),8):
   batch=sorted(subset[start:start+8],key=lambda r:len(r['tokens'])+2,reverse=True)
   ix=np.asarray([subset.index(r) for r in batch],dtype=np.int64)
   words,pos,cl=text_tensors(batch,glove,device)
   lens=torch.tensor([r['frames'] for r in batch],device=device)
   txt=[r['caption'] for r in batch]
   with torch.no_grad():
    (_,er),_=ev.get_co_embeddings(words,pos,cl,txt,torch.as_tensor(ref_eval_64[ix],device=device),lens)
    (et,eg),(ct,cg)=ev.get_co_embeddings(words,pos,cl,txt,torch.as_tensor(motions[ix],device=device),lens)
   et=et.cpu().numpy();eg=eg.cpu().numpy();ct=ct.cpu().numpy();cg=cg.cpu().numpy()
   ref_embs.append(er.cpu().numpy());gen_embs.append(eg)
   rp=calculate_R_precision(et,eg,top_k=3,sum_all=False)
   md=calculate_matching_score(et,eg,sum_all=False)
   ca=(ct*cg).sum(-1)
   rprec_all.append(rp);match_all.append(md);clip_all.extend(ca.tolist())
   for j,rowix in enumerate(ix):
    rows[int(rowix)]={'motion_id':subset[rowix]['motion_id'],'category':subset[rowix]['category'],
      'length_frames':int(subset[rowix]['frames']),'seed':seed,'r_precision_top1':int(rp[j,0]),
      'r_precision_top2':int(rp[j,1]),'r_precision_top3':int(rp[j,2]),
      'matching_distance':float(md[j]),'clip_alignment':float(ca[j])}
  outputs.setdefault(tag,[]).extend(rows)
  ref_all=np.concatenate(ref_embs);gen_all=np.concatenate(gen_embs)
  rm,rc=calculate_activation_statistics(ref_all);gm,gc=calculate_activation_statistics(gen_all)
  rp=np.concatenate(rprec_all).mean(0);md=float(np.concatenate(match_all).mean());clip=float(np.mean(clip_all))
  random.seed(seed);np.random.seed(seed)
  quality_summary.setdefault(tag,[]).append({'seed':seed,'fid':stable_psd_frechet(rm,rc,gm,gc),
    'r_precision_top1_top2_top3':rp.tolist(),'matching_distance':md,'clip_alignment':clip,
    'diversity':float(calculate_diversity(gen_all,30))})
  print('scored',seed,tag,flush=True)
 a.out.parent.mkdir(parents=True,exist_ok=True)
 a.out.write_text(json.dumps({'source_generation_dirs':source_dirs,'device':torch.cuda.get_device_name(a.device),
   'metrics':'per-motion T2M R-precision, matching distance and CLIP alignment computed from saved generated arrays; no resampling',
   'quality_summary_by_tag_and_seed':quality_summary,'per_motion':outputs},indent=2,allow_nan=False)+'\n')
 print('saved',a.out)
if __name__=='__main__':main()
