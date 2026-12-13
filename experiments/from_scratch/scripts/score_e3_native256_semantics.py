#!/usr/bin/env python3
"""Compute per-motion T2M metrics from saved E3 256-panel generations."""
import argparse, importlib.util, json, random, re, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

def main():
 p=argparse.ArgumentParser();p.add_argument('--generation-dir',type=Path,action='append',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',type=int,default=0);a=p.parse_args()
 device=torch.device(f'cuda:{a.device}');torch.cuda.set_device(a.device)
 # Import the exact HumanML3D text tensor and scoring implementation used in Phase 7.
 spec=importlib.util.spec_from_file_location('e3_phase7_semantics',ROOT/'experiments/from_scratch/scripts/eval_phase7_256.py')
 mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 panel=json.loads((ROOT/'experiments/from_scratch/manifests/dev_panel_256.json').read_text())['items']
 refz=np.load(mod.REF_NPZ,allow_pickle=False);ref_eval=refz['normalized_motions']
 original=mod.evaluators.build_evaluators
 def patched(*args,**kwargs):
  args=list(args);args[-2]='/disk1/jaehoon/MARDM/checkpoints';return original(*args,**kwargs)
 mod.evaluators.build_evaluators=patched
 ev=mod.evaluators.Evaluators('t2m',device);glove=mod.GloVe('/home/sogang/jaehoon/MARDM/glove','our_vab')
 per={};quality={}
 files=[]
 for gd in a.generation_dir: files.extend(sorted(gd.glob('*.npz')))
 for path in files:
  z=np.load(path,allow_pickle=False)
  if 'normalized_motions' not in z:continue
  motions=z['normalized_motions'];lengths=z['lengths'].astype(int);tag=path.stem.replace('_256','')
  mids=z['motion_ids'].tolist();assert mids==[r['motion_id'] for r in panel],f'panel order mismatch: {path}'
  assert np.array_equal(lengths,[int(r['frames']) for r in panel]),f'length mismatch: {path}'
  seed_match=re.search(r'seed(\d+)',str(path));seed=int(seed_match.group(1)) if seed_match else -1
  rows=[None]*len(panel);refs=[];gens=[];rps=[];mds=[];clips=[]
  for start in range(0,len(panel),8):
   batch=sorted(panel[start:start+8],key=lambda r:len(r['tokens'])+2,reverse=True)
   ix=np.array([panel.index(r) for r in batch],dtype=np.int64)
   words,pos,cl=mod.text_tensors(batch,glove,device);lens=torch.tensor([r['frames'] for r in batch],device=device)
   caps=[r['caption'] for r in batch]
   with torch.no_grad():
    (_,er),_=ev.get_co_embeddings(words,pos,cl,caps,torch.as_tensor(ref_eval[ix],device=device),lens)
    (et,eg),(ct,cg)=ev.get_co_embeddings(words,pos,cl,caps,torch.as_tensor(motions[ix],device=device),lens)
   et,eg,ct,cg=et.cpu().numpy(),eg.cpu().numpy(),ct.cpu().numpy(),cg.cpu().numpy()
   rp=mod.calculate_R_precision(et,eg,top_k=3,sum_all=False);md=mod.calculate_matching_score(et,eg,sum_all=False);ca=(ct*cg).sum(-1)
   refs.append(er.cpu().numpy());gens.append(eg);rps.append(rp);mds.append(md);clips.extend(ca.tolist())
   for j,row_i in enumerate(ix):
    rows[int(row_i)]={'motion_id':mids[row_i],'panel_index':int(panel[row_i]['panel_index']),'category':panel[row_i].get('category','other'),'length_frames':int(lengths[row_i]),'seed':seed,
      'r_precision_top1':int(rp[j,0]),'r_precision_top2':int(rp[j,1]),'r_precision_top3':int(rp[j,2]),'matching_distance':float(md[j]),'clip_alignment':float(ca[j])}
  re_all=np.concatenate(refs);ge_all=np.concatenate(gens);rm,rc=mod.calculate_activation_statistics(re_all);gm,gc=mod.calculate_activation_statistics(ge_all)
  random.seed(seed);np.random.seed(seed)
  quality.setdefault(tag,[]).append({'seed':seed,'fid':float(mod.calculate_frechet_distance(rm,rc,gm,gc)),
   'r_precision_top1_top2_top3':np.concatenate(rps).mean(0).tolist(),'matching_distance':float(np.concatenate(mds).mean()),
   'clip_alignment':float(np.mean(clips)),'diversity':float(mod.calculate_diversity(ge_all,100))})
  per.setdefault(tag,[]).extend(rows);print('scored',seed,tag,flush=True)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'device':torch.cuda.get_device_name(a.device),'panel_count':len(panel),'metrics':'Per-motion and aggregate HumanML3D semantic metrics from saved generations; no sampler rerun.','quality_by_tag_and_seed':quality,'per_motion':per},indent=2,allow_nan=False)+'\n');print('saved',a.out)
if __name__=='__main__':main()
