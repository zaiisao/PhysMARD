#!/usr/bin/env python3
"""Extend the immutable 256 validation panel to 1,024 without changing its first rows."""
import hashlib,json,random,re
from collections import Counter
from pathlib import Path
import numpy as np
from utils.datasets import Text2MotionDataset

SEED=20261203; ROOT=Path('/disk4/jaehoon/HumanML3D')
P256=Path('/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203/dev_panel_256.json')
P1024=Path('/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203/dev_panel_1024.json')
OUT=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets')

def category(text):
 s=text.lower()
 if re.search(r'\b(danc\w*|waltz|salsa|ballet|tango)\b',s):return 'dancing'
 if re.search(r'\b(run\w*|jog\w*|sprint\w*)\b',s):return 'running'
 if re.search(r'\b(jump\w*|leap\w*|hop\w*|skip\w*)\b',s):return 'jumping'
 if re.search(r'\b(walk\w*|stroll\w*|march\w*)\b',s):return 'walking'
 if re.search(r'\b(kick\w*|climb\w*|stairs?|crawl\w*|cartwheel|somersault|limp\w*|lift\w+ (?:his|her|their|one|a) foot)\b',s):return 'deliberate_foot_lift'
 if re.search(r'\b(stand\w*|sit\w*|kneel\w*|remain\w* still|stay\w* still|stationary|wait\w*)\b',s):return 'stationary'
 return 'other'

def main():
 old=json.loads(P256.read_text()); old_sha=hashlib.sha256(P256.read_bytes()).hexdigest(); rows=list(old['items'])
 random.seed(SEED);np.random.seed(SEED)
 ds=Text2MotionDataset(np.load('utils/eval_mean_std/t2m/eval_mean.npy'),np.load('utils/eval_mean_std/t2m/eval_std.npy'),str(ROOT/'val.txt'),'t2m',str(ROOT/'new_joint_vecs'),str(ROOT/'texts'),4,196,20,evaluation=True)
 rng=random.Random(SEED); candidates=[]
 for key in ds.name_list:
  d=ds.data_dict[key]; motion=d['motion']; L=int(d['length'])//4*4
  if L<40 or L>196:continue
  cap=rng.choice(d['text']);caption=cap['caption'].strip()
  if not caption:continue
  candidates.append({'motion_key':key,'motion_id':key.split('_',1)[-1],'caption':caption,'tokens':cap['tokens'],'frames':L,'reference_crop_start':rng.randint(0,len(motion)-L),'category':category(caption)})
 used={r['motion_key'] for r in rows}; remain=[r for r in candidates if r['motion_key'] not in used]
 rng2=random.Random(SEED+1024);rng2.shuffle(remain)
 picked=remain[:768]
 if len(rows)+len(picked)!=1024:raise RuntimeError('wrong panel count')
 for r in picked:rows.append(r)
 for i,r in enumerate(rows):
  r['panel_index']=i;r['paired_generation_seed']=730000+i//8;r['generation_batch']=i//8
 counts=dict(Counter(r['category'] for r in rows))
 # Build full reference motion arrays before any model generation. Reuse the exact saved first 256.
 em=np.load('utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32);es=np.load('utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
 train_mean=np.load(ROOT/'Mean.npy').astype(np.float32);train_std=np.load(ROOT/'Std.npy').astype(np.float32)
 old_ref=np.load(OUT/'dev_generated/validation_reference_panel_256.npz')
 refs=np.zeros((1024,196,67),np.float32);refs[:256]=old_ref['normalized_motions']
 index=ds.data_dict
 for i,r in enumerate(rows[256:],start=256):
  m=index[r['motion_key']]['motion'];s=r['reference_crop_start'];L=r['frames'];crop=m[s:s+L,:67]
  refs[i,:L]=(crop-em)/es
 ref_path=OUT/'validation_reference_panel_1024.npz'
 np.savez_compressed(ref_path,normalized_motions=refs,lengths=np.array([r['frames'] for r in rows],np.int32),captions=np.asarray([r['caption'] for r in rows]),motion_ids=np.asarray([r['motion_id'] for r in rows]),categories=np.asarray([r['category'] for r in rows]),panel_indices=np.arange(1024))
 payload={'panel_name':'HumanML3D_validation_fixed_1024_v1','split':'HumanML3D/val.txt','split_sha256':old['split_sha256'],'selection_seed':SEED,'item_count':1024,'category_counts':counts,'immutable_before_generation':True,'extends_panel_256_sha256':old_sha,'first_256_items_identical':rows[:256]==old['items'],'reference_array':str(ref_path),'reference_array_sha256':hashlib.sha256(ref_path.read_bytes()).hexdigest(),'sampling':old['sampling'],'items':rows}
 P1024.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps({'manifest':str(P1024),'manifest_sha256':hashlib.sha256(P1024.read_bytes()).hexdigest(),'reference_sha256':payload['reference_array_sha256'],'counts':counts,'first_256_unchanged':payload['first_256_items_identical']},indent=2))
if __name__=='__main__':main()
